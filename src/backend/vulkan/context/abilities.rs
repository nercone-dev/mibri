//! What a device can do, as far as Mibri cares.
//!
//! [`Description`] holds the answers of the driver, and [`Abilities`] is what the rest of the backend makes use of.

use super::extensions::Extensions;
use super::families::Families;
use super::features::Features;
use super::instance::Instance;
use super::properties::{Properties, SubgroupSize};
use crate::backend::vulkan::memory::VulkanAllocation;
use crate::backend::vulkan::texture::VulkanTexture;
use crate::compile::spirv::{SPIRVOptions, SPIRVWriter};
use crate::device::{BackendKind, DeviceInfo, DeviceKind};
use crate::ir::{HalfCast, Scalar, Target, TextureModel, TileShape};
use crate::texture::TextureFormat;
use ash::vk;

/// Where sums of `f32` are atomic.
#[derive(Clone, Copy)]
pub(super) struct FloatAtomics {
    pub(super) buffers: bool,
    pub(super) shared: bool,
}

impl FloatAtomics {
    /// Kernels are written for both or none.
    fn everywhere(self) -> bool {
        self.buffers && self.shared
    }
}

/// What a physical device can do.
pub struct Abilities {
    pub info: DeviceInfo,
    pub target: Target,
    pub options: SPIRVOptions,
    /// The extensions that the device is opened with.
    pub(super) extensions: Extensions,
    /// Kernels need a certain size of subgroups.
    pub fixes_subgroups: bool,
    max_subgroups: u32,
    pub max_workgroup: [u32; 3],
    /// Descriptors of textures, samplers and storage textures.
    pub(super) descriptors: [u32; 3],
    /// What imported memory starts and ends at a multiple of. 0 if none can be imported.
    pub import_alignment: u64,
    pub(super) float_atomics: FloatAtomics,
    pub(super) full_indices: bool,
    /// Indirect draws that one command does.
    pub draws_at_once: u32,
    /// Whether Vulkan 1.3 is there, and not only the parts of it that Mibri
    /// needs, as extensions of 1.2.
    pub(super) is_1_3: bool,
    pub(super) has_maintenance: bool,
    /// Whether every use of an image is as fast in the layout `GENERAL` as in
    /// one of its own.
    pub unifies_layouts: bool,
    /// Whether the window system tells when it is done with an image.
    #[cfg(feature = "surface")]
    pub tells_shown: bool,
}

impl Abilities {
    /// What the device can do, or `None` if it lacks something every kernel
    /// may use.
    pub fn of(instance: &Instance, device: vk::PhysicalDevice, index: usize, checked: bool) -> Option<Self> {
        let found = Description::of(instance, device)?;
        let subgroups = found.properties.subgroup_size()?;
        let info = found.info(index, &subgroups);
        let float_atomics = found.float_atomics();
        let options = found.spirv_options(&info, float_atomics);
        let target = found.target(&info, &options, float_atomics, checked);
        let imports = found.imports();
        let Description { is_1_3, mut extensions, features, properties, .. } = found;
        if target.tiles.is_empty() {
            extensions.remove(Extensions::MATRIX);
        }
        if !options.maximal_reconvergence {
            extensions.remove(Extensions::RECONVERGENCE);
        }
        let limits = &properties.core.limits;
        let draws_together = Features::has(features.core.multi_draw_indirect);
        Some(Self {
            info,
            target,
            options,
            extensions,
            fixes_subgroups: subgroups.is_asked_for,
            max_subgroups: properties.subgroup_sizes.max_compute_workgroup_subgroups,
            max_workgroup: limits.max_compute_work_group_size,
            descriptors: properties.descriptors(),
            import_alignment: if imports { properties.import.min_imported_host_pointer_alignment } else { 0 },
            float_atomics,
            full_indices: Features::has(features.core.full_draw_index_uint32),
            draws_at_once: if draws_together { limits.max_draw_indirect_count.max(1) } else { 1 },
            is_1_3,
            has_maintenance: features.has_maintenance(),
            unifies_layouts: Features::has(features.unified.layouts),
            #[cfg(feature = "surface")]
            tells_shown: Features::has(features.fences.swapchain_maintenance1),
        })
    }

    /// Whether subgroups of a workgroup can be given a size.
    pub fn allows_subgroups(&self, invocations: u32) -> bool {
        !self.fixes_subgroups || invocations.div_ceil(self.info.subgroup_size) <= self.max_subgroups
    }

    #[cfg(feature = "surface")]
    pub fn can_present(&self) -> bool {
        self.extensions.has(Extensions::SWAPCHAIN)
    }
}

/// A physical device as Vulkan describes it.
struct Description<'a> {
    instance: &'a Instance,
    device: vk::PhysicalDevice,
    is_1_3: bool,
    extensions: Extensions,
    features: Features,
    properties: Properties,
}

impl<'a> Description<'a> {
    /// `None` if the device lacks something every kernel may use.
    fn of(instance: &'a Instance, device: vk::PhysicalDevice) -> Option<Self> {
        let functions = &instance.instance;
        // SAFETY: the device is one of the instance.
        let (known, families, core) = unsafe {
            let known = functions.enumerate_device_extension_properties(device);
            let families = functions.get_physical_device_queue_family_properties(device);
            (known, families, functions.get_physical_device_properties(device))
        };
        let version = core.api_version.min(instance.version);
        if version < vk::API_VERSION_1_2 {
            return None;
        }
        let is_1_3 = version >= vk::API_VERSION_1_3;
        let extensions = Extensions::of_device(&known.ok()?, &instance.extensions, is_1_3);
        let features = Features::of(functions, device, &extensions);
        let properties = Properties::of(functions, device, core, &extensions);
        let is_enough = features.is_enough() && properties.is_enough() && Families::choose(&families).is_some();
        is_enough.then_some(Self { instance, device, is_1_3, extensions, features, properties })
    }

    /// What programs get to know of the device.
    fn info(&self, index: usize, subgroups: &SubgroupSize) -> DeviceInfo {
        let has = Features::has;
        let (core, v12) = (&self.features.core, &self.features.v12);
        let (base, limits) = (&self.properties.core, &self.properties.core.limits);
        let kind = match base.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => DeviceKind::Discrete,
            vk::PhysicalDeviceType::CPU => DeviceKind::Software,
            _ => DeviceKind::Integrated,
        };
        let most_in_subgroups = if subgroups.is_asked_for {
            subgroups.lanes.saturating_mul(self.properties.subgroup_sizes.max_compute_workgroup_subgroups)
        } else {
            u32::MAX
        };
        DeviceInfo {
            backend: BackendKind::Vulkan,
            index,
            name: base.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            kind,
            memory: self.memory(),
            unified_memory: self.is_unified(),
            subgroup_size: subgroups.lanes,
            max_workgroup_invocations: limits
                .max_compute_work_group_invocations
                .min(limits.max_compute_work_group_size[0])
                .min(most_in_subgroups),
            max_shared_memory: limits.max_compute_shared_memory_size,
            max_allocation: self.properties.max_allocation(self.features.has_maintenance()),
            float64: has(core.shader_float64),
            float16: has(v12.shader_float16),
            atomic64: has(v12.shader_buffer_int64_atomics) && has(v12.shader_shared_int64_atomics),
            float32_filter: TextureFormat::ALL.iter().filter(|format| format.is_float32()).all(|f| self.filters(*f)),
            indirect_draws: has(core.draw_indirect_first_instance),
        }
    }

    /// Whether the host reaches the memory of the device, and copies gain nothing.
    fn is_unified(&self) -> bool {
        const BOTH: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
            vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw()
                | vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
                | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
        );
        // SAFETY: the device is one of the instance.
        let memory = unsafe { self.instance.instance.get_physical_device_memory_properties(self.device) };
        let is_reached = memory.memory_types_as_slice().iter().any(|kind| kind.property_flags.contains(BOTH));
        is_reached
            && match self.properties.core.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => false,
                vk::PhysicalDeviceType::INTEGRATED_GPU | vk::PhysicalDeviceType::CPU => true,
                // A graphics card may be behind it. That has memory of its own beside the host's.
                _ => {
                    let is_own = |heap: &vk::MemoryHeap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
                    memory.memory_heaps_as_slice().iter().all(is_own)
                }
            }
    }

    /// Bytes of the device's own memory.
    fn memory(&self) -> u64 {
        // SAFETY: the device is one of the instance.
        let memory = unsafe { self.instance.instance.get_physical_device_memory_properties(self.device) };
        let heaps = memory.memory_heaps_as_slice().iter();
        heaps.filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|heap| heap.size).sum()
    }

    /// Whether textures of a format can be sampled between their texels.
    fn filters(&self, format: TextureFormat) -> bool {
        let format = VulkanTexture::format_of(format);
        // SAFETY: the device is one of the instance.
        let known = unsafe { self.instance.instance.get_physical_device_format_properties(self.device, format) };
        known.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
    }

    fn is_software(&self) -> bool {
        self.properties.core.device_type == vk::PhysicalDeviceType::CPU
    }

    fn float_atomics(&self) -> FloatAtomics {
        // Those of Mesa's software rasterizer are not atomic: sums of many threads miss
        // some (seen with 25.0, where every other atomic operation is right).
        let (has, is_right, atomics) = (Features::has, !self.is_software(), &self.features.atomics);
        FloatAtomics {
            buffers: is_right && has(atomics.shader_buffer_float32_atomic_add),
            shared: is_right
                && has(atomics.shader_shared_float32_atomic_add)
                && has(atomics.shader_shared_float32_atomics),
        }
    }

    /// What modules for the device may use.
    fn spirv_options(&self, info: &DeviceInfo, float_atomics: FloatAtomics) -> SPIRVOptions {
        let has = Features::has;
        let (features, floats) = (&self.features, &self.properties.v12);
        SPIRVOptions {
            push_constants: self.properties.core.limits.max_push_constants_size.min(256),
            lanes: info.subgroup_size,
            float16: info.float16,
            fma: [has(features.fma.float16), has(features.fma.float32), has(features.fma.float64)],
            special_values: [
                has(floats.shader_signed_zero_inf_nan_preserve_float16),
                has(floats.shader_signed_zero_inf_nan_preserve_float32),
                has(floats.shader_signed_zero_inf_nan_preserve_float64),
            ],
            rounding: [
                has(floats.shader_rounding_mode_rte_float16),
                has(floats.shader_rounding_mode_rte_float32),
                has(floats.shader_rounding_mode_rte_float64),
            ],
            subnormals: [
                has(floats.shader_denorm_preserve_float16),
                has(floats.shader_denorm_preserve_float32),
                has(floats.shader_denorm_preserve_float64),
            ],
            independent_floats: true,
            maximal_reconvergence: has(features.reconvergence.shader_maximal_reconvergence),
            minor_version: if self.is_1_3 { 6 } else { 5 },
            dot_products: has(features.promoted.dot_products.shader_integer_dot_product),
            shared_float_atomics: float_atomics.everywhere(),
        }
        .settled(
            [floats.rounding_mode_independence, floats.denorm_behavior_independence],
            [info.float16, true, info.float64],
        )
    }

    /// What kernels for the device are recorded for.
    fn target(&self, info: &DeviceInfo, options: &SPIRVOptions, float_atomics: FloatAtomics, checked: bool) -> Target {
        Target {
            backend: BackendKind::Vulkan,
            checked,
            subgroup_size: info.subgroup_size,
            textures: TextureModel::Hardware,
            own_math: true,
            fma: true,
            exact_fma: options.fma[1] && (options.fma[2] || !info.float64),
            reductions: Self::reductions(info.float16, info.float64),
            float_atomics: float_atomics.everywhere(),
            shared_float_atomics: float_atomics.everywhere(),
            shared_words: if info.float16 { &[Scalar::Bool] } else { &[Scalar::Bool, Scalar::F16] },
            halves: HalfCast::Limited,
            long_loops: false,
            tiles: if self.has_tiles() { self.tiles() } else { Vec::new() },
            tile_alignment: SPIRVWriter::TILE_ALIGNMENT,
            max_groups: self.properties.core.limits.max_compute_work_group_count,
            max_invocations: None,
            // Mesa's software rasterizer has room for 80 conditions, and says nothing
            // about more, but takes them for true or crashes.
            deepest: if self.is_software() { 72 } else { Target::DEEPEST },
        }
    }

    /// The types that lanes can put together: all there are, as
    /// `shaderSubgroupExtendedTypes` says.
    fn reductions(float16: bool, float64: bool) -> &'static [Scalar] {
        // (Those that may be missing are at the ends.)
        const ALL: &[Scalar] = &[
            Scalar::F16,
            Scalar::I8,
            Scalar::U8,
            Scalar::I16,
            Scalar::U16,
            Scalar::I32,
            Scalar::U32,
            Scalar::F32,
            Scalar::I64,
            Scalar::U64,
            Scalar::F64,
        ];
        &ALL[usize::from(!float16)..ALL.len() - usize::from(!float64)]
    }

    /// Whether kernels can use matrix units. The extension demands the memory model of Vulkan, and that needs its
    /// largest scope for the atomic operations of kernels.
    fn has_tiles(&self) -> bool {
        let (has, v12) = (Features::has, &self.features.v12);
        has(self.features.matrix.cooperative_matrix)
            && self.is_1_3
            && has(v12.shader_float16)
            && has(v12.vulkan_memory_model)
            && has(v12.vulkan_memory_model_device_scope)
    }

    /// The shapes of matrices that a device with the extension multiplies.
    fn tiles(&self) -> Vec<TileShape> {
        let scalar = |ty: vk::ComponentTypeKHR| match ty {
            vk::ComponentTypeKHR::FLOAT16 => Some(Scalar::F16),
            vk::ComponentTypeKHR::FLOAT32 => Some(Scalar::F32),
            vk::ComponentTypeKHR::SINT8 => Some(Scalar::I8),
            vk::ComponentTypeKHR::UINT8 => Some(Scalar::U8),
            vk::ComponentTypeKHR::SINT32 => Some(Scalar::I32),
            vk::ComponentTypeKHR::UINT32 => Some(Scalar::U32),
            _ => None,
        };
        let functions = ash::khr::cooperative_matrix::Instance::new(&self.instance.entry, &self.instance.instance);
        // SAFETY: the device has the extension.
        let list = unsafe { functions.get_physical_device_cooperative_matrix_properties(self.device) };
        let list = list.unwrap_or_default();
        let shapes = list.iter().filter(|p| {
            p.scope == vk::ScopeKHR::SUBGROUP && p.c_type == p.result_type && p.saturating_accumulation == vk::FALSE
        });
        let shapes = shapes.filter_map(|p| {
            Some(TileShape {
                rows: p.m_size,
                inner: p.k_size,
                columns: p.n_size,
                a: scalar(p.a_type)?,
                b: scalar(p.b_type)?,
                accumulator: scalar(p.c_type)?,
            })
        });
        shapes.collect()
    }

    /// Whether buffers can lie in memory of the host that belongs to someone else.
    fn imports(&self) -> bool {
        if !self.extensions.has(Extensions::IMPORT) {
            return false;
        }
        let info = vk::PhysicalDeviceExternalBufferInfo::default()
            .usage(VulkanAllocation::USAGE)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let mut properties = vk::ExternalBufferProperties::default();
        let functions = &self.instance.instance;
        // SAFETY: the structures live until after the call, and the device has the
        // extension that the kind of handle belongs to.
        unsafe { functions.get_physical_device_external_buffer_properties(self.device, &info, &mut properties) };
        let features = properties.external_memory_properties.external_memory_features;
        // (An allocation is for one buffer, but says so only where that may be asked for.)
        features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
            && !features.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY)
    }
}

impl SPIRVOptions {
    /// Leaves out what the driver only allows in combinations it does not
    /// have: rounding and subnormals, in this order, of the types that exist.
    /// (Special values are always independent.)
    fn settled(mut self, independence: [vk::ShaderFloatControlsIndependence; 2], exists: [bool; 3]) -> Self {
        self.independent_floats = independence == [vk::ShaderFloatControlsIndependence::ALL; 2];
        for (allowed, independence) in [&mut self.rounding, &mut self.subnormals].into_iter().zip(independence) {
            // Types that have to do the same.
            let equal: &[usize] = match independence {
                vk::ShaderFloatControlsIndependence::ALL => &[],
                vk::ShaderFloatControlsIndependence::TYPE_32_ONLY => &[0, 2],
                _ => &[0, 1, 2],
            };
            let all = equal.iter().filter(|i| exists[**i]).all(|i| allowed[*i]);
            equal.iter().for_each(|i| allowed[*i] = all && exists[*i]);
        }
        self
    }
}
