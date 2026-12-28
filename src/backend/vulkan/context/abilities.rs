//! What a device can do.

use super::Context;
use super::features::{Features, Later};
use super::instance::Instance;
use crate::backend::vulkan::texture::VulkanTexture;
use crate::compile::spirv::{SPIRVOptions, SPIRVWriter};
use crate::device::{BackendKind, DeviceInfo, DeviceKind};
use crate::ir::{HalfCast, Scalar, Target, TextureModel, TileShape};
use crate::texture::TextureFormat;
use ash::vk;
use std::collections::HashSet;
use std::ffi::CStr;

/// Limits and other numbers of a device.
#[derive(Default)]
struct Properties {
    subgroups: vk::PhysicalDeviceVulkan11Properties<'static>,
    floats: vk::PhysicalDeviceVulkan12Properties<'static>,
    sizes: vk::PhysicalDeviceSubgroupSizeControlProperties<'static>,
    limited: vk::PhysicalDeviceMaintenance4Properties<'static>,
    import: vk::PhysicalDeviceExternalMemoryHostPropertiesEXT<'static>,
}

impl Properties {
    fn of(functions: &ash::Instance, device: vk::PhysicalDevice, extensions: &HashSet<&'static CStr>) -> Self {
        let mut found = Self::default();
        let mut properties = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut found.subgroups)
            .push_next(&mut found.floats)
            .push_next(&mut found.sizes)
            .push_next(&mut found.limited);
        if extensions.contains(Abilities::IMPORT) {
            properties = properties.push_next(&mut found.import);
        }
        // SAFETY: as for the features.
        unsafe { functions.get_physical_device_properties2(device, &mut properties) };
        found
    }

    /// Whether subgroups can do what every kernel may ask for.
    fn is_enough(&self) -> bool {
        let operations = vk::SubgroupFeatureFlags::BASIC
            | vk::SubgroupFeatureFlags::VOTE
            | vk::SubgroupFeatureFlags::ARITHMETIC
            | vk::SubgroupFeatureFlags::SHUFFLE;
        self.subgroups.subgroup_supported_operations.contains(operations)
            && self.subgroups.subgroup_supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
    }

    /// Lanes of a subgroup, and whether kernels have to ask for them. `None` if nobody can know.
    fn lanes(&self, vendor: u32) -> Option<(u32, bool)> {
        let (least, most) = (self.sizes.min_subgroup_size, self.sizes.max_subgroup_size);
        // (With one size there is nothing to choose, and to ask for it would only limit how
        // many subgroups a workgroup has.)
        let is_free = self.sizes.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
        // Wide subgroups leave few registers to each lane on Intel's GPUs.
        const INTEL: u32 = 0x8086;
        let wish = if vendor == INTEL { 16 } else { 32 };
        match (least == most, is_free) {
            (true, _) => Some((self.subgroups.subgroup_size, false)),
            (false, true) => Some((wish.clamp(least, most), true)),
            (false, false) => None,
        }
    }
}

/// What a physical device can do, as far as Mibri cares.
pub struct Abilities {
    pub info: DeviceInfo,
    pub target: Target,
    pub options: SPIRVOptions,
    pub(super) extensions: HashSet<&'static CStr>,
    /// Kernels need a certain size of subgroups.
    pub fixes_subgroups: bool,
    max_subgroups: u32,
    pub max_workgroup: [u32; 3],
    /// Descriptors of textures, samplers and storage textures.
    pub descriptors: [u32; 3],
    pub import_alignment: u64,
    pub(super) float_atomics: [bool; 2],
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
    pub(super) const FLOAT_ATOMICS: &CStr = ash::ext::shader_atomic_float::NAME;
    pub(super) const MATRIX: &CStr = ash::khr::cooperative_matrix::NAME;
    const IMPORT: &CStr = ash::ext::external_memory_host::NAME;
    pub(super) const RECONVERGENCE: &CStr = c"VK_KHR_shader_maximal_reconvergence";
    pub(super) const FMA: &CStr = c"VK_KHR_shader_fma";
    pub(super) const BUDGET: &CStr = ash::ext::memory_budget::NAME;
    pub(super) const LAYOUTS: &CStr = c"VK_KHR_unified_image_layouts";
    #[cfg(feature = "surface")]
    const SWAPCHAIN: &CStr = ash::khr::swapchain::NAME;
    #[cfg(feature = "surface")]
    pub(super) const PRESENT_FENCES: &CStr = ash::ext::swapchain_maintenance1::NAME;

    /// What the device can do, or `None` if it lacks something every kernel
    /// may use.
    pub fn of(instance: &Instance, device: vk::PhysicalDevice, index: usize, checked: bool) -> Option<Self> {
        let functions = &instance.instance;
        // SAFETY: the device is one of the instance.
        let (base, known, families) = unsafe {
            let known = functions.enumerate_device_extension_properties(device);
            let families = functions.get_physical_device_queue_family_properties(device);
            (functions.get_physical_device_properties(device), known, families)
        };
        let version = base.api_version.min(instance.version);
        if version < vk::API_VERSION_1_2 {
            return None;
        }
        let is_1_3 = version >= vk::API_VERSION_1_3;
        let extensions = Self::extensions(instance, &known.ok()?, is_1_3);
        let features = Features::of(functions, device, &extensions);
        let properties = Properties::of(functions, device, &extensions);
        if !features.is_enough() || !properties.is_enough() || Context::choose_families(&families).is_none() {
            return None;
        }
        let (lanes, fixes_subgroups) = properties.lanes(base.vendor_id)?;
        let has = |feature: vk::Bool32| feature == vk::TRUE;
        let info = Self::describe(functions, device, index, &base, &features, &properties, (lanes, fixes_subgroups));
        // Those of Mesa's software rasterizer are not atomic: sums of many threads miss
        // some (seen with 25.0, where every other atomic operation is right).
        let is_software = info.kind == DeviceKind::Software;
        let atomics = &features.atomics;
        let float_atomics = [
            !is_software && has(atomics.shader_buffer_float32_atomic_add),
            !is_software && has(atomics.shader_shared_float32_atomic_add) && has(atomics.shader_shared_float32_atomics),
        ];
        // Matrices need the memory model, which needs its largest scope
        // for the atomic operations of kernels.
        let has_model = has(features.v12.vulkan_memory_model) && has(features.v12.vulkan_memory_model_device_scope);
        let has_tiles = has(features.matrix.cooperative_matrix) && is_1_3 && info.float16 && has_model;
        let limits = &base.limits;
        let options = Self::spirv_options(&info, limits, &features, &properties, is_1_3, float_atomics);
        let target = Target {
            backend: BackendKind::Vulkan,
            checked,
            subgroup_size: lanes,
            textures: TextureModel::Hardware,
            own_math: true,
            fma: true,
            exact_fma: options.fma[1] && (options.fma[2] || !info.float64),
            reductions: Self::reductions(info.float16, info.float64),
            float_atomics: float_atomics == [true; 2],
            shared_float_atomics: float_atomics == [true; 2],
            shared_words: if info.float16 { &[Scalar::Bool] } else { &[Scalar::Bool, Scalar::F16] },
            halves: HalfCast::Limited,
            long_loops: false,
            tiles: if has_tiles { Self::tiles(instance, device) } else { Vec::new() },
            tile_alignment: SPIRVWriter::TILE_ALIGNMENT,
            max_groups: limits.max_compute_work_group_count,
            max_invocations: None,
            // Mesa's software rasterizer has room for 80 conditions, and says nothing
            // about more, but takes them for true or crashes.
            deepest: if is_software { 72 } else { Target::DEEPEST },
        };
        let imports = Self::imports(functions, device, extensions.contains(Self::IMPORT));
        let draws_at_once =
            if has(features.core.multi_draw_indirect) { limits.max_draw_indirect_count.max(1) } else { 1 };
        Some(Self {
            info,
            target,
            options,
            extensions,
            fixes_subgroups,
            max_subgroups: properties.sizes.max_compute_workgroup_subgroups,
            max_workgroup: limits.max_compute_work_group_size,
            descriptors: Self::descriptors(&properties.floats, limits),
            import_alignment: if imports { properties.import.min_imported_host_pointer_alignment } else { 0 },
            float_atomics,
            full_indices: has(features.core.full_draw_index_uint32),
            draws_at_once,
            is_1_3,
            has_maintenance: has(features.later.maintenance.maintenance4),
            unifies_layouts: has(features.unified.layouts),
            #[cfg(feature = "surface")]
            tells_shown: has(features.fences.swapchain_maintenance1),
        })
    }

    /// What programs get to know of the device. `lanes` are those of a subgroup, and whether
    /// kernels have to ask for them.
    fn describe(
        functions: &ash::Instance,
        device: vk::PhysicalDevice,
        index: usize,
        base: &vk::PhysicalDeviceProperties,
        features: &Features,
        properties: &Properties,
        (lanes, fixes): (u32, bool),
    ) -> DeviceInfo {
        let has = |feature: vk::Bool32| feature == vk::TRUE;
        let kind = match base.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => DeviceKind::Discrete,
            vk::PhysicalDeviceType::CPU => DeviceKind::Software,
            _ => DeviceKind::Integrated,
        };
        // SAFETY: the device is one of the instance.
        let memory = unsafe { functions.get_physical_device_memory_properties(device) };
        let heaps = memory.memory_heaps_as_slice().iter();
        let heaps = heaps.filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
        let filters = |format: &TextureFormat| {
            // SAFETY: as above.
            let known =
                unsafe { functions.get_physical_device_format_properties(device, VulkanTexture::format_of(*format)) };
            known.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
        };
        let (limits, subgroups) = (&base.limits, &properties.subgroups);
        let most_in_subgroups =
            if fixes { lanes.saturating_mul(properties.sizes.max_compute_workgroup_subgroups) } else { u32::MAX };
        DeviceInfo {
            backend: BackendKind::Vulkan,
            index,
            name: base.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            kind,
            memory: heaps.map(|heap| heap.size).sum(),
            unified_memory: kind != DeviceKind::Discrete,
            subgroup_size: lanes,
            max_workgroup_invocations: limits
                .max_compute_work_group_invocations
                .min(limits.max_compute_work_group_size[0])
                .min(most_in_subgroups),
            max_shared_memory: limits.max_compute_shared_memory_size,
            max_allocation: if has(features.later.maintenance.maintenance4) {
                properties.limited.max_buffer_size.min(subgroups.max_memory_allocation_size)
            } else {
                subgroups.max_memory_allocation_size
            },
            float64: has(features.core.shader_float64),
            float16: has(features.v12.shader_float16),
            atomic64: has(features.v12.shader_buffer_int64_atomics) && has(features.v12.shader_shared_int64_atomics),
            float32_filter: TextureFormat::ALL.iter().filter(|format| format.is_float32()).all(filters),
            indirect_draws: has(features.core.draw_indirect_first_instance),
        }
    }

    /// What modules for the device may use.
    fn spirv_options(
        info: &DeviceInfo,
        limits: &vk::PhysicalDeviceLimits,
        features: &Features,
        properties: &Properties,
        is_1_3: bool,
        float_atomics: [bool; 2],
    ) -> SPIRVOptions {
        let has = |feature: vk::Bool32| feature == vk::TRUE;
        let (floats, fma) = (&properties.floats, &features.fma);
        SPIRVOptions {
            push_constants: limits.max_push_constants_size.min(256),
            lanes: info.subgroup_size,
            float16: info.float16,
            fma: [has(fma.float16), has(fma.float32), has(fma.float64)],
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
            minor_version: if is_1_3 { 6 } else { 5 },
            dot_products: has(features.later.dot_products.shader_integer_dot_product),
            // As for buffers: kernels are written for both or none.
            shared_float_atomics: float_atomics == [true; 2],
        }
        .settled(
            [floats.rounding_mode_independence, floats.denorm_behavior_independence],
            [info.float16, true, info.float64],
        )
    }

    /// Those of the extensions of a device that Mibri makes use of.
    fn extensions(instance: &Instance, known: &[vk::ExtensionProperties], is_1_3: bool) -> HashSet<&'static CStr> {
        let mut extensions: HashSet<&'static CStr> = HashSet::new();
        let wanted = [
            Self::FLOAT_ATOMICS,
            Self::MATRIX,
            Self::IMPORT,
            Self::RECONVERGENCE,
            Self::FMA,
            Self::BUDGET,
            Self::LAYOUTS,
        ];
        let later = if is_1_3 { &[] } else { &Later::EXTENSIONS[..] };
        let wanted = wanted.into_iter().chain(later.iter().copied());
        let wanted = wanted.chain(instance.window_extensions().iter().copied());
        for name in wanted {
            if known.iter().any(|e| e.extension_name_as_c_str() == Ok(name)) {
                extensions.insert(name);
            }
        }
        extensions
    }

    /// Whether buffers can lie in memory of the host.
    fn imports(functions: &ash::Instance, device: vk::PhysicalDevice, is_known: bool) -> bool {
        let info = vk::PhysicalDeviceExternalBufferInfo::default()
            .usage(crate::backend::vulkan::VulkanAllocation::USAGE)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let mut properties = vk::ExternalBufferProperties::default();
        if is_known {
            // SAFETY: the structures live until after the call, and the device has the
            // extension that the kind of handle belongs to.
            unsafe { functions.get_physical_device_external_buffer_properties(device, &info, &mut properties) };
        }
        let features = properties.external_memory_properties.external_memory_features;
        // (An allocation is for one buffer, but says so only where that may be asked for.)
        features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
            && !features.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY)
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

    /// How many textures, samplers and storage textures can exist at a time.
    fn descriptors(floats: &vk::PhysicalDeviceVulkan12Properties, limits: &vk::PhysicalDeviceLimits) -> [u32; 3] {
        let share = floats.max_per_stage_update_after_bind_resources;
        let images = [
            floats
                .max_per_stage_descriptor_update_after_bind_sampled_images
                .min(floats.max_descriptor_set_update_after_bind_sampled_images)
                .min(share / 2),
            floats
                .max_per_stage_descriptor_update_after_bind_storage_images
                .min(floats.max_descriptor_set_update_after_bind_storage_images)
                .min(share / 4),
        ];
        let samplers = floats
            .max_per_stage_descriptor_update_after_bind_samplers
            .min(floats.max_descriptor_set_update_after_bind_samplers)
            .min(limits.max_sampler_allocation_count);
        [images[0].min(1 << 16), samplers.min(1 << 10), images[1].min(1 << 14)]
    }

    /// Whether subgroups of a workgroup can be given a size.
    pub fn allows_subgroups(&self, invocations: u32) -> bool {
        !self.fixes_subgroups || invocations.div_ceil(self.info.subgroup_size) <= self.max_subgroups
    }

    #[cfg(feature = "surface")]
    pub fn can_present(&self) -> bool {
        self.extensions.contains(Self::SWAPCHAIN)
    }

    pub(super) fn tiles(instance: &Instance, device: vk::PhysicalDevice) -> Vec<TileShape> {
        let scalar = |ty: vk::ComponentTypeKHR| match ty {
            vk::ComponentTypeKHR::FLOAT16 => Some(Scalar::F16),
            vk::ComponentTypeKHR::FLOAT32 => Some(Scalar::F32),
            vk::ComponentTypeKHR::SINT8 => Some(Scalar::I8),
            vk::ComponentTypeKHR::UINT8 => Some(Scalar::U8),
            vk::ComponentTypeKHR::SINT32 => Some(Scalar::I32),
            vk::ComponentTypeKHR::UINT32 => Some(Scalar::U32),
            _ => None,
        };
        let functions = ash::khr::cooperative_matrix::Instance::new(&instance.entry, &instance.instance);
        // SAFETY: the device has the extension.
        let list = unsafe { functions.get_physical_device_cooperative_matrix_properties(device) }.unwrap_or_default();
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
