//! What a device can do.

use super::Context;
use super::instance::Instance;
use crate::compile::spirv::{SPIRVOptions, SPIRVWriter};
use crate::device::{BackendKind, DeviceInfo, DeviceKind};
use crate::ir::{HalfCast, Scalar, Target, TextureModel, TileShape};
use crate::texture::TextureFormat;
use ash::vk;
use std::collections::HashSet;
use std::ffi::{CStr, c_void};
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

/// The structure of `VK_KHR_shader_fma`, which is newer than `ash`.
#[repr(C)]
pub(super) struct ShaderFMAFeatures {
    ty: vk::StructureType,
    pub(super) next: *mut c_void,
    pub(super) float16: vk::Bool32,
    pub(super) float32: vk::Bool32,
    pub(super) float64: vk::Bool32,
}

impl Default for ShaderFMAFeatures {
    fn default() -> Self {
        Self {
            ty: <Self as vk::TaggedStructure>::STRUCTURE_TYPE,
            next: std::ptr::null_mut(),
            float16: vk::FALSE,
            float32: vk::FALSE,
            float64: vk::FALSE,
        }
    }
}

// SAFETY: number and layout are those of `VkPhysicalDeviceShaderFmaFeaturesKHR`
// in the Vulkan headers.
unsafe impl vk::TaggedStructure for ShaderFMAFeatures {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1000579000);
}

// SAFETY: the specification lets it extend this structure.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for ShaderFMAFeatures {}
// SAFETY: as above.
unsafe impl vk::ExtendsDeviceCreateInfo for ShaderFMAFeatures {}

/// The structure of `VK_KHR_unified_image_layouts`, which is newer than `ash`.
#[repr(C)]
pub(super) struct UnifiedLayoutsFeatures {
    ty: vk::StructureType,
    pub(super) next: *mut c_void,
    pub(super) layouts: vk::Bool32,
    video: vk::Bool32,
}

impl Default for UnifiedLayoutsFeatures {
    fn default() -> Self {
        Self {
            ty: <Self as vk::TaggedStructure>::STRUCTURE_TYPE,
            next: std::ptr::null_mut(),
            layouts: vk::FALSE,
            video: vk::FALSE,
        }
    }
}

// SAFETY: number and layout are those of
// `VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR` in the Vulkan headers.
unsafe impl vk::TaggedStructure for UnifiedLayoutsFeatures {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1000527000);
}

// SAFETY: the specification lets it extend this structure.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for UnifiedLayoutsFeatures {}
// SAFETY: as above.
unsafe impl vk::ExtendsDeviceCreateInfo for UnifiedLayoutsFeatures {}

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

/// The features that Vulkan 1.3 made of extensions, each in a structure of its
/// own: that way they can be asked for in both versions.
#[derive(Default)]
pub(super) struct Later {
    pub(super) synchronization: vk::PhysicalDeviceSynchronization2Features<'static>,
    pub(super) rendering: vk::PhysicalDeviceDynamicRenderingFeatures<'static>,
    pub(super) subgroups: vk::PhysicalDeviceSubgroupSizeControlFeatures<'static>,
    pub(super) dot_products: vk::PhysicalDeviceShaderIntegerDotProductFeatures<'static>,
    pub(super) demotion: vk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures<'static>,
    pub(super) maintenance: vk::PhysicalDeviceMaintenance4Features<'static>,
}

impl Later {
    const EXTENSIONS: [&'static CStr; 6] = [
        ash::khr::synchronization2::NAME,
        ash::khr::dynamic_rendering::NAME,
        ash::ext::subgroup_size_control::NAME,
        ash::khr::shader_integer_dot_product::NAME,
        ash::ext::shader_demote_to_helper_invocation::NAME,
        ash::khr::maintenance4::NAME,
    ];

    /// Functions that have another name while they belong to an extension.
    pub(super) const FUNCTIONS: [(&'static CStr, &'static CStr); 4] = [
        (c"vkCmdPipelineBarrier2", c"vkCmdPipelineBarrier2KHR"),
        (c"vkQueueSubmit2", c"vkQueueSubmit2KHR"),
        (c"vkCmdBeginRendering", c"vkCmdBeginRenderingKHR"),
        (c"vkCmdEndRendering", c"vkCmdEndRenderingKHR"),
    ];

    /// What every device needs; the rest it can do without.
    fn is_enough(&self) -> bool {
        let needed = [
            self.synchronization.synchronization2,
            self.rendering.dynamic_rendering,
            self.subgroups.subgroup_size_control,
            self.subgroups.compute_full_subgroups,
            self.demotion.shader_demote_to_helper_invocation,
        ];
        !needed.contains(&vk::FALSE)
    }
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
    const PRESENT_FENCES: &CStr = ash::ext::swapchain_maintenance1::NAME;

    /// What the device can do, or `None` if it lacks something every kernel
    /// may use.
    pub fn of(instance: &Instance, device: vk::PhysicalDevice, index: usize, checked: bool) -> Option<Self> {
        let functions = &instance.instance;
        // SAFETY: the device is one of the instance; each structure in the
        // chains is known to devices of the version or extension asked for.
        unsafe {
            let base = functions.get_physical_device_properties(device);
            let version = base.api_version.min(instance.version);
            if version < vk::API_VERSION_1_2 {
                return None;
            }
            let is_1_3 = version >= vk::API_VERSION_1_3;
            let known = functions.enumerate_device_extension_properties(device).ok()?;
            let extensions = Self::extensions(instance, &known, is_1_3);

            let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut later = Later::default();
            let mut atomics = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
            let mut matrix = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let mut reconvergence = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
            let mut fma = ShaderFMAFeatures::default();
            let mut unified = UnifiedLayoutsFeatures::default();
            #[cfg(feature = "surface")]
            let mut fences = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default();
            let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut v11).push_next(&mut v12);
            // (Drivers leave structures alone that they do not know: false.)
            features = features
                .push_next(&mut later.synchronization)
                .push_next(&mut later.rendering)
                .push_next(&mut later.subgroups)
                .push_next(&mut later.dot_products)
                .push_next(&mut later.demotion)
                .push_next(&mut later.maintenance);
            if extensions.contains(Self::FLOAT_ATOMICS) {
                features = features.push_next(&mut atomics);
            }
            if extensions.contains(Self::MATRIX) {
                features = features.push_next(&mut matrix);
            }
            if extensions.contains(Self::RECONVERGENCE) {
                features = features.push_next(&mut reconvergence);
            }
            if extensions.contains(Self::FMA) {
                features = features.push_next(&mut fma);
            }
            if extensions.contains(Self::LAYOUTS) {
                features = features.push_next(&mut unified);
            }
            #[cfg(feature = "surface")]
            if extensions.contains(Self::PRESENT_FENCES) {
                features = features.push_next(&mut fences);
            }
            functions.get_physical_device_features2(device, &mut features);
            let core = features.features;

            let mut subgroups = vk::PhysicalDeviceVulkan11Properties::default();
            let mut floats = vk::PhysicalDeviceVulkan12Properties::default();
            let mut sizes = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut limited = vk::PhysicalDeviceMaintenance4Properties::default();
            let mut import = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut properties = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut subgroups)
                .push_next(&mut floats)
                .push_next(&mut sizes)
                .push_next(&mut limited);
            if extensions.contains(Self::IMPORT) {
                properties = properties.push_next(&mut import);
            }
            functions.get_physical_device_properties2(device, &mut properties);
            let limits = base.limits;

            let operations = vk::SubgroupFeatureFlags::BASIC
                | vk::SubgroupFeatureFlags::VOTE
                | vk::SubgroupFeatureFlags::ARITHMETIC
                | vk::SubgroupFeatureFlags::SHUFFLE;
            let needed = [
                core.shader_int64,
                core.shader_int16,
                core.shader_storage_image_read_without_format,
                core.shader_storage_image_write_without_format,
                core.shader_sampled_image_array_dynamic_indexing,
                core.shader_storage_image_array_dynamic_indexing,
                v11.storage_buffer16_bit_access,
                v12.shader_int8,
                v12.storage_buffer8_bit_access,
                v12.buffer_device_address,
                v12.timeline_semaphore,
                v12.runtime_descriptor_array,
                v12.shader_sampled_image_array_non_uniform_indexing,
                v12.shader_storage_image_array_non_uniform_indexing,
                v12.descriptor_binding_partially_bound,
                v12.descriptor_binding_update_unused_while_pending,
                v12.descriptor_binding_sampled_image_update_after_bind,
                v12.descriptor_binding_storage_image_update_after_bind,
                v12.shader_subgroup_extended_types,
            ];
            let families = functions.get_physical_device_queue_family_properties(device);
            if needed.contains(&vk::FALSE)
                || !later.is_enough()
                || Context::choose_families(&families).is_none()
                || !subgroups.subgroup_supported_operations.contains(operations)
                || !subgroups.subgroup_supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
            {
                return None;
            }

            let (least, most) = (sizes.min_subgroup_size, sizes.max_subgroup_size);
            // (With one size there is nothing to choose, and to ask for it would only limit how
            // many subgroups a workgroup has.)
            let fixes = least != most && sizes.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
            // Wide subgroups leave few registers to each lane on Intel's GPUs.
            const INTEL: u32 = 0x8086;
            let wish = if base.vendor_id == INTEL { 16 } else { 32 };
            let lanes = if fixes { wish.clamp(least, most) } else { subgroups.subgroup_size };
            if !fixes && least != most {
                return None;
            }

            let kind = match base.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => DeviceKind::Discrete,
                vk::PhysicalDeviceType::CPU => DeviceKind::Software,
                _ => DeviceKind::Integrated,
            };
            let memory = functions.get_physical_device_memory_properties(device);
            let heaps = memory.memory_heaps_as_slice().iter();
            let heaps = heaps.filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
            let max_workgroup = limits.max_compute_work_group_size;
            let has = |feature: vk::Bool32| feature == vk::TRUE;
            let float16 = has(v12.shader_float16);
            // Those of Mesa's software rasterizer are not atomic: sums of many threads miss
            // some (seen with 25.0, where every other atomic operation is right).
            let is_software = kind == DeviceKind::Software;
            let float_atomics = [
                !is_software && has(atomics.shader_buffer_float32_atomic_add),
                !is_software
                    && has(atomics.shader_shared_float32_atomic_add)
                    && has(atomics.shader_shared_float32_atomics),
            ];
            let filters = |format: &TextureFormat| {
                let known = functions
                    .get_physical_device_format_properties(device, super::super::VulkanBackend::format(*format));
                known.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
            };
            let info = DeviceInfo {
                backend: BackendKind::Vulkan,
                index,
                name: base.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                kind,
                memory: heaps.map(|heap| heap.size).sum(),
                unified_memory: kind != DeviceKind::Discrete,
                subgroup_size: lanes,
                max_workgroup_invocations: limits
                    .max_compute_work_group_invocations
                    .min(max_workgroup[0])
                    .min(if fixes { lanes.saturating_mul(sizes.max_compute_workgroup_subgroups) } else { u32::MAX }),
                max_shared_memory: limits.max_compute_shared_memory_size,
                max_allocation: if has(later.maintenance.maintenance4) {
                    limited.max_buffer_size.min(subgroups.max_memory_allocation_size)
                } else {
                    subgroups.max_memory_allocation_size
                },
                float64: has(core.shader_float64),
                float16,
                atomic64: has(v12.shader_buffer_int64_atomics) && has(v12.shader_shared_int64_atomics),
                float32_filter: TextureFormat::ALL.iter().filter(|format| format.is_float32()).all(filters),
                indirect_draws: has(core.draw_indirect_first_instance),
            };
            let mut tiles = Vec::new();
            if has(matrix.cooperative_matrix) {
                tiles = Self::tiles(instance, device);
            }
            // Matrices need the memory model, which needs its largest scope
            // for the atomic operations of kernels.
            if !is_1_3 || !float16 || !has(v12.vulkan_memory_model) || !has(v12.vulkan_memory_model_device_scope) {
                tiles.clear();
            }
            let options = SPIRVOptions {
                push_constants: limits.max_push_constants_size.min(256),
                lanes,
                float16,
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
                maximal_reconvergence: has(reconvergence.shader_maximal_reconvergence),
                minor_version: if is_1_3 { 6 } else { 5 },
                dot_products: has(later.dot_products.shader_integer_dot_product),
                // As for buffers: kernels are written for both or none.
                shared_float_atomics: float_atomics == [true; 2],
            }
            .settled(
                [floats.rounding_mode_independence, floats.denorm_behavior_independence],
                [float16, true, has(core.shader_float64)],
            );
            let target = Target {
                backend: BackendKind::Vulkan,
                checked,
                subgroup_size: lanes,
                textures: TextureModel::Hardware,
                own_math: true,
                fma: true,
                exact_fma: options.fma[1] && (options.fma[2] || !info.float64),
                reductions: Self::reductions(float16, has(core.shader_float64)),
                float_atomics: float_atomics == [true; 2],
                shared_float_atomics: float_atomics == [true; 2],
                shared_words: if float16 { &[Scalar::Bool] } else { &[Scalar::Bool, Scalar::F16] },
                halves: HalfCast::Limited,
                long_loops: false,
                tiles,
                tile_alignment: SPIRVWriter::TILE_ALIGNMENT,
                max_groups: limits.max_compute_work_group_count,
                max_invocations: None,
                // Mesa's software rasterizer has room for 80 conditions, and says nothing
                // about more, but takes them for true or crashes.
                deepest: if is_software { 72 } else { Target::DEEPEST },
            };
            let imports = Self::imports(functions, device, extensions.contains(Self::IMPORT));
            Some(Self {
                info,
                target,
                options,
                extensions,
                fixes_subgroups: fixes,
                max_subgroups: sizes.max_compute_workgroup_subgroups,
                max_workgroup,
                descriptors: Self::descriptors(&floats, &limits),
                import_alignment: if imports { import.min_imported_host_pointer_alignment } else { 0 },
                float_atomics,
                full_indices: has(core.full_draw_index_uint32),
                draws_at_once: if has(core.multi_draw_indirect) { limits.max_draw_indirect_count.max(1) } else { 1 },
                is_1_3,
                has_maintenance: has(later.maintenance.maintenance4),
                unifies_layouts: has(unified.layouts),
                #[cfg(feature = "surface")]
                tells_shown: has(fences.swapchain_maintenance1),
            })
        }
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
            .usage(super::super::VulkanAllocation::USAGE)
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

/// The queues of a kind.
pub(super) struct Family {
    pub(super) index: u32,
    pub(super) queues: Vec<Arc<Mutex<vk::Queue>>>,
    pub(super) next: AtomicUsize,
    pub(super) copies_texels: bool,
}
