use crate::backend::Slots;
use crate::compile::spirv::{SPIRVOptions, SPIRVWriter};
use crate::device::{BackendKind, DeviceInfo, DeviceKind, Lock, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Scalar, Target, TextureModel, TileShape};
use crate::memory::MemoryStatus;
use crate::texture::TextureFormat;
use ash::vk;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};
use std::collections::HashSet;
use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// The structure of `VK_KHR_shader_fma`, which is newer than `ash`.
#[repr(C)]
struct ShaderFMAFeatures {
    ty: vk::StructureType,
    next: *mut c_void,
    float16: vk::Bool32,
    float32: vk::Bool32,
    float64: vk::Bool32,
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

/// A connection to the Vulkan loader.
pub struct Instance {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    /// The version that was asked for: no device is used as a newer one.
    version: u32,
    /// The extensions that are there, of those that windows need.
    #[cfg(feature = "surface")]
    extensions: Vec<&'static CStr>,
}

impl Instance {
    const VALIDATION: &CStr = c"VK_LAYER_KHRONOS_validation";

    pub fn new(validation: bool) -> Result<Arc<Self>> {
        // SAFETY: loading the system's Vulkan loader runs its initializers.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| Error::Unavailable(format!("Vulkan: {e}")))?;
        // SAFETY: the pointers in the structures live until after each call.
        unsafe {
            let version = entry.try_enumerate_instance_version().ok().flatten().unwrap_or(vk::API_VERSION_1_0);
            if version < vk::API_VERSION_1_2 {
                return Err(Error::Unavailable("the Vulkan loader is older than 1.2".to_owned()));
            }
            let version = version.min(vk::API_VERSION_1_3);
            let application = vk::ApplicationInfo::default().api_version(version).engine_name(c"Mibri");
            let mut layers = Vec::new();
            if validation {
                let known = entry.enumerate_instance_layer_properties().unwrap_or_default();
                if known.iter().any(|l| l.layer_name_as_c_str() == Ok(Self::VALIDATION)) {
                    layers.push(Self::VALIDATION.as_ptr());
                }
            }
            let known = entry.enumerate_instance_extension_properties(None).map_err(Context::error)?;
            let is_known = |name: &&CStr| known.iter().any(|e| e.extension_name_as_c_str() == Ok(*name));
            let extensions: Vec<_> = Self::extensions().iter().copied().filter(is_known).collect();
            let names: Vec<_> = extensions.iter().map(|name| name.as_ptr()).collect();
            let info = vk::InstanceCreateInfo::default()
                .application_info(&application)
                .enabled_layer_names(&layers)
                .enabled_extension_names(&names);
            let instance = entry.create_instance(&info, None).map_err(Context::error)?;
            Ok(Arc::new(Self {
                entry,
                instance,
                version,
                #[cfg(feature = "surface")]
                extensions,
            }))
        }
    }

    #[cfg(feature = "surface")]
    fn extensions() -> &'static [&'static CStr] {
        &[
            ash::khr::surface::NAME,
            ash::khr::xlib_surface::NAME,
            ash::khr::xcb_surface::NAME,
            ash::khr::wayland_surface::NAME,
            ash::khr::win32_surface::NAME,
            ash::khr::android_surface::NAME,
        ]
    }

    #[cfg(not(feature = "surface"))]
    fn extensions() -> &'static [&'static CStr] {
        &[]
    }

    /// Whether the functions of an extension can be called.
    #[cfg(feature = "surface")]
    pub fn has(&self, extension: &CStr) -> bool {
        self.extensions.contains(&extension)
    }

    pub fn devices(&self) -> Vec<vk::PhysicalDevice> {
        // SAFETY: the instance is valid.
        unsafe { self.instance.enumerate_physical_devices() }.unwrap_or_default()
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: devices keep the instance, so none is left.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// What a physical device can do, as far as Mibri cares.
pub struct Abilities {
    pub info: DeviceInfo,
    pub target: Target,
    pub options: SPIRVOptions,
    extensions: HashSet<&'static CStr>,
    /// Kernels need a certain size of subgroups.
    pub fixes_subgroups: bool,
    max_subgroups: u32,
    pub max_workgroup: [u32; 3],
    /// Descriptors of textures, samplers and storage textures.
    pub descriptors: [u32; 3],
    pub import_alignment: u64,
    float_atomics: [bool; 2],
    full_indices: bool,
    /// Indirect draws that one command does.
    pub draws_at_once: u32,
    /// Whether descriptors can change while work runs that does not use them.
    updates_unused: bool,
    /// Whether Vulkan 1.3 is there, and not only the parts of it that Mibri
    /// needs, as extensions of 1.2.
    is_1_3: bool,
    has_maintenance: bool,
}

/// The features that Vulkan 1.3 made of extensions, each in a structure of its
/// own: that way they can be asked for in both versions.
#[derive(Default)]
struct Later {
    synchronization: vk::PhysicalDeviceSynchronization2Features<'static>,
    rendering: vk::PhysicalDeviceDynamicRenderingFeatures<'static>,
    subgroups: vk::PhysicalDeviceSubgroupSizeControlFeatures<'static>,
    dot_products: vk::PhysicalDeviceShaderIntegerDotProductFeatures<'static>,
    demotion: vk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures<'static>,
    maintenance: vk::PhysicalDeviceMaintenance4Features<'static>,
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
    const FUNCTIONS: [(&'static CStr, &'static CStr); 4] = [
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
    const FLOAT_ATOMICS: &CStr = ash::ext::shader_atomic_float::NAME;
    const MATRIX: &CStr = ash::khr::cooperative_matrix::NAME;
    const IMPORT: &CStr = ash::ext::external_memory_host::NAME;
    const RECONVERGENCE: &CStr = c"VK_KHR_shader_maximal_reconvergence";
    const FMA: &CStr = c"VK_KHR_shader_fma";
    const BUDGET: &CStr = ash::ext::memory_budget::NAME;
    #[cfg(feature = "surface")]
    const SWAPCHAIN: &CStr = ash::khr::swapchain::NAME;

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
            let mut extensions: HashSet<&'static CStr> = HashSet::new();
            let wanted =
                [Self::FLOAT_ATOMICS, Self::MATRIX, Self::IMPORT, Self::RECONVERGENCE, Self::FMA, Self::BUDGET];
            let later = if is_1_3 { &[] } else { &Later::EXTENSIONS[..] };
            let wanted = wanted.into_iter().chain(later.iter().copied());
            #[cfg(feature = "surface")]
            let wanted = wanted.chain([Self::SWAPCHAIN]);
            for name in wanted {
                if known.iter().any(|e| e.extension_name_as_c_str() == Ok(name)) {
                    extensions.insert(name);
                }
            }

            let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut later = Later::default();
            let mut atomics = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
            let mut matrix = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let mut reconvergence = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
            let mut fma = ShaderFMAFeatures::default();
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
                v11.storage_buffer16_bit_access,
                v12.shader_int8,
                v12.storage_buffer8_bit_access,
                v12.buffer_device_address,
                v12.timeline_semaphore,
                v12.runtime_descriptor_array,
                v12.shader_sampled_image_array_non_uniform_indexing,
                v12.shader_storage_image_array_non_uniform_indexing,
                v12.descriptor_binding_partially_bound,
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
            let fixes = sizes.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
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
            let float_atomics = [
                has(atomics.shader_buffer_float32_atomic_add),
                has(atomics.shader_shared_float32_atomic_add) && has(atomics.shader_shared_float32_atomics),
            ];
            let filters = |format: &TextureFormat| {
                let known =
                    functions.get_physical_device_format_properties(device, super::VulkanBackend::format(*format));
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
                max_workgroup_invocations: limits.max_compute_work_group_invocations.min(max_workgroup[0]),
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
                reductions: Target::WORDS,
                float_atomics: float_atomics == [true; 2],
                long_loops: false,
                tiles,
                tile_alignment: SPIRVWriter::TILE_ALIGNMENT,
                max_groups: limits.max_compute_work_group_count,
                max_invocations: None,
            };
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
            Some(Self {
                info,
                target,
                options,
                extensions,
                fixes_subgroups: fixes,
                max_subgroups: sizes.max_compute_workgroup_subgroups,
                max_workgroup,
                descriptors: [images[0].min(1 << 16), samplers.min(1 << 10), images[1].min(1 << 14)],
                import_alignment: import.min_imported_host_pointer_alignment,
                float_atomics,
                full_indices: has(core.full_draw_index_uint32),
                draws_at_once: if has(core.multi_draw_indirect) { limits.max_draw_indirect_count.max(1) } else { 1 },
                updates_unused: has(v12.descriptor_binding_update_unused_while_pending),
                is_1_3,
                has_maintenance: has(later.maintenance.maintenance4),
            })
        }
    }

    /// Whether subgroups of a workgroup can be given a size.
    pub fn allows_subgroups(&self, invocations: u32) -> bool {
        !self.fixes_subgroups || invocations.div_ceil(self.info.subgroup_size) <= self.max_subgroups
    }

    #[cfg(feature = "surface")]
    pub fn can_present(&self) -> bool {
        self.extensions.contains(Self::SWAPCHAIN)
    }

    fn tiles(instance: &Instance, device: vk::PhysicalDevice) -> Vec<TileShape> {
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

/// What memory is allocated for.
#[derive(Clone, Copy)]
pub enum Resident {
    Buffer(vk::Buffer),
    Image(vk::Image),
}

/// The queues of a kind.
struct Family {
    index: u32,
    queues: Vec<Arc<Mutex<vk::Queue>>>,
    next: AtomicUsize,
    copies_texels: bool,
}

/// An open device.
pub struct Context {
    pub abilities: Abilities,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub layout: vk::PipelineLayout,
    pub set: vk::DescriptorSet,
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    allocator: Mutex<Option<Allocator>>,
    /// Bytes the allocator takes from the driver at once.
    memory_block: u64,
    slots: Mutex<[Slots; 3]>,
    /// Held shared while commands are submitted, and alone while a window
    /// takes its images back.
    pub images: RwLock<()>,
    /// For the kinds of queues, in order; kinds may share one.
    families: Vec<Family>,
    kinds: [usize; 3],
    /// The families' numbers.
    pub sharing: Vec<u32>,
    pub instance: Arc<Instance>,
}

impl Context {
    pub const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
        vk::ShaderStageFlags::COMPUTE.as_raw()
            | vk::ShaderStageFlags::VERTEX.as_raw()
            | vk::ShaderStageFlags::FRAGMENT.as_raw(),
    );

    /// Bytes of the first block of memory. What is larger than the next block
    /// gets an allocation of its own, of which drivers allow some thousands: of
    /// this size, they are enough for any card.
    const FIRST_BLOCK: u64 = 16 << 20;

    pub fn error(result: vk::Result) -> Error {
        match result {
            // The frontend makes room, and tries again.
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
                Error::OutOfMemory { bytes: 0 }
            }
            vk::Result::ERROR_DEVICE_LOST => {
                Error::DeviceLost { backend: BackendKind::Vulkan, message: result.to_string() }
            }
            _ => Self::failed(result.to_string()),
        }
    }

    pub fn failed(message: impl Into<String>) -> Error {
        Error::Driver { backend: BackendKind::Vulkan, message: message.into() }
    }

    /// Finds queues for each kind: beside each other if there are any.
    fn choose_families(families: &[vk::QueueFamilyProperties]) -> Option<([usize; 3], Vec<u32>)> {
        use vk::QueueFlags as Flags;
        let find = |has: Flags, lacks: Flags| {
            let fits = |f: &vk::QueueFamilyProperties| f.queue_flags.contains(has) && !f.queue_flags.intersects(lacks);
            families.iter().position(|f| f.queue_count > 0 && fits(f)).map(|i| i as u32)
        };
        let general = find(Flags::GRAPHICS | Flags::COMPUTE, Flags::empty())?;
        let compute = find(Flags::COMPUTE, Flags::GRAPHICS).unwrap_or(general);
        let unfit = Flags::GRAPHICS | Flags::COMPUTE | Flags::VIDEO_DECODE_KHR | Flags::VIDEO_ENCODE_KHR;
        let copy = find(Flags::TRANSFER, unfit).unwrap_or(compute);
        let mut distinct: Vec<u32> = Vec::new();
        let kinds = [general, compute, copy].map(|family| {
            distinct.iter().position(|f| *f == family).unwrap_or_else(|| {
                distinct.push(family);
                distinct.len() - 1
            })
        });
        Some((kinds, distinct))
    }

    pub fn new(
        instance: Arc<Instance>,
        physical: vk::PhysicalDevice,
        abilities: Abilities,
        memory_block: u64,
    ) -> Result<Arc<Self>> {
        /// Queues of a family that are used at the same time.
        const QUEUES: u32 = 4;
        const TEXEL: vk::Extent3D = vk::Extent3D { width: 1, height: 1, depth: 1 };
        let functions = &instance.instance;
        // SAFETY: the pointers in the structures live until after each call,
        // and only features and extensions the device has are asked for.
        unsafe {
            let properties = functions.get_physical_device_queue_family_properties(physical);
            let (kinds, families) = Self::choose_families(&properties)
                .ok_or_else(|| Error::Unavailable("the device has no queue for graphics and compute".to_owned()))?;
            let priorities = [1.0; QUEUES as usize];
            let count = |family: u32| properties[family as usize].queue_count.min(QUEUES);
            let queues: Vec<_> = families
                .iter()
                .map(|family| {
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(*family)
                        .queue_priorities(&priorities[..count(*family) as usize])
                })
                .collect();
            let (info, options) = (&abilities.info, &abilities.options);
            let core = vk::PhysicalDeviceFeatures::default()
                .shader_int64(true)
                .shader_int16(true)
                .shader_float64(info.float64)
                .shader_storage_image_read_without_format(true)
                .shader_storage_image_write_without_format(true)
                .draw_indirect_first_instance(info.indirect_draws)
                .multi_draw_indirect(abilities.draws_at_once > 1)
                .full_draw_index_uint32(abilities.full_indices);
            let mut v11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
                .shader_int8(true)
                .shader_float16(info.float16)
                .storage_buffer8_bit_access(true)
                .buffer_device_address(true)
                .timeline_semaphore(true)
                .runtime_descriptor_array(true)
                .shader_sampled_image_array_non_uniform_indexing(true)
                .shader_storage_image_array_non_uniform_indexing(true)
                .descriptor_binding_partially_bound(true)
                .descriptor_binding_update_unused_while_pending(abilities.updates_unused)
                .descriptor_binding_sampled_image_update_after_bind(true)
                .descriptor_binding_storage_image_update_after_bind(true)
                .shader_subgroup_extended_types(true)
                .shader_buffer_int64_atomics(info.atomic64)
                .shader_shared_int64_atomics(info.atomic64)
                .vulkan_memory_model(!abilities.target.tiles.is_empty())
                .vulkan_memory_model_device_scope(!abilities.target.tiles.is_empty());
            let mut later = Later::default();
            later.synchronization = later.synchronization.synchronization2(true);
            later.rendering = later.rendering.dynamic_rendering(true);
            later.subgroups = later.subgroups.subgroup_size_control(true).compute_full_subgroups(true);
            later.dot_products = later.dot_products.shader_integer_dot_product(true);
            later.demotion = later.demotion.shader_demote_to_helper_invocation(true);
            later.maintenance = later.maintenance.maintenance4(true);
            let mut atomics = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default()
                .shader_buffer_float32_atomic_add(abilities.float_atomics[0])
                .shader_shared_float32_atomics(abilities.float_atomics[1])
                .shader_shared_float32_atomic_add(abilities.float_atomics[1]);
            let mut matrix = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let mut reconvergence =
                vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default().shader_maximal_reconvergence(true);
            let mut fma = ShaderFMAFeatures::default();
            [fma.float16, fma.float32, fma.float64] = options.fma.map(vk::Bool32::from);
            let mut extensions = abilities.extensions.clone();
            if abilities.target.tiles.is_empty() {
                extensions.remove(Abilities::MATRIX);
            }
            if !options.maximal_reconvergence {
                extensions.remove(Abilities::RECONVERGENCE);
            }
            let names: Vec<_> = extensions.iter().map(|name| name.as_ptr()).collect();
            let mut create = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&names)
                .enabled_features(&core)
                .push_next(&mut v11)
                .push_next(&mut v12)
                .push_next(&mut later.synchronization)
                .push_next(&mut later.rendering)
                .push_next(&mut later.subgroups)
                .push_next(&mut later.demotion);
            if options.dot_products {
                create = create.push_next(&mut later.dot_products);
            }
            if abilities.has_maintenance {
                create = create.push_next(&mut later.maintenance);
            }
            if extensions.contains(Abilities::FLOAT_ATOMICS) {
                create = create.push_next(&mut atomics);
            }
            if extensions.contains(Abilities::MATRIX) {
                create = create.push_next(&mut matrix);
            }
            if extensions.contains(Abilities::RECONVERGENCE) {
                create = create.push_next(&mut reconvergence);
            }
            if extensions.contains(Abilities::FMA) {
                create = create.push_next(&mut fma);
            }
            let mut device = functions.create_device(physical, &create, None).map_err(Self::error)?;
            if !abilities.is_1_3 {
                device = Self::with_extensions(functions, &device);
            }
            let families = families.iter().map(|family| Family {
                index: *family,
                queues: (0..count(*family))
                    .map(|i| Arc::new(Mutex::new(device.get_device_queue(*family, i))))
                    .collect(),
                next: AtomicUsize::new(0),
                copies_texels: properties[*family as usize].min_image_transfer_granularity == TEXEL,
            });
            let families: Vec<_> = families.collect();
            // From here on dropping the context cleans up.
            let mut context = Self {
                physical,
                layout: vk::PipelineLayout::null(),
                set: vk::DescriptorSet::null(),
                pool: vk::DescriptorPool::null(),
                set_layout: vk::DescriptorSetLayout::null(),
                allocator: Mutex::new(None),
                memory_block: memory_block.clamp(4 << 20, 256 << 20).next_multiple_of(4 << 20),
                slots: Mutex::new(abilities.descriptors.map(Slots::new)),
                images: RwLock::default(),
                kinds,
                sharing: families.iter().map(|f| f.index).collect(),
                families,
                device,
                abilities,
                instance,
            };
            context.fill()?;
            Ok(Arc::new(context))
        }
    }

    /// The functions of a device of Vulkan 1.2, with those that only extensions
    /// have under the names that 1.3 gave them.
    ///
    /// # Safety
    ///
    /// The device has the extensions.
    unsafe fn with_extensions(functions: &ash::Instance, device: &ash::Device) -> ash::Device {
        let find = |name: &CStr| {
            let renamed = Later::FUNCTIONS.iter().find(|(new, _)| *new == name);
            let name = renamed.map_or(name, |(_, old)| *old);
            // SAFETY: the device is valid.
            let function = unsafe { functions.get_device_proc_addr(device.handle(), name.as_ptr()) };
            function.map_or(std::ptr::null(), |function| function as *const c_void)
        };
        // SAFETY: these are functions of the device.
        unsafe { ash::Device::load_with(find, device.handle()) }
    }

    fn binding_flags(&self) -> [vk::DescriptorBindingFlags; 3] {
        let mut flags = vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
        if self.abilities.updates_unused {
            flags |= vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
        }
        [flags; 3]
    }

    /// As many descriptors as one set can have on this device, up to `counts`.
    fn supported_descriptors(&self, types: [(u32, vk::DescriptorType); 3], mut counts: [u32; 3]) -> [u32; 3] {
        let flags = self.binding_flags();
        loop {
            let bindings = Self::bindings(types, counts);
            let mut flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let info = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .bindings(&bindings)
                .push_next(&mut flags);
            let mut support = vk::DescriptorSetLayoutSupport::default();
            // SAFETY: the structures live until after the call.
            unsafe { self.device.get_descriptor_set_layout_support(&info, &mut support) };
            if support.supported == vk::TRUE || counts.iter().all(|count| *count <= 1) {
                return counts;
            }
            counts = counts.map(|count| (count / 2).max(1));
        }
    }

    fn bindings(
        types: [(u32, vk::DescriptorType); 3],
        counts: [u32; 3],
    ) -> [vk::DescriptorSetLayoutBinding<'static>; 3] {
        std::array::from_fn(|i| {
            let (binding, ty) = types[i];
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(ty)
                .descriptor_count(counts[i])
                .stage_flags(Self::STAGES)
        })
    }

    /// Makes what every program and texture uses.
    ///
    /// # Safety
    ///
    /// To be called once, by `new`.
    unsafe fn fill(&mut self) -> Result<()> {
        let types = [
            (SPIRVWriter::TEXTURES, vk::DescriptorType::SAMPLED_IMAGE),
            (SPIRVWriter::SAMPLERS, vk::DescriptorType::SAMPLER),
            (SPIRVWriter::STORAGE, vk::DescriptorType::STORAGE_IMAGE),
        ];
        let counts = self.supported_descriptors(types, self.abilities.descriptors);
        self.slots = Mutex::new(counts.map(Slots::new));
        let bindings = Self::bindings(types, counts);
        let flags = self.binding_flags();
        let device = &self.device;
        let sizes: Vec<_> = types
            .iter()
            .zip(counts)
            .map(|((_, ty), count)| vk::DescriptorPoolSize { ty: *ty, descriptor_count: count })
            .collect();
        // SAFETY: the pointers in the structures live until after each call.
        unsafe {
            let mut flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let info = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .bindings(&bindings)
                .push_next(&mut flags);
            self.set_layout = device.create_descriptor_set_layout(&info, None).map_err(Self::error)?;
            let info = vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                .max_sets(1)
                .pool_sizes(&sizes);
            self.pool = device.create_descriptor_pool(&info, None).map_err(Self::error)?;
            let layouts = [self.set_layout];
            let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&layouts);
            let sets = device.allocate_descriptor_sets(&info).map_err(Self::error)?;
            self.set = sets.first().copied().ok_or_else(|| Self::failed("no descriptor set"))?;
            let range = vk::PushConstantRange {
                stage_flags: Self::STAGES,
                offset: 0,
                size: self.abilities.options.push_constants,
            };
            let ranges = [range];
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges);
            self.layout = device.create_pipeline_layout(&info, None).map_err(Self::error)?;
        }
        let first = Self::FIRST_BLOCK.min(self.memory_block);
        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: self.instance.instance.clone(),
            device: self.device.clone(),
            physical_device: self.physical,
            debug_settings: Default::default(),
            buffer_device_address: true,
            // Each block is twice as large as the one before. Memory of the
            // host is used for less, so its blocks stay smaller.
            allocation_sizes: gpu_allocator::AllocationSizes::new(first, first)
                .with_max_device_memblock_size(self.memory_block)
                .with_max_host_memblock_size((self.memory_block / 4).next_multiple_of(4 << 20)),
        });
        self.allocator = Mutex::new(Some(allocator.map_err(|e| Self::failed(e.to_string()))?));
        Ok(())
    }

    /// A queue for work of a kind, and the number of its family.
    pub fn queue(&self, kind: QueueKind) -> (Arc<Mutex<vk::Queue>>, u32) {
        let kind = match kind {
            QueueKind::General => 0,
            QueueKind::Compute => 1,
            QueueKind::Copy => 2,
        };
        let family = &self.families[self.kinds[kind]];
        let next = family.next.fetch_add(1, Ordering::Relaxed);
        (family.queues[next % family.queues.len()].clone(), family.index)
    }

    /// Whether work of the general kind is all that queues of a family do.
    pub fn is_general(&self, family: u32) -> bool {
        self.families[self.kinds[0]].index == family
    }

    /// Whether queues of a family run kernels.
    pub fn computes(&self, family: u32) -> bool {
        self.is_general(family) || self.families[self.kinds[1]].index == family
    }

    /// Whether queues of a family copy any part of a texture.
    pub fn copies_texels(&self, family: u32) -> bool {
        self.families.iter().any(|f| f.index == family && f.copies_texels)
    }

    /// Every queue, so that nothing is submitted while they are held.
    #[cfg(feature = "surface")]
    fn all_queues(&self) -> Vec<std::sync::MutexGuard<'_, vk::Queue>> {
        self.families.iter().flat_map(|f| &f.queues).map(|queue| Lock::get(queue)).collect()
    }

    /// Waits for everything the device does.
    #[cfg(feature = "surface")]
    pub fn wait_idle(&self) {
        let queues = self.all_queues();
        // SAFETY: no other thread uses a queue now. If the device is lost
        // there is nothing to wait for.
        let _ = unsafe { self.device.device_wait_idle() };
        drop(queues);
    }

    pub fn allocate(
        &self,
        requirements: vk::MemoryRequirements,
        location: gpu_allocator::MemoryLocation,
        resident: Resident,
    ) -> Result<gpu_allocator::vulkan::Allocation> {
        use gpu_allocator::vulkan::AllocationScheme as Scheme;
        let own = match resident {
            Resident::Buffer(buffer) => Scheme::DedicatedBuffer(buffer),
            Resident::Image(image) => Scheme::DedicatedImage(image),
        };
        let mut allocator = Lock::get(&self.allocator);
        let allocator = allocator.as_mut().ok_or_else(|| Self::failed("the device is closed"))?;
        let mut allocate = |allocation_scheme| {
            allocator.allocate(&gpu_allocator::vulkan::AllocationCreateDesc {
                name: "mibri",
                requirements,
                location,
                linear: matches!(resident, Resident::Buffer(_)),
                allocation_scheme,
            })
        };
        // In a block, something large would leave most of the rest to nobody.
        let result = if requirements.size > self.memory_block / 2 {
            allocate(own)
        } else {
            match allocate(Scheme::GpuAllocatorManaged) {
                // There may be room for this, but not for a whole new block.
                Err(gpu_allocator::AllocationError::OutOfMemory) => allocate(own),
                result => result,
            }
        };
        result.map_err(|error| match error {
            // (With 32 bits the addresses of the host can run out first.)
            gpu_allocator::AllocationError::OutOfMemory | gpu_allocator::AllocationError::FailedToMap(_) => {
                Error::OutOfMemory { bytes: requirements.size }
            }
            other => Self::failed(other.to_string()),
        })
    }

    /// The device's own memory. Without the driver's word on what is left, all
    /// is that this program does not hold.
    pub fn memory(&self) -> MemoryStatus {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default();
        if self.abilities.extensions.contains(Abilities::BUDGET) {
            properties = properties.push_next(&mut budget);
        }
        // SAFETY: the structures live until after the call, and the device
        // knows both.
        unsafe { self.instance.instance.get_physical_device_memory_properties2(self.physical, &mut properties) };
        let heaps = properties.memory_properties;
        let own = |i: &usize| heaps.memory_heaps[*i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let own: Vec<usize> = (0..heaps.memory_heap_count as usize).filter(own).collect();
        let total = own.iter().map(|i| heaps.memory_heaps[*i].size).sum();
        let available = if self.abilities.extensions.contains(Abilities::BUDGET) {
            // (Some drivers allow more than they have.)
            let budget_of = |i: &usize| budget.heap_budget[*i].min(heaps.memory_heaps[*i].size);
            own.iter().map(|i| budget_of(i).saturating_sub(budget.heap_usage[*i])).sum()
        } else {
            // (With the blocks of the host's memory, which are few and not told
            // apart.)
            let held = Lock::get(&self.allocator).as_ref().map_or(0, Allocator::capacity);
            total - held.min(total)
        };
        MemoryStatus { total, available }
    }

    pub fn free(&self, allocation: gpu_allocator::vulkan::Allocation) {
        if let Some(allocator) = Lock::get(&self.allocator).as_mut() {
            // It can only fail for memory of another allocator.
            let _ = allocator.free(allocation);
        }
    }

    /// Puts an image into the descriptor set and gives its number there.
    pub fn bind_image(&self, binding: u32, view: vk::ImageView, layout: vk::ImageLayout) -> Result<u32> {
        let ty = if binding == SPIRVWriter::STORAGE {
            vk::DescriptorType::STORAGE_IMAGE
        } else {
            vk::DescriptorType::SAMPLED_IMAGE
        };
        let info = vk::DescriptorImageInfo::default().image_view(view).image_layout(layout);
        self.bind(binding, ty, info)
    }

    pub fn bind_sampler(&self, sampler: vk::Sampler) -> Result<u32> {
        let info = vk::DescriptorImageInfo::default().sampler(sampler);
        self.bind(SPIRVWriter::SAMPLERS, vk::DescriptorType::SAMPLER, info)
    }

    fn bind(&self, binding: u32, ty: vk::DescriptorType, info: vk::DescriptorImageInfo) -> Result<u32> {
        let mut slots = Lock::get(&self.slots);
        let full = || Self::failed("more textures or samplers than the device has descriptors for");
        let slot = slots[binding as usize].take().ok_or_else(full)?;
        let infos = [info];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(binding)
            .dst_array_element(slot)
            .descriptor_type(ty)
            .image_info(&infos);
        // SAFETY: the bindings may be updated while the set is in use, and no
        // work uses this descriptor.
        unsafe { self.device.update_descriptor_sets(&[write], &[]) };
        Ok(slot)
    }

    pub fn unbind(&self, binding: u32, slot: u32) {
        Lock::get(&self.slots)[binding as usize].give(slot);
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: everything made with the device keeps the context, so
        // nothing else is left. Null handles are ignored.
        unsafe {
            let _ = self.device.device_wait_idle();
            drop(Lock::get(&self.allocator).take());
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_pool(self.pool, None);
            self.device.destroy_descriptor_set_layout(self.set_layout, None);
            self.device.destroy_device(None);
        }
    }
}
