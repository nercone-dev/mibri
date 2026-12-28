//! The features of devices, as Vulkan describes them.

use super::{Abilities, Context};
use crate::error::Result;
use ash::vk;
use std::collections::HashSet;
use std::ffi::{CStr, c_void};

/// The structure of `VK_KHR_shader_fma`, which is newer than `ash`.
#[repr(C)]
pub(super) struct ShaderFMAFeatures {
    ty: vk::StructureType,
    next: *mut c_void,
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
    next: *mut c_void,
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

/// The features that Vulkan 1.3 made of extensions, each in a structure of its
/// own: that way they can be asked for in both versions.
#[derive(Default)]
pub(super) struct Later {
    synchronization: vk::PhysicalDeviceSynchronization2Features<'static>,
    rendering: vk::PhysicalDeviceDynamicRenderingFeatures<'static>,
    subgroups: vk::PhysicalDeviceSubgroupSizeControlFeatures<'static>,
    pub(super) dot_products: vk::PhysicalDeviceShaderIntegerDotProductFeatures<'static>,
    demotion: vk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures<'static>,
    pub(super) maintenance: vk::PhysicalDeviceMaintenance4Features<'static>,
}

impl Later {
    pub(super) const EXTENSIONS: [&'static CStr; 6] = [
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

    /// The functions of a device of Vulkan 1.2, with those that only extensions
    /// have under the names that 1.3 gave them.
    ///
    /// # Safety
    ///
    /// The device has the extensions.
    unsafe fn functions(functions: &ash::Instance, device: &ash::Device) -> ash::Device {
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
}

/// Features of a device: those that it has, or those that Mibri turns on.
#[derive(Default)]
pub(super) struct Features {
    pub(super) core: vk::PhysicalDeviceFeatures,
    v11: vk::PhysicalDeviceVulkan11Features<'static>,
    pub(super) v12: vk::PhysicalDeviceVulkan12Features<'static>,
    pub(super) later: Later,
    pub(super) atomics: vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT<'static>,
    pub(super) matrix: vk::PhysicalDeviceCooperativeMatrixFeaturesKHR<'static>,
    pub(super) reconvergence: vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR<'static>,
    pub(super) fma: ShaderFMAFeatures,
    pub(super) unified: UnifiedLayoutsFeatures,
    #[cfg(feature = "surface")]
    pub(super) fences: vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT<'static>,
}

impl Features {
    /// Those that a device has.
    pub(super) fn of(
        functions: &ash::Instance,
        device: vk::PhysicalDevice,
        extensions: &HashSet<&'static CStr>,
    ) -> Self {
        let mut found = Self::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut found.v11).push_next(&mut found.v12);
        // (Drivers leave structures alone that they do not know: false.)
        features = features
            .push_next(&mut found.later.synchronization)
            .push_next(&mut found.later.rendering)
            .push_next(&mut found.later.subgroups)
            .push_next(&mut found.later.dot_products)
            .push_next(&mut found.later.demotion)
            .push_next(&mut found.later.maintenance);
        if extensions.contains(Abilities::FLOAT_ATOMICS) {
            features = features.push_next(&mut found.atomics);
        }
        if extensions.contains(Abilities::MATRIX) {
            features = features.push_next(&mut found.matrix);
        }
        if extensions.contains(Abilities::RECONVERGENCE) {
            features = features.push_next(&mut found.reconvergence);
        }
        if extensions.contains(Abilities::FMA) {
            features = features.push_next(&mut found.fma);
        }
        if extensions.contains(Abilities::LAYOUTS) {
            features = features.push_next(&mut found.unified);
        }
        #[cfg(feature = "surface")]
        if extensions.contains(Abilities::PRESENT_FENCES) {
            features = features.push_next(&mut found.fences);
        }
        // SAFETY: the device is one of the instance, and each structure in the chain is known to
        // devices of the version or extension asked for.
        unsafe { functions.get_physical_device_features2(device, &mut features) };
        found.core = features.features;
        found.unchained()
    }

    /// Without the pointers from one structure to the next, which lead nowhere once this moves.
    fn unchained(mut self) -> Self {
        self.v11.p_next = std::ptr::null_mut();
        self.v12.p_next = std::ptr::null_mut();
        self.later.synchronization.p_next = std::ptr::null_mut();
        self.later.rendering.p_next = std::ptr::null_mut();
        self.later.subgroups.p_next = std::ptr::null_mut();
        self.later.dot_products.p_next = std::ptr::null_mut();
        self.later.demotion.p_next = std::ptr::null_mut();
        self.later.maintenance.p_next = std::ptr::null_mut();
        self.atomics.p_next = std::ptr::null_mut();
        self.matrix.p_next = std::ptr::null_mut();
        self.reconvergence.p_next = std::ptr::null_mut();
        self.fma.next = std::ptr::null_mut();
        self.unified.next = std::ptr::null_mut();
        #[cfg(feature = "surface")]
        {
            self.fences.p_next = std::ptr::null_mut();
        }
        self
    }

    /// Those that Mibri uses on a device with these abilities.
    pub(super) fn used(abilities: &Abilities) -> Self {
        let (info, options) = (&abilities.info, &abilities.options);
        let mut features = Self::default();
        features.core = features
            .core
            .shader_int64(true)
            .shader_int16(true)
            .shader_float64(info.float64)
            .shader_storage_image_read_without_format(true)
            .shader_storage_image_write_without_format(true)
            .shader_sampled_image_array_dynamic_indexing(true)
            .shader_storage_image_array_dynamic_indexing(true)
            .draw_indirect_first_instance(info.indirect_draws)
            .multi_draw_indirect(abilities.draws_at_once > 1)
            .full_draw_index_uint32(abilities.full_indices);
        features.v11 = features.v11.storage_buffer16_bit_access(true);
        features.v12 = features
            .v12
            .shader_int8(true)
            .shader_float16(info.float16)
            .storage_buffer8_bit_access(true)
            .buffer_device_address(true)
            .timeline_semaphore(true)
            .runtime_descriptor_array(true)
            .shader_sampled_image_array_non_uniform_indexing(true)
            .shader_storage_image_array_non_uniform_indexing(true)
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_update_unused_while_pending(true)
            .descriptor_binding_sampled_image_update_after_bind(true)
            .descriptor_binding_storage_image_update_after_bind(true)
            .shader_subgroup_extended_types(true)
            .shader_buffer_int64_atomics(info.atomic64)
            .shader_shared_int64_atomics(info.atomic64)
            .vulkan_memory_model(!abilities.target.tiles.is_empty())
            .vulkan_memory_model_device_scope(!abilities.target.tiles.is_empty());
        let later = &mut features.later;
        later.synchronization = later.synchronization.synchronization2(true);
        later.rendering = later.rendering.dynamic_rendering(true);
        later.subgroups = later.subgroups.subgroup_size_control(true).compute_full_subgroups(true);
        later.dot_products = later.dot_products.shader_integer_dot_product(true);
        later.demotion = later.demotion.shader_demote_to_helper_invocation(true);
        later.maintenance = later.maintenance.maintenance4(true);
        features.atomics = features
            .atomics
            .shader_buffer_float32_atomic_add(abilities.float_atomics[0])
            .shader_shared_float32_atomics(abilities.float_atomics[1])
            .shader_shared_float32_atomic_add(abilities.float_atomics[1]);
        features.matrix = features.matrix.cooperative_matrix(true);
        features.reconvergence = features.reconvergence.shader_maximal_reconvergence(true);
        [features.fma.float16, features.fma.float32, features.fma.float64] = options.fma.map(vk::Bool32::from);
        features.unified.layouts = vk::TRUE;
        #[cfg(feature = "surface")]
        {
            features.fences = features.fences.swapchain_maintenance1(true);
        }
        features
    }

    /// Whether the device has what every kernel may use.
    pub(super) fn is_enough(&self) -> bool {
        let needed = [
            self.core.shader_int64,
            self.core.shader_int16,
            self.core.shader_storage_image_read_without_format,
            self.core.shader_storage_image_write_without_format,
            self.core.shader_sampled_image_array_dynamic_indexing,
            self.core.shader_storage_image_array_dynamic_indexing,
            self.v11.storage_buffer16_bit_access,
            self.v12.shader_int8,
            self.v12.storage_buffer8_bit_access,
            self.v12.buffer_device_address,
            self.v12.timeline_semaphore,
            self.v12.runtime_descriptor_array,
            self.v12.shader_sampled_image_array_non_uniform_indexing,
            self.v12.shader_storage_image_array_non_uniform_indexing,
            self.v12.descriptor_binding_partially_bound,
            self.v12.descriptor_binding_update_unused_while_pending,
            self.v12.descriptor_binding_sampled_image_update_after_bind,
            self.v12.descriptor_binding_storage_image_update_after_bind,
            self.v12.shader_subgroup_extended_types,
        ];
        !needed.contains(&vk::FALSE) && self.later.is_enough()
    }

    /// Opens a device with these features. They are used up, as they point to each other after this.
    ///
    /// # Safety
    ///
    /// The device has them, the extensions in `abilities`, and the queues.
    pub(super) unsafe fn open(
        mut self,
        functions: &ash::Instance,
        physical: vk::PhysicalDevice,
        abilities: &Abilities,
        queues: &[vk::DeviceQueueCreateInfo<'_>],
    ) -> Result<ash::Device> {
        let options = &abilities.options;
        let mut extensions = abilities.extensions.clone();
        if abilities.target.tiles.is_empty() {
            extensions.remove(Abilities::MATRIX);
        }
        if !options.maximal_reconvergence {
            extensions.remove(Abilities::RECONVERGENCE);
        }
        let names: Vec<_> = extensions.iter().map(|name| name.as_ptr()).collect();
        let mut create = vk::DeviceCreateInfo::default()
            .queue_create_infos(queues)
            .enabled_extension_names(&names)
            .enabled_features(&self.core)
            .push_next(&mut self.v11)
            .push_next(&mut self.v12)
            .push_next(&mut self.later.synchronization)
            .push_next(&mut self.later.rendering)
            .push_next(&mut self.later.subgroups)
            .push_next(&mut self.later.demotion);
        if options.dot_products {
            create = create.push_next(&mut self.later.dot_products);
        }
        if abilities.has_maintenance {
            create = create.push_next(&mut self.later.maintenance);
        }
        if extensions.contains(Abilities::FLOAT_ATOMICS) {
            create = create.push_next(&mut self.atomics);
        }
        if extensions.contains(Abilities::MATRIX) {
            create = create.push_next(&mut self.matrix);
        }
        if extensions.contains(Abilities::RECONVERGENCE) {
            create = create.push_next(&mut self.reconvergence);
        }
        if extensions.contains(Abilities::FMA) {
            create = create.push_next(&mut self.fma);
        }
        if abilities.unifies_layouts {
            create = create.push_next(&mut self.unified);
        }
        #[cfg(feature = "surface")]
        if abilities.tells_shown {
            create = create.push_next(&mut self.fences);
        }
        // SAFETY: the structures live until after the call, and the caller vouches for the rest.
        let device = unsafe { functions.create_device(physical, &create, None) }.map_err(Context::error)?;
        // SAFETY: a device without version 1.3 has the extensions.
        Ok(if abilities.is_1_3 { device } else { unsafe { Later::functions(functions, &device) } })
    }
}
