//! The features of devices, as Vulkan describes them.
//!
//! [`Features::of`] asks for those that a device has, and [`Features::is_enough`] says whether Mibri can use it at all.
//! [`Features::used`] are those to be turned on, and [`Features::open`] opens the device with them.

use super::extensions::Extensions;
use super::structures::{ShaderFMAFeatures, UnifiedLayoutsFeatures};
use super::{Abilities, Context};
use crate::error::Result;
use ash::vk;
use std::ffi::{CStr, c_void};

/// Features of a device: those that it has, or those that Mibri turns on.
#[derive(Default)]
pub(super) struct Features {
    pub(super) core: vk::PhysicalDeviceFeatures,
    v11: vk::PhysicalDeviceVulkan11Features<'static>,
    pub(super) v12: vk::PhysicalDeviceVulkan12Features<'static>,
    pub(super) promoted: Promoted,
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
    pub(super) fn of(functions: &ash::Instance, device: vk::PhysicalDevice, extensions: &Extensions) -> Self {
        let mut found = Self::default();
        // (Drivers leave structures alone that they do not know: false.)
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut found.v11)
            .push_next(&mut found.v12)
            .push_next(&mut found.promoted.synchronization)
            .push_next(&mut found.promoted.rendering)
            .push_next(&mut found.promoted.subgroups)
            .push_next(&mut found.promoted.dot_products)
            .push_next(&mut found.promoted.demotion)
            .push_next(&mut found.promoted.maintenance);
        if extensions.has(Extensions::FLOAT_ATOMICS) {
            features = features.push_next(&mut found.atomics);
        }
        if extensions.has(Extensions::MATRIX) {
            features = features.push_next(&mut found.matrix);
        }
        if extensions.has(Extensions::RECONVERGENCE) {
            features = features.push_next(&mut found.reconvergence);
        }
        if extensions.has(Extensions::FMA) {
            features = features.push_next(&mut found.fma);
        }
        if extensions.has(Extensions::LAYOUTS) {
            features = features.push_next(&mut found.unified);
        }
        #[cfg(feature = "surface")]
        if extensions.has(Extensions::PRESENT_FENCES) {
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
        self.promoted.synchronization.p_next = std::ptr::null_mut();
        self.promoted.rendering.p_next = std::ptr::null_mut();
        self.promoted.subgroups.p_next = std::ptr::null_mut();
        self.promoted.dot_products.p_next = std::ptr::null_mut();
        self.promoted.demotion.p_next = std::ptr::null_mut();
        self.promoted.maintenance.p_next = std::ptr::null_mut();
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

    /// Whether a feature is there, as a condition.
    pub(super) fn has(feature: vk::Bool32) -> bool {
        feature == vk::TRUE
    }

    /// Whether the size of buffers has a limit of its own.
    pub(super) fn has_maintenance(&self) -> bool {
        Self::has(self.promoted.maintenance.maintenance4)
    }

    /// Those that Mibri uses on a device with these abilities.
    pub(super) fn used(abilities: &Abilities) -> Self {
        let info = &abilities.info;
        let has_tiles = !abilities.target.tiles.is_empty();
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
            .vulkan_memory_model(has_tiles)
            .vulkan_memory_model_device_scope(has_tiles);
        let promoted = &mut features.promoted;
        promoted.synchronization = promoted.synchronization.synchronization2(true);
        promoted.rendering = promoted.rendering.dynamic_rendering(true);
        promoted.subgroups = promoted.subgroups.subgroup_size_control(true).compute_full_subgroups(true);
        promoted.dot_products = promoted.dot_products.shader_integer_dot_product(true);
        promoted.demotion = promoted.demotion.shader_demote_to_helper_invocation(true);
        promoted.maintenance = promoted.maintenance.maintenance4(true);
        features.atomics = features
            .atomics
            .shader_buffer_float32_atomic_add(abilities.float_atomics.buffers)
            .shader_shared_float32_atomics(abilities.float_atomics.shared)
            .shader_shared_float32_atomic_add(abilities.float_atomics.shared);
        features.matrix = features.matrix.cooperative_matrix(true);
        features.reconvergence = features.reconvergence.shader_maximal_reconvergence(true);
        [features.fma.float16, features.fma.float32, features.fma.float64] =
            abilities.options.fma.map(vk::Bool32::from);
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
        !needed.contains(&vk::FALSE) && self.promoted.is_enough()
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
        let extensions = &abilities.extensions;
        let names = extensions.names();
        let mut create = vk::DeviceCreateInfo::default()
            .queue_create_infos(queues)
            .enabled_extension_names(&names)
            .enabled_features(&self.core)
            .push_next(&mut self.v11)
            .push_next(&mut self.v12)
            .push_next(&mut self.promoted.synchronization)
            .push_next(&mut self.promoted.rendering)
            .push_next(&mut self.promoted.subgroups)
            .push_next(&mut self.promoted.demotion);
        if abilities.options.dot_products {
            create = create.push_next(&mut self.promoted.dot_products);
        }
        if abilities.has_maintenance {
            create = create.push_next(&mut self.promoted.maintenance);
        }
        if extensions.has(Extensions::FLOAT_ATOMICS) {
            create = create.push_next(&mut self.atomics);
        }
        if extensions.has(Extensions::MATRIX) {
            create = create.push_next(&mut self.matrix);
        }
        if extensions.has(Extensions::RECONVERGENCE) {
            create = create.push_next(&mut self.reconvergence);
        }
        if extensions.has(Extensions::FMA) {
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
        Ok(if abilities.is_1_3 { device } else { unsafe { Promoted::functions(functions, &device) } })
    }
}

/// The features that Vulkan 1.3 took over from extensions, each in a structure of its
/// own: that way they can be asked for in both versions.
#[derive(Default)]
pub(super) struct Promoted {
    synchronization: vk::PhysicalDeviceSynchronization2Features<'static>,
    rendering: vk::PhysicalDeviceDynamicRenderingFeatures<'static>,
    subgroups: vk::PhysicalDeviceSubgroupSizeControlFeatures<'static>,
    pub(super) dot_products: vk::PhysicalDeviceShaderIntegerDotProductFeatures<'static>,
    demotion: vk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures<'static>,
    maintenance: vk::PhysicalDeviceMaintenance4Features<'static>,
}

impl Promoted {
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
            let renamed = Self::FUNCTIONS.iter().find(|(new, _)| *new == name);
            let name = renamed.map_or(name, |(_, old)| *old);
            // SAFETY: the device is valid.
            let function = unsafe { functions.get_device_proc_addr(device.handle(), name.as_ptr()) };
            function.map_or(std::ptr::null(), |function| function as *const c_void)
        };
        // SAFETY: these are functions of the device.
        unsafe { ash::Device::load_with(find, device.handle()) }
    }
}
