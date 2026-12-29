//! The limits of a device, as Vulkan describes them.

use super::extensions::Extensions;
use ash::vk;

/// Lanes of a subgroup.
pub(super) struct SubgroupSize {
    pub(super) lanes: u32,
    /// Whether kernels have to ask for this size.
    pub(super) is_asked_for: bool,
}

/// Limits and other numbers of a device.
#[derive(Default)]
pub(super) struct Properties {
    pub(super) core: vk::PhysicalDeviceProperties,
    v11: vk::PhysicalDeviceVulkan11Properties<'static>,
    pub(super) v12: vk::PhysicalDeviceVulkan12Properties<'static>,
    pub(super) subgroup_sizes: vk::PhysicalDeviceSubgroupSizeControlProperties<'static>,
    maintenance: vk::PhysicalDeviceMaintenance4Properties<'static>,
    pub(super) import: vk::PhysicalDeviceExternalMemoryHostPropertiesEXT<'static>,
}

impl Properties {
    /// Those of a device whose properties of Vulkan 1.0 are `core`.
    pub(super) fn of(
        functions: &ash::Instance,
        device: vk::PhysicalDevice,
        core: vk::PhysicalDeviceProperties,
        extensions: &Extensions,
    ) -> Self {
        let mut found = Self { core, ..Self::default() };
        let mut properties = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut found.v11)
            .push_next(&mut found.v12)
            .push_next(&mut found.subgroup_sizes)
            .push_next(&mut found.maintenance);
        if extensions.has(Extensions::IMPORT) {
            properties = properties.push_next(&mut found.import);
        }
        // SAFETY: the device is one of the instance, and each structure in the chain is known to
        // devices of the version or extension asked for.
        unsafe { functions.get_physical_device_properties2(device, &mut properties) };
        found
    }

    /// Whether subgroups can do what every kernel may ask for.
    pub(super) fn is_enough(&self) -> bool {
        let operations = vk::SubgroupFeatureFlags::BASIC
            | vk::SubgroupFeatureFlags::VOTE
            | vk::SubgroupFeatureFlags::ARITHMETIC
            | vk::SubgroupFeatureFlags::SHUFFLE;
        self.v11.subgroup_supported_operations.contains(operations)
            && self.v11.subgroup_supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
    }

    /// The size of subgroups that kernels are recorded for. `None` if nobody can know it.
    pub(super) fn subgroup_size(&self) -> Option<SubgroupSize> {
        let (least, most) = (self.subgroup_sizes.min_subgroup_size, self.subgroup_sizes.max_subgroup_size);
        // (With one size there is nothing to choose, and to ask for it would only limit how
        // many subgroups a workgroup has.)
        if least == most {
            return Some(SubgroupSize { lanes: self.v11.subgroup_size, is_asked_for: false });
        }
        // Wide subgroups leave few registers to each lane on Intel's GPUs.
        const INTEL: u32 = 0x8086;
        let wish = if self.core.vendor_id == INTEL { 16 } else { 32 };
        let is_free = self.subgroup_sizes.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
        is_free.then(|| SubgroupSize { lanes: wish.clamp(least, most), is_asked_for: true })
    }

    /// Bytes of the largest buffer.
    pub(super) fn max_allocation(&self, has_maintenance: bool) -> u64 {
        let most = self.v11.max_memory_allocation_size;
        if has_maintenance { self.maintenance.max_buffer_size.min(most) } else { most }
    }

    /// How many textures, samplers and storage textures can exist at a time.
    pub(super) fn descriptors(&self) -> [u32; 3] {
        let v12 = &self.v12;
        let share = v12.max_per_stage_update_after_bind_resources;
        let textures = v12
            .max_per_stage_descriptor_update_after_bind_sampled_images
            .min(v12.max_descriptor_set_update_after_bind_sampled_images)
            .min(share / 2);
        let samplers = v12
            .max_per_stage_descriptor_update_after_bind_samplers
            .min(v12.max_descriptor_set_update_after_bind_samplers)
            .min(self.core.limits.max_sampler_allocation_count);
        let storage = v12
            .max_per_stage_descriptor_update_after_bind_storage_images
            .min(v12.max_descriptor_set_update_after_bind_storage_images)
            .min(share / 4);
        [textures.min(1 << 16), samplers.min(1 << 10), storage.min(1 << 14)]
    }
}
