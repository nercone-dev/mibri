//! Structures of Vulkan that are newer than `ash`.

use ash::vk;
use std::ffi::c_void;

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
