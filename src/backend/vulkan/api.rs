//! The parts of Vulkan that Mibri uses, as its header `vulkan_core.h` declares
//! them. Nothing here is linked: the functions come from the loader of the system
//! while the program runs.

use crate::error::{Error, Result};
use std::ffi::{CStr, c_char, c_ulong, c_void};
use std::ptr::null_mut;

pub type Bool32 = u32;
pub type DeviceSize = u64;
pub type Flags = u32;

/// Handles that the loader looks into are pointers.
pub type Instance = *mut c_void;
pub type PhysicalDevice = *mut c_void;
pub type Device = *mut c_void;
pub type Queue = *mut c_void;
pub type CommandBuffer = *mut c_void;

/// All other handles are passed as 64 bits on every system.
pub type DeviceMemory = u64;
pub type Buffer = u64;
pub type ShaderModule = u64;
pub type PipelineLayout = u64;
pub type Pipeline = u64;
pub type CommandPool = u64;
pub type Fence = u64;
pub type Semaphore = u64;
pub type Image = u64;
pub type Surface = u64;
pub type Swapchain = u64;
pub type DebugUtilsMessenger = u64;

/// A function whose type is not known yet: what the loader gives for a name.
pub type VoidFunction = unsafe extern "system" fn();

/// What the layers call with a message.
pub type MessengerCallback = unsafe extern "system" fn(
    severity: Flags,
    kinds: Flags,
    data: *const MessengerCallbackData,
    user: *mut c_void,
) -> Bool32;

/// `VkResult`: how a function ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(transparent)]
pub struct Code(pub i32);

impl Code {
    pub const SUCCESS: Self = Self(0);
    pub const NOT_READY: Self = Self(1);
    pub const TIMEOUT: Self = Self(2);
    pub const INCOMPLETE: Self = Self(5);
    pub const SUBOPTIMAL: Self = Self(1_000_001_003);
    pub const ERROR_OUT_OF_HOST_MEMORY: Self = Self(-1);
    pub const ERROR_OUT_OF_DEVICE_MEMORY: Self = Self(-2);
    pub const ERROR_DEVICE_LOST: Self = Self(-4);
    pub const ERROR_SURFACE_LOST: Self = Self(-1_000_000_000);
    pub const ERROR_OUT_OF_DATE: Self = Self(-1_000_001_004);

    /// The error that a code other than `SUCCESS` is, after a call of `function`.
    pub fn error(self, function: &str) -> Error {
        match self {
            Self::ERROR_OUT_OF_HOST_MEMORY => Error::OutOfMemory(format!("the host has no memory for {function}")),
            Self::ERROR_OUT_OF_DEVICE_MEMORY => Error::OutOfMemory(format!("the device has no memory for {function}")),
            Self::ERROR_DEVICE_LOST => Error::DeviceLost(format!("{function} says so")),
            Self::ERROR_SURFACE_LOST => Error::Unavailable(format!("the window is gone, says {function}")),
            Self(code) => Error::Unavailable(format!("{function} failed with the code {code}")),
        }
    }

    /// `Ok` for `SUCCESS` alone.
    pub fn check(self, function: &str) -> Result<()> {
        if self == Self::SUCCESS { Ok(()) } else { Err(self.error(function)) }
    }

    /// What `function` lists. `call` calls it with a place for the count, and with
    /// one for as many elements, or null to have them counted. The places start as
    /// `empty`.
    pub fn list<T: Clone>(function: &str, empty: T, call: impl Fn(*mut u32, *mut T) -> Self) -> Result<Vec<T>> {
        let mut count = 0;
        call(&mut count, null_mut()).check(function)?;
        let mut list = vec![empty; count as usize];
        // (The function says how many it wrote. If there are more by now, they are
        // left out.)
        match call(&mut count, list.as_mut_ptr()) {
            Self::SUCCESS | Self::INCOMPLETE => {}
            code => return Err(code.error(function)),
        }
        list.truncate(count as usize);
        Ok(list)
    }
}

/// `VkStructureType`: the first member of the structures that have one.
#[derive(Debug)]
pub struct StructureType;

impl StructureType {
    pub const APPLICATION_INFO: u32 = 0;
    pub const INSTANCE_CREATE_INFO: u32 = 1;
    pub const DEVICE_QUEUE_CREATE_INFO: u32 = 2;
    pub const DEVICE_CREATE_INFO: u32 = 3;
    pub const SUBMIT_INFO: u32 = 4;
    pub const MEMORY_ALLOCATE_INFO: u32 = 5;
    pub const FENCE_CREATE_INFO: u32 = 8;
    pub const SEMAPHORE_CREATE_INFO: u32 = 9;
    pub const BUFFER_CREATE_INFO: u32 = 12;
    pub const SHADER_MODULE_CREATE_INFO: u32 = 16;
    pub const PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
    pub const COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
    pub const PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
    pub const COMMAND_POOL_CREATE_INFO: u32 = 39;
    pub const COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
    pub const COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
    pub const IMAGE_MEMORY_BARRIER: u32 = 45;
    pub const MEMORY_BARRIER: u32 = 46;
    pub const SWAPCHAIN_CREATE_INFO: u32 = 1_000_001_000;
    pub const PRESENT_INFO: u32 = 1_000_001_001;
    pub const XLIB_SURFACE_CREATE_INFO: u32 = 1_000_004_000;
    pub const XCB_SURFACE_CREATE_INFO: u32 = 1_000_005_000;
    pub const WAYLAND_SURFACE_CREATE_INFO: u32 = 1_000_006_000;
    pub const ANDROID_SURFACE_CREATE_INFO: u32 = 1_000_008_000;
    pub const WIN32_SURFACE_CREATE_INFO: u32 = 1_000_009_000;
    pub const PHYSICAL_DEVICE_FEATURES_2: u32 = 1_000_059_000;
    pub const PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1_000_059_001;
    pub const MEMORY_ALLOCATE_FLAGS_INFO: u32 = 1_000_060_000;
    pub const PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: u32 = 1_000_082_000;
    pub const PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: u32 = 1_000_083_000;
    pub const DEBUG_UTILS_MESSENGER_CREATE_INFO: u32 = 1_000_128_004;
    pub const PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: u32 = 1_000_177_000;
    pub const PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES: u32 = 1_000_180_000;
    pub const PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES: u32 = 1_000_197_000;
    pub const BUFFER_DEVICE_ADDRESS_INFO: u32 = 1_000_244_001;
    pub const HEADLESS_SURFACE_CREATE_INFO: u32 = 1_000_256_000;
    pub const PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: u32 = 1_000_257_000;
}

/// Numbers and bits that members and parameters take.
#[derive(Debug)]
pub struct Constant;

impl Constant {
    pub const TRUE: Bool32 = 1;
    /// Version 1.2, as `VK_MAKE_API_VERSION` packs it.
    pub const API_VERSION_1_2: u32 = 1 << 22 | 2 << 12;

    pub const PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
    pub const PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
    pub const PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: u32 = 3;
    pub const PHYSICAL_DEVICE_TYPE_CPU: u32 = 4;

    pub const SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY: u32 = 0;
    pub const SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL: u32 = 1;

    pub const QUEUE_GRAPHICS: Flags = 0x1;
    pub const QUEUE_COMPUTE: Flags = 0x2;

    pub const MEMORY_HEAP_DEVICE_LOCAL: Flags = 0x1;
    pub const MEMORY_PROPERTY_DEVICE_LOCAL: Flags = 0x1;
    pub const MEMORY_PROPERTY_HOST_VISIBLE: Flags = 0x2;
    pub const MEMORY_PROPERTY_HOST_COHERENT: Flags = 0x4;
    pub const MEMORY_PROPERTY_HOST_CACHED: Flags = 0x8;
    pub const MEMORY_ALLOCATE_DEVICE_ADDRESS: Flags = 0x2;

    pub const BUFFER_USAGE_TRANSFER_SRC: Flags = 0x1;
    pub const BUFFER_USAGE_TRANSFER_DST: Flags = 0x2;
    pub const BUFFER_USAGE_STORAGE_BUFFER: Flags = 0x20;
    pub const BUFFER_USAGE_SHADER_DEVICE_ADDRESS: Flags = 0x2_0000;
    pub const SHARING_MODE_EXCLUSIVE: u32 = 0;

    pub const SHADER_STAGE_COMPUTE: Flags = 0x20;
    pub const PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
    pub const PIPELINE_STAGE_COMPUTE_SHADER: Flags = 0x800;
    pub const PIPELINE_STAGE_TRANSFER: Flags = 0x1000;
    pub const PIPELINE_STAGE_BOTTOM_OF_PIPE: Flags = 0x2000;
    pub const PIPELINE_STAGE_HOST: Flags = 0x4000;
    pub const ACCESS_SHADER_READ: Flags = 0x20;
    pub const ACCESS_SHADER_WRITE: Flags = 0x40;
    pub const ACCESS_TRANSFER_READ: Flags = 0x800;
    pub const ACCESS_TRANSFER_WRITE: Flags = 0x1000;
    pub const ACCESS_HOST_READ: Flags = 0x2000;

    pub const FORMAT_R8G8B8A8_UNORM: u32 = 37;
    pub const FORMAT_B8G8R8A8_UNORM: u32 = 44;
    pub const COLOR_SPACE_SRGB_NONLINEAR: u32 = 0;
    pub const IMAGE_USAGE_TRANSFER_SRC: Flags = 0x1;
    pub const IMAGE_USAGE_TRANSFER_DST: Flags = 0x2;
    pub const IMAGE_ASPECT_COLOR: Flags = 0x1;
    pub const IMAGE_LAYOUT_UNDEFINED: u32 = 0;
    /// (For tests, which look at what a window was given.)
    #[cfg(test)]
    pub const IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: u32 = 6;
    pub const IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: u32 = 7;
    pub const IMAGE_LAYOUT_PRESENT_SRC: u32 = 1_000_001_002;
    pub const QUEUE_FAMILY_IGNORED: u32 = u32::MAX;

    pub const PRESENT_MODE_IMMEDIATE: u32 = 0;
    pub const PRESENT_MODE_MAILBOX: u32 = 1;
    pub const PRESENT_MODE_FIFO: u32 = 2;
    pub const SURFACE_TRANSFORM_IDENTITY: Flags = 0x1;
    pub const COMPOSITE_ALPHA_OPAQUE: Flags = 0x1;
    pub const COMPOSITE_ALPHA_PRE_MULTIPLIED: Flags = 0x2;
    pub const COMPOSITE_ALPHA_POST_MULTIPLIED: Flags = 0x4;
    pub const COMPOSITE_ALPHA_INHERIT: Flags = 0x8;

    pub const COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
    pub const COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT: Flags = 0x1;

    pub const DEBUG_UTILS_MESSAGE_SEVERITY_WARNING: Flags = 0x100;
    pub const DEBUG_UTILS_MESSAGE_SEVERITY_ERROR: Flags = 0x1000;
    pub const DEBUG_UTILS_MESSAGE_TYPE_VALIDATION: Flags = 0x2;

    pub const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";
    pub const DEBUG_UTILS_EXTENSION: &CStr = c"VK_EXT_debug_utils";
    pub const SWAPCHAIN_EXTENSION: &CStr = c"VK_KHR_swapchain";
    /// The extensions of an instance that reach windows.
    pub const SURFACE_EXTENSIONS: [&CStr; 7] = [
        c"VK_KHR_surface",
        c"VK_KHR_wayland_surface",
        c"VK_KHR_xlib_surface",
        c"VK_KHR_xcb_surface",
        c"VK_KHR_win32_surface",
        c"VK_KHR_android_surface",
        c"VK_EXT_headless_surface",
    ];
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ApplicationInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub application_name: *const c_char,
    pub application_version: u32,
    pub engine_name: *const c_char,
    pub engine_version: u32,
    pub api_version: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct InstanceCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub application_info: *const ApplicationInfo,
    pub enabled_layer_count: u32,
    pub enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub enabled_extension_names: *const *const c_char,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct LayerProperties {
    pub layer_name: [c_char; 256],
    pub spec_version: u32,
    pub implementation_version: u32,
    pub description: [c_char; 256],
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ExtensionProperties {
    pub extension_name: [c_char; 256],
    pub spec_version: u32,
}

impl ExtensionProperties {
    /// What a list is filled with before the driver writes it.
    pub const EMPTY: Self = Self { extension_name: [0; 256], spec_version: 0 };

    /// Whether this is the extension of that name.
    pub fn is(&self, name: &CStr) -> bool {
        // SAFETY: the name is text in the array that ends with zero.
        unsafe { CStr::from_ptr(self.extension_name.as_ptr()) == name }
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct MessengerCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub message_severity: Flags,
    pub message_type: Flags,
    pub callback: MessengerCallback,
    pub user_data: *mut c_void,
}

/// `VkDebugUtilsMessengerCallbackDataEXT`, up to the message. Mibri only reads it
/// through a pointer, so what follows needs no declaration.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct MessengerCallbackData {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub message_id_name: *const c_char,
    pub message_id_number: i32,
    pub message: *const c_char,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PhysicalDeviceLimits {
    pub max_image_dimension_1d: u32,
    pub max_image_dimension_2d: u32,
    pub max_image_dimension_3d: u32,
    pub max_image_dimension_cube: u32,
    pub max_image_array_layers: u32,
    pub max_texel_buffer_elements: u32,
    pub max_uniform_buffer_range: u32,
    pub max_storage_buffer_range: u32,
    pub max_push_constants_size: u32,
    pub max_memory_allocation_count: u32,
    pub max_sampler_allocation_count: u32,
    pub buffer_image_granularity: DeviceSize,
    pub sparse_address_space_size: DeviceSize,
    pub max_bound_descriptor_sets: u32,
    pub max_per_stage_descriptor_samplers: u32,
    pub max_per_stage_descriptor_uniform_buffers: u32,
    pub max_per_stage_descriptor_storage_buffers: u32,
    pub max_per_stage_descriptor_sampled_images: u32,
    pub max_per_stage_descriptor_storage_images: u32,
    pub max_per_stage_descriptor_input_attachments: u32,
    pub max_per_stage_resources: u32,
    pub max_descriptor_set_samplers: u32,
    pub max_descriptor_set_uniform_buffers: u32,
    pub max_descriptor_set_uniform_buffers_dynamic: u32,
    pub max_descriptor_set_storage_buffers: u32,
    pub max_descriptor_set_storage_buffers_dynamic: u32,
    pub max_descriptor_set_sampled_images: u32,
    pub max_descriptor_set_storage_images: u32,
    pub max_descriptor_set_input_attachments: u32,
    pub max_vertex_input_attributes: u32,
    pub max_vertex_input_bindings: u32,
    pub max_vertex_input_attribute_offset: u32,
    pub max_vertex_input_binding_stride: u32,
    pub max_vertex_output_components: u32,
    pub max_tessellation_generation_level: u32,
    pub max_tessellation_patch_size: u32,
    pub max_tessellation_control_per_vertex_input_components: u32,
    pub max_tessellation_control_per_vertex_output_components: u32,
    pub max_tessellation_control_per_patch_output_components: u32,
    pub max_tessellation_control_total_output_components: u32,
    pub max_tessellation_evaluation_input_components: u32,
    pub max_tessellation_evaluation_output_components: u32,
    pub max_geometry_shader_invocations: u32,
    pub max_geometry_input_components: u32,
    pub max_geometry_output_components: u32,
    pub max_geometry_output_vertices: u32,
    pub max_geometry_total_output_components: u32,
    pub max_fragment_input_components: u32,
    pub max_fragment_output_attachments: u32,
    pub max_fragment_dual_src_attachments: u32,
    pub max_fragment_combined_output_resources: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_size: [u32; 3],
    pub sub_pixel_precision_bits: u32,
    pub sub_texel_precision_bits: u32,
    pub mipmap_precision_bits: u32,
    pub max_draw_indexed_index_value: u32,
    pub max_draw_indirect_count: u32,
    pub max_sampler_lod_bias: f32,
    pub max_sampler_anisotropy: f32,
    pub max_viewports: u32,
    pub max_viewport_dimensions: [u32; 2],
    pub viewport_bounds_range: [f32; 2],
    pub viewport_sub_pixel_bits: u32,
    pub min_memory_map_alignment: usize,
    pub min_texel_buffer_offset_alignment: DeviceSize,
    pub min_uniform_buffer_offset_alignment: DeviceSize,
    pub min_storage_buffer_offset_alignment: DeviceSize,
    pub min_texel_offset: i32,
    pub max_texel_offset: u32,
    pub min_texel_gather_offset: i32,
    pub max_texel_gather_offset: u32,
    pub min_interpolation_offset: f32,
    pub max_interpolation_offset: f32,
    pub sub_pixel_interpolation_offset_bits: u32,
    pub max_framebuffer_width: u32,
    pub max_framebuffer_height: u32,
    pub max_framebuffer_layers: u32,
    pub framebuffer_color_sample_counts: Flags,
    pub framebuffer_depth_sample_counts: Flags,
    pub framebuffer_stencil_sample_counts: Flags,
    pub framebuffer_no_attachments_sample_counts: Flags,
    pub max_color_attachments: u32,
    pub sampled_image_color_sample_counts: Flags,
    pub sampled_image_integer_sample_counts: Flags,
    pub sampled_image_depth_sample_counts: Flags,
    pub sampled_image_stencil_sample_counts: Flags,
    pub storage_image_sample_counts: Flags,
    pub max_sample_mask_words: u32,
    pub timestamp_compute_and_graphics: Bool32,
    pub timestamp_period: f32,
    pub max_clip_distances: u32,
    pub max_cull_distances: u32,
    pub max_combined_clip_and_cull_distances: u32,
    pub discrete_queue_priorities: u32,
    pub point_size_range: [f32; 2],
    pub line_width_range: [f32; 2],
    pub point_size_granularity: f32,
    pub line_width_granularity: f32,
    pub strict_lines: Bool32,
    pub standard_sample_locations: Bool32,
    pub optimal_buffer_copy_offset_alignment: DeviceSize,
    pub optimal_buffer_copy_row_pitch_alignment: DeviceSize,
    pub non_coherent_atom_size: DeviceSize,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PhysicalDeviceProperties {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: u32,
    pub device_name: [c_char; 256],
    pub pipeline_cache_uuid: [u8; 16],
    pub limits: PhysicalDeviceLimits,
    /// `VkPhysicalDeviceSparseProperties`: five `VkBool32`.
    pub sparse_properties: [Bool32; 5],
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PhysicalDeviceProperties2 {
    pub structure: u32,
    pub next: *mut c_void,
    pub properties: PhysicalDeviceProperties,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FloatControlsProperties {
    pub structure: u32,
    pub next: *mut c_void,
    pub denorm_behavior_independence: u32,
    pub rounding_mode_independence: u32,
    pub signed_zero_inf_nan_preserve_float16: Bool32,
    pub signed_zero_inf_nan_preserve_float32: Bool32,
    pub signed_zero_inf_nan_preserve_float64: Bool32,
    pub denorm_preserve_float16: Bool32,
    pub denorm_preserve_float32: Bool32,
    pub denorm_preserve_float64: Bool32,
    pub denorm_flush_to_zero_float16: Bool32,
    pub denorm_flush_to_zero_float32: Bool32,
    pub denorm_flush_to_zero_float64: Bool32,
    pub rounding_mode_rte_float16: Bool32,
    pub rounding_mode_rte_float32: Bool32,
    pub rounding_mode_rte_float64: Bool32,
    pub rounding_mode_rtz_float16: Bool32,
    pub rounding_mode_rtz_float32: Bool32,
    pub rounding_mode_rtz_float64: Bool32,
}

/// `VkPhysicalDeviceFeatures`.
#[derive(Clone, Copy, Default, Debug)]
#[repr(C)]
pub struct PhysicalDeviceFeatures {
    pub robust_buffer_access: Bool32,
    pub full_draw_index_uint32: Bool32,
    pub image_cube_array: Bool32,
    pub independent_blend: Bool32,
    pub geometry_shader: Bool32,
    pub tessellation_shader: Bool32,
    pub sample_rate_shading: Bool32,
    pub dual_src_blend: Bool32,
    pub logic_op: Bool32,
    pub multi_draw_indirect: Bool32,
    pub draw_indirect_first_instance: Bool32,
    pub depth_clamp: Bool32,
    pub depth_bias_clamp: Bool32,
    pub fill_mode_non_solid: Bool32,
    pub depth_bounds: Bool32,
    pub wide_lines: Bool32,
    pub large_points: Bool32,
    pub alpha_to_one: Bool32,
    pub multi_viewport: Bool32,
    pub sampler_anisotropy: Bool32,
    pub texture_compression_etc2: Bool32,
    pub texture_compression_astc_ldr: Bool32,
    pub texture_compression_bc: Bool32,
    pub occlusion_query_precise: Bool32,
    pub pipeline_statistics_query: Bool32,
    pub vertex_pipeline_stores_and_atomics: Bool32,
    pub fragment_stores_and_atomics: Bool32,
    pub shader_tessellation_and_geometry_point_size: Bool32,
    pub shader_image_gather_extended: Bool32,
    pub shader_storage_image_extended_formats: Bool32,
    pub shader_storage_image_multisample: Bool32,
    pub shader_storage_image_read_without_format: Bool32,
    pub shader_storage_image_write_without_format: Bool32,
    pub shader_uniform_buffer_array_dynamic_indexing: Bool32,
    pub shader_sampled_image_array_dynamic_indexing: Bool32,
    pub shader_storage_buffer_array_dynamic_indexing: Bool32,
    pub shader_storage_image_array_dynamic_indexing: Bool32,
    pub shader_clip_distance: Bool32,
    pub shader_cull_distance: Bool32,
    pub shader_float64: Bool32,
    pub shader_int64: Bool32,
    pub shader_int16: Bool32,
    pub shader_resource_residency: Bool32,
    pub shader_resource_min_lod: Bool32,
    pub sparse_binding: Bool32,
    pub sparse_residency_buffer: Bool32,
    pub sparse_residency_image_2d: Bool32,
    pub sparse_residency_image_3d: Bool32,
    pub sparse_residency_2_samples: Bool32,
    pub sparse_residency_4_samples: Bool32,
    pub sparse_residency_8_samples: Bool32,
    pub sparse_residency_16_samples: Bool32,
    pub sparse_residency_aliased: Bool32,
    pub variable_multisample_rate: Bool32,
    pub inherited_queries: Bool32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PhysicalDeviceFeatures2 {
    pub structure: u32,
    pub next: *mut c_void,
    pub features: PhysicalDeviceFeatures,
}

/// `VkPhysicalDevice16BitStorageFeatures`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Storage16Features {
    pub structure: u32,
    pub next: *mut c_void,
    pub storage_buffer_16bit_access: Bool32,
    pub uniform_and_storage_buffer_16bit_access: Bool32,
    pub storage_push_constant_16: Bool32,
    pub storage_input_output_16: Bool32,
}

/// `VkPhysicalDevice8BitStorageFeatures`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Storage8Features {
    pub structure: u32,
    pub next: *mut c_void,
    pub storage_buffer_8bit_access: Bool32,
    pub uniform_and_storage_buffer_8bit_access: Bool32,
    pub storage_push_constant_8: Bool32,
}

/// `VkPhysicalDeviceBufferDeviceAddressFeatures`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct BufferDeviceAddressFeatures {
    pub structure: u32,
    pub next: *mut c_void,
    pub buffer_device_address: Bool32,
    pub buffer_device_address_capture_replay: Bool32,
    pub buffer_device_address_multi_device: Bool32,
}

/// `VkPhysicalDeviceShaderFloat16Int8Features`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Float16Int8Features {
    pub structure: u32,
    pub next: *mut c_void,
    pub shader_float16: Bool32,
    pub shader_int8: Bool32,
}

/// `VkPhysicalDeviceShaderAtomicInt64Features`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct AtomicInt64Features {
    pub structure: u32,
    pub next: *mut c_void,
    pub shader_buffer_int64_atomics: Bool32,
    pub shader_shared_int64_atomics: Bool32,
}

#[derive(Clone, Copy, Default, Debug)]
#[repr(C)]
pub struct MemoryType {
    pub property_flags: Flags,
    pub heap_index: u32,
}

#[derive(Clone, Copy, Default, Debug)]
#[repr(C)]
pub struct MemoryHeap {
    pub size: DeviceSize,
    pub flags: Flags,
}

#[derive(Clone, Copy, Default, Debug)]
#[repr(C)]
pub struct PhysicalDeviceMemoryProperties {
    pub memory_type_count: u32,
    pub memory_types: [MemoryType; 32],
    pub memory_heap_count: u32,
    pub memory_heaps: [MemoryHeap; 16],
}

#[derive(Clone, Copy, Default, Debug)]
#[repr(C)]
pub struct QueueFamilyProperties {
    pub queue_flags: Flags,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    /// `VkExtent3D`.
    pub min_image_transfer_granularity: [u32; 3],
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct DeviceQueueCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub queue_family_index: u32,
    pub queue_count: u32,
    pub queue_priorities: *const f32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct DeviceCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub queue_create_info_count: u32,
    pub queue_create_infos: *const DeviceQueueCreateInfo,
    pub enabled_layer_count: u32,
    pub enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub enabled_extension_names: *const *const c_char,
    pub enabled_features: *const PhysicalDeviceFeatures,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct MemoryAllocateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub allocation_size: DeviceSize,
    pub memory_type_index: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct MemoryAllocateFlagsInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub device_mask: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct BufferCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub size: DeviceSize,
    pub usage: Flags,
    pub sharing_mode: u32,
    pub queue_family_index_count: u32,
    pub queue_family_indices: *const u32,
}

#[derive(Clone, Copy, Default, Debug)]
#[repr(C)]
pub struct MemoryRequirements {
    pub size: DeviceSize,
    pub alignment: DeviceSize,
    pub memory_type_bits: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct BufferDeviceAddressInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub buffer: Buffer,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ShaderModuleCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub code_size: usize,
    pub code: *const u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PushConstantRange {
    pub stage_flags: Flags,
    pub offset: u32,
    pub size: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PipelineLayoutCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub set_layout_count: u32,
    pub set_layouts: *const u64,
    pub push_constant_range_count: u32,
    pub push_constant_ranges: *const PushConstantRange,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PipelineShaderStageCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub stage: Flags,
    pub module: ShaderModule,
    pub name: *const c_char,
    pub specialization_info: *const c_void,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ComputePipelineCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub stage: PipelineShaderStageCreateInfo,
    pub layout: PipelineLayout,
    pub base_pipeline_handle: Pipeline,
    pub base_pipeline_index: i32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct CommandPoolCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub queue_family_index: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct CommandBufferAllocateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub command_pool: CommandPool,
    pub level: u32,
    pub command_buffer_count: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct CommandBufferBeginInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub inheritance_info: *const c_void,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct MemoryBarrier {
    pub structure: u32,
    pub next: *const c_void,
    pub src_access_mask: Flags,
    pub dst_access_mask: Flags,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct BufferCopy {
    pub src_offset: DeviceSize,
    pub dst_offset: DeviceSize,
    pub size: DeviceSize,
}

/// `VkImageMemoryBarrier`, whose `VkImageSubresourceRange` is spelled out.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ImageMemoryBarrier {
    pub structure: u32,
    pub next: *const c_void,
    pub src_access_mask: Flags,
    pub dst_access_mask: Flags,
    pub old_layout: u32,
    pub new_layout: u32,
    pub src_queue_family_index: u32,
    pub dst_queue_family_index: u32,
    pub image: Image,
    pub aspect_mask: Flags,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

/// `VkBufferImageCopy`, whose `VkImageSubresourceLayers` is spelled out.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct BufferImageCopy {
    pub buffer_offset: DeviceSize,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
    pub aspect_mask: Flags,
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
    pub image_offset: [i32; 3],
    pub image_extent: [u32; 3],
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct SubmitInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub wait_semaphore_count: u32,
    pub wait_semaphores: *const u64,
    pub wait_dst_stage_mask: *const Flags,
    pub command_buffer_count: u32,
    pub command_buffers: *const CommandBuffer,
    pub signal_semaphore_count: u32,
    pub signal_semaphores: *const u64,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FenceCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct SemaphoreCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct WaylandSurfaceCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub display: *mut c_void,
    pub surface: *mut c_void,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct XlibSurfaceCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub display: *mut c_void,
    pub window: c_ulong,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct XcbSurfaceCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub connection: *mut c_void,
    pub window: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Win32SurfaceCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub instance: *mut c_void,
    pub window: *mut c_void,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct AndroidSurfaceCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub window: *mut c_void,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct HeadlessSurfaceCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
}

#[derive(Clone, Copy, Default, Debug)]
#[repr(C)]
pub struct SurfaceCapabilities {
    pub min_image_count: u32,
    pub max_image_count: u32,
    pub current_extent: [u32; 2],
    pub min_image_extent: [u32; 2],
    pub max_image_extent: [u32; 2],
    pub max_image_array_layers: u32,
    pub supported_transforms: Flags,
    pub current_transform: Flags,
    pub supported_composite_alpha: Flags,
    pub supported_usage_flags: Flags,
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
#[repr(C)]
pub struct SurfaceFormat {
    pub format: u32,
    pub color_space: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct SwapchainCreateInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub flags: Flags,
    pub surface: Surface,
    pub min_image_count: u32,
    pub image_format: u32,
    pub image_color_space: u32,
    pub image_extent: [u32; 2],
    pub image_array_layers: u32,
    pub image_usage: Flags,
    pub image_sharing_mode: u32,
    pub queue_family_index_count: u32,
    pub queue_family_indices: *const u32,
    pub pre_transform: Flags,
    pub composite_alpha: Flags,
    pub present_mode: u32,
    pub clipped: Bool32,
    pub old_swapchain: Swapchain,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PresentInfo {
    pub structure: u32,
    pub next: *const c_void,
    pub wait_semaphore_count: u32,
    pub wait_semaphores: *const Semaphore,
    pub swapchain_count: u32,
    pub swapchains: *const Swapchain,
    pub image_indices: *const u32,
    pub results: *mut Code,
}

/// Declares a table of functions of Vulkan, and how it is filled: each function is
/// looked up by its name, and has the type that the header gives it.
macro_rules! functions {
    ($(#[$doc:meta])* $table:ident { $($field:ident: $name:literal ($($argument:ty),*) $(-> $result:ty)?;)* }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug)]
        pub struct $table {
            $(pub $field: unsafe extern "system" fn($($argument),*) $(-> $result)?,)*
        }

        impl $table {
            /// Fills the table with what `find` gives for each name.
            ///
            /// # Safety
            ///
            /// `find` gives the function of Vulkan with that name, or nothing.
            pub unsafe fn load(find: impl Fn(&CStr) -> Option<VoidFunction>) -> Result<Self> {
                Ok(Self {
                    $($field: {
                        type Function = unsafe extern "system" fn($($argument),*) $(-> $result)?;
                        let missing = || Error::Unavailable(format!("the driver has no {}", $name.to_string_lossy()));
                        let function = find($name).ok_or_else(missing)?;
                        // SAFETY: the caller says that this is the function of that
                        // name, whose type the header of Vulkan gives as this one.
                        unsafe { std::mem::transmute::<VoidFunction, Function>(function) }
                    },)*
                })
            }
        }
    };
}

/// `vkGetInstanceProcAddr`, the one function that the library itself is asked for.
pub type GetInstanceProcAddr = unsafe extern "system" fn(Instance, *const c_char) -> Option<VoidFunction>;

functions! {
    /// The functions that need no instance.
    GlobalFunctions {
        enumerate_instance_layer_properties: c"vkEnumerateInstanceLayerProperties"
            (*mut u32, *mut LayerProperties) -> Code;
        enumerate_instance_extension_properties: c"vkEnumerateInstanceExtensionProperties"
            (*const c_char, *mut u32, *mut ExtensionProperties) -> Code;
        create_instance: c"vkCreateInstance" (*const InstanceCreateInfo, *const c_void, *mut Instance) -> Code;
    }
}

functions! {
    /// The functions of an instance.
    InstanceFunctions {
        destroy_instance: c"vkDestroyInstance" (Instance, *const c_void);
        enumerate_physical_devices: c"vkEnumeratePhysicalDevices" (Instance, *mut u32, *mut PhysicalDevice) -> Code;
        get_physical_device_properties: c"vkGetPhysicalDeviceProperties"
            (PhysicalDevice, *mut PhysicalDeviceProperties);
        get_physical_device_properties2: c"vkGetPhysicalDeviceProperties2"
            (PhysicalDevice, *mut PhysicalDeviceProperties2);
        get_physical_device_features2: c"vkGetPhysicalDeviceFeatures2" (PhysicalDevice, *mut PhysicalDeviceFeatures2);
        get_physical_device_memory_properties: c"vkGetPhysicalDeviceMemoryProperties"
            (PhysicalDevice, *mut PhysicalDeviceMemoryProperties);
        get_physical_device_queue_family_properties: c"vkGetPhysicalDeviceQueueFamilyProperties"
            (PhysicalDevice, *mut u32, *mut QueueFamilyProperties);
        enumerate_device_extension_properties: c"vkEnumerateDeviceExtensionProperties"
            (PhysicalDevice, *const c_char, *mut u32, *mut ExtensionProperties) -> Code;
        create_device: c"vkCreateDevice" (PhysicalDevice, *const DeviceCreateInfo, *const c_void, *mut Device) -> Code;
        get_device_proc_addr: c"vkGetDeviceProcAddr" (Device, *const c_char) -> Option<VoidFunction>;
    }
}

functions! {
    /// The functions of the extension that passes on the messages of layers.
    MessengerFunctions {
        create_debug_utils_messenger: c"vkCreateDebugUtilsMessengerEXT"
            (Instance, *const MessengerCreateInfo, *const c_void, *mut DebugUtilsMessenger) -> Code;
        destroy_debug_utils_messenger: c"vkDestroyDebugUtilsMessengerEXT"
            (Instance, DebugUtilsMessenger, *const c_void);
    }
}

/// The functions that make a surface of a window: `vkCreateXlibSurfaceKHR` and its
/// like, each of which takes a structure of its own.
pub type CreateSurface = unsafe extern "system" fn(Instance, *const c_void, *const c_void, *mut Surface) -> Code;

functions! {
    /// The functions of the extension that asks what a window takes.
    SurfaceFunctions {
        destroy_surface: c"vkDestroySurfaceKHR" (Instance, Surface, *const c_void);
        get_physical_device_surface_support: c"vkGetPhysicalDeviceSurfaceSupportKHR"
            (PhysicalDevice, u32, Surface, *mut Bool32) -> Code;
        get_physical_device_surface_capabilities: c"vkGetPhysicalDeviceSurfaceCapabilitiesKHR"
            (PhysicalDevice, Surface, *mut SurfaceCapabilities) -> Code;
        get_physical_device_surface_formats: c"vkGetPhysicalDeviceSurfaceFormatsKHR"
            (PhysicalDevice, Surface, *mut u32, *mut SurfaceFormat) -> Code;
        get_physical_device_surface_present_modes: c"vkGetPhysicalDeviceSurfacePresentModesKHR"
            (PhysicalDevice, Surface, *mut u32, *mut u32) -> Code;
    }
}

functions! {
    /// The functions of the extension that shows images in a window.
    SwapchainFunctions {
        create_swapchain: c"vkCreateSwapchainKHR"
            (Device, *const SwapchainCreateInfo, *const c_void, *mut Swapchain) -> Code;
        destroy_swapchain: c"vkDestroySwapchainKHR" (Device, Swapchain, *const c_void);
        get_swapchain_images: c"vkGetSwapchainImagesKHR" (Device, Swapchain, *mut u32, *mut Image) -> Code;
        acquire_next_image: c"vkAcquireNextImageKHR" (Device, Swapchain, u64, Semaphore, Fence, *mut u32) -> Code;
        queue_present: c"vkQueuePresentKHR" (Queue, *const PresentInfo) -> Code;
    }
}

functions! {
    /// The functions of a device.
    DeviceFunctions {
        destroy_device: c"vkDestroyDevice" (Device, *const c_void);
        get_device_queue: c"vkGetDeviceQueue" (Device, u32, u32, *mut Queue);
        device_wait_idle: c"vkDeviceWaitIdle" (Device) -> Code;
        allocate_memory: c"vkAllocateMemory"
            (Device, *const MemoryAllocateInfo, *const c_void, *mut DeviceMemory) -> Code;
        free_memory: c"vkFreeMemory" (Device, DeviceMemory, *const c_void);
        map_memory: c"vkMapMemory" (Device, DeviceMemory, DeviceSize, DeviceSize, Flags, *mut *mut c_void) -> Code;
        create_buffer: c"vkCreateBuffer" (Device, *const BufferCreateInfo, *const c_void, *mut Buffer) -> Code;
        destroy_buffer: c"vkDestroyBuffer" (Device, Buffer, *const c_void);
        get_buffer_memory_requirements: c"vkGetBufferMemoryRequirements" (Device, Buffer, *mut MemoryRequirements);
        bind_buffer_memory: c"vkBindBufferMemory" (Device, Buffer, DeviceMemory, DeviceSize) -> Code;
        get_buffer_device_address: c"vkGetBufferDeviceAddress" (Device, *const BufferDeviceAddressInfo) -> u64;
        create_shader_module: c"vkCreateShaderModule"
            (Device, *const ShaderModuleCreateInfo, *const c_void, *mut ShaderModule) -> Code;
        destroy_shader_module: c"vkDestroyShaderModule" (Device, ShaderModule, *const c_void);
        create_pipeline_layout: c"vkCreatePipelineLayout"
            (Device, *const PipelineLayoutCreateInfo, *const c_void, *mut PipelineLayout) -> Code;
        destroy_pipeline_layout: c"vkDestroyPipelineLayout" (Device, PipelineLayout, *const c_void);
        create_compute_pipelines: c"vkCreateComputePipelines"
            (Device, u64, u32, *const ComputePipelineCreateInfo, *const c_void, *mut Pipeline) -> Code;
        destroy_pipeline: c"vkDestroyPipeline" (Device, Pipeline, *const c_void);
        create_command_pool: c"vkCreateCommandPool"
            (Device, *const CommandPoolCreateInfo, *const c_void, *mut CommandPool) -> Code;
        destroy_command_pool: c"vkDestroyCommandPool" (Device, CommandPool, *const c_void);
        reset_command_pool: c"vkResetCommandPool" (Device, CommandPool, Flags) -> Code;
        allocate_command_buffers: c"vkAllocateCommandBuffers"
            (Device, *const CommandBufferAllocateInfo, *mut CommandBuffer) -> Code;
        begin_command_buffer: c"vkBeginCommandBuffer" (CommandBuffer, *const CommandBufferBeginInfo) -> Code;
        end_command_buffer: c"vkEndCommandBuffer" (CommandBuffer) -> Code;
        cmd_bind_pipeline: c"vkCmdBindPipeline" (CommandBuffer, u32, Pipeline);
        cmd_push_constants: c"vkCmdPushConstants" (CommandBuffer, PipelineLayout, Flags, u32, u32, *const c_void);
        cmd_dispatch: c"vkCmdDispatch" (CommandBuffer, u32, u32, u32);
        cmd_pipeline_barrier: c"vkCmdPipelineBarrier"
            (CommandBuffer, Flags, Flags, Flags, u32, *const MemoryBarrier, u32, *const c_void,
            u32, *const ImageMemoryBarrier);
        cmd_copy_buffer: c"vkCmdCopyBuffer" (CommandBuffer, Buffer, Buffer, u32, *const BufferCopy);
        cmd_copy_buffer_to_image: c"vkCmdCopyBufferToImage"
            (CommandBuffer, Buffer, Image, u32, u32, *const BufferImageCopy);
        cmd_fill_buffer: c"vkCmdFillBuffer" (CommandBuffer, Buffer, DeviceSize, DeviceSize, u32);
        queue_submit: c"vkQueueSubmit" (Queue, u32, *const SubmitInfo, Fence) -> Code;
        create_fence: c"vkCreateFence" (Device, *const FenceCreateInfo, *const c_void, *mut Fence) -> Code;
        destroy_fence: c"vkDestroyFence" (Device, Fence, *const c_void);
        reset_fences: c"vkResetFences" (Device, u32, *const Fence) -> Code;
        wait_for_fences: c"vkWaitForFences" (Device, u32, *const Fence, Bool32, u64) -> Code;
        get_fence_status: c"vkGetFenceStatus" (Device, Fence) -> Code;
        create_semaphore: c"vkCreateSemaphore"
            (Device, *const SemaphoreCreateInfo, *const c_void, *mut Semaphore) -> Code;
        destroy_semaphore: c"vkDestroySemaphore" (Device, Semaphore, *const c_void);
    }
}
