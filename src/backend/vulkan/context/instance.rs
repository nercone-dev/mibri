//! The loader, and the devices it knows.

use super::Context;
use crate::error::{Error, Result};
use crate::library::Library;
use ash::vk;
use std::ffi::CStr;
use std::sync::Arc;

/// A connection to the Vulkan loader.
pub struct Instance {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    /// The version that was asked for: no device is used as a newer one.
    pub(super) version: u32,
    /// The extensions that are there, of those that windows need.
    #[cfg(feature = "surface")]
    pub(super) extensions: Vec<&'static CStr>,
}

impl Instance {
    const VALIDATION: &CStr = c"VK_LAYER_KHRONOS_validation";
    const LOADER: &CStr = cfg_select! {
        windows => { c"vulkan-1.dll" }
        any(target_os = "android", target_os = "openbsd", target_os = "netbsd") => { c"libvulkan.so" }
        _ => { c"libvulkan.so.1" }
    };

    pub fn new(validation: bool) -> Result<Arc<Self>> {
        let missing = |error| Error::Unavailable(format!("Vulkan: {error}"));
        // SAFETY: loading the system's Vulkan loader runs its initializers. The
        // function has this type, and stays as the library does.
        let entry = unsafe {
            let library = Library::open(&[Self::LOADER]).map_err(missing)?;
            let get_instance_proc_addr = library.get(c"vkGetInstanceProcAddr").map_err(missing)?;
            ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr })
        };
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
    pub(super) fn extensions() -> &'static [&'static CStr] {
        &[
            ash::khr::surface::NAME,
            ash::khr::xlib_surface::NAME,
            ash::khr::xcb_surface::NAME,
            ash::khr::wayland_surface::NAME,
            ash::khr::win32_surface::NAME,
            ash::khr::android_surface::NAME,
            // A surface without a window, for the tests.
            #[cfg(test)]
            ash::ext::headless_surface::NAME,
            ash::khr::get_surface_capabilities2::NAME,
            ash::ext::surface_maintenance1::NAME,
        ]
    }

    #[cfg(not(feature = "surface"))]
    pub(super) fn extensions() -> &'static [&'static CStr] {
        &[]
    }

    /// Whether the functions of an extension can be called.
    #[cfg(feature = "surface")]
    pub fn has(&self, extension: &CStr) -> bool {
        self.extensions.contains(&extension)
    }

    /// The extensions of devices that windows make use of.
    #[cfg(feature = "surface")]
    pub(super) fn window_extensions(&self) -> &'static [&'static CStr] {
        const WANTED: [&CStr; 2] = [ash::khr::swapchain::NAME, ash::ext::swapchain_maintenance1::NAME];
        // (Each needs these of the instance.)
        let has_both =
            self.has(ash::khr::get_surface_capabilities2::NAME) && self.has(ash::ext::surface_maintenance1::NAME);
        match (self.has(ash::khr::surface::NAME), has_both) {
            (false, _) => &[],
            (true, false) => &WANTED[..1],
            (true, true) => &WANTED,
        }
    }

    #[cfg(not(feature = "surface"))]
    pub(super) fn window_extensions(&self) -> &'static [&'static CStr] {
        &[]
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
