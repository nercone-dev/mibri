//! The loader, and the devices it knows.

use super::Context;
use super::extensions::Extensions;
use crate::error::{Error, Result};
use crate::system::Library;
use ash::vk;
use std::ffi::CStr;
use std::sync::Arc;

/// A connection to the Vulkan loader.
pub struct Instance {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    /// The version that was asked for: no device is used as a newer one.
    pub(super) version: u32,
    pub extensions: Extensions,
}

impl Instance {
    const VALIDATION: &CStr = c"VK_LAYER_KHRONOS_validation";
    const LOADER: &CStr = cfg_select! {
        windows => { c"vulkan-1.dll" }
        any(target_os = "android", target_os = "openbsd", target_os = "netbsd") => { c"libvulkan.so" }
        _ => { c"libvulkan.so.1" }
    };

    pub fn new(validation: bool) -> Result<Arc<Self>> {
        let entry = Self::load()?;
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
            let extensions = Extensions::of_instance(&known);
            let names = extensions.names();
            let info = vk::InstanceCreateInfo::default()
                .application_info(&application)
                .enabled_layer_names(&layers)
                .enabled_extension_names(&names);
            let instance = entry.create_instance(&info, None).map_err(Context::error)?;
            Ok(Arc::new(Self { entry, instance, version, extensions }))
        }
    }

    fn load() -> Result<ash::Entry> {
        let missing = |error| Error::Unavailable(format!("Vulkan: {error}"));
        // SAFETY: loading the system's Vulkan loader runs its initializers. The
        // function has this type, and stays as the library does.
        unsafe {
            let library = Library::open(&[Self::LOADER]).map_err(missing)?;
            let get_instance_proc_addr = library.get(c"vkGetInstanceProcAddr").map_err(missing)?;
            Ok(ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr }))
        }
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
