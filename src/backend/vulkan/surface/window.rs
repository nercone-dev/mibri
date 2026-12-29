//! The windows of each system, as Vulkan takes them.

use crate::backend::vulkan::context::{Context, Instance};
use crate::error::{Error, Result};
use ash::vk;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use std::ffi::CStr;

/// A window that something can be drawn to.
pub struct Window {
    pub display: RawDisplayHandle,
    pub window: RawWindowHandle,
}

impl Window {
    /// The name of the window system, and the extension that knows it.
    fn system(&self) -> Option<(&'static str, &'static CStr)> {
        match self.window {
            RawWindowHandle::Wayland(_) => Some(("Wayland", ash::khr::wayland_surface::NAME)),
            RawWindowHandle::Xlib(_) => Some(("Xlib", ash::khr::xlib_surface::NAME)),
            RawWindowHandle::Xcb(_) => Some(("XCB", ash::khr::xcb_surface::NAME)),
            RawWindowHandle::Win32(_) => Some(("Windows", ash::khr::win32_surface::NAME)),
            RawWindowHandle::AndroidNdk(_) => Some(("Android", ash::khr::android_surface::NAME)),
            _ => None,
        }
    }

    /// Makes the driver's surface for the window.
    ///
    /// # Safety
    ///
    /// Display and window must be valid.
    pub unsafe fn surface(&self, instance: &Instance) -> Result<vk::SurfaceKHR> {
        let (system, extension) = self
            .system()
            .ok_or_else(|| Error::Unavailable("Vulkan cannot draw to windows of this system".to_owned()))?;
        // The functions of an extension that is missing must not be called.
        if ![ash::khr::surface::NAME, extension].iter().all(|name| instance.extensions.has(name)) {
            return Err(Error::Unavailable(format!("Vulkan's drivers cannot draw to windows of {system}")));
        }
        let gone = || Error::Invalid("the window has no connection to its display".to_owned());
        let (entry, instance) = (&instance.entry, &instance.instance);
        // SAFETY: the caller gives valid handles; the structures live until
        // after each call.
        let surface = unsafe {
            match (self.display, self.window) {
                (RawDisplayHandle::Wayland(display), RawWindowHandle::Wayland(window)) => {
                    let info = vk::WaylandSurfaceCreateInfoKHR::default()
                        .display(display.display.as_ptr())
                        .surface(window.surface.as_ptr());
                    ash::khr::wayland_surface::Instance::new(entry, instance).create_wayland_surface(&info, None)
                }
                (RawDisplayHandle::Xlib(display), RawWindowHandle::Xlib(window)) => {
                    let display = display.display.ok_or_else(gone)?.as_ptr();
                    let info = vk::XlibSurfaceCreateInfoKHR::default().dpy(display.cast()).window(window.window);
                    ash::khr::xlib_surface::Instance::new(entry, instance).create_xlib_surface(&info, None)
                }
                (RawDisplayHandle::Xcb(display), RawWindowHandle::Xcb(window)) => {
                    let connection = display.connection.ok_or_else(gone)?.as_ptr();
                    let info = vk::XcbSurfaceCreateInfoKHR::default()
                        .connection(connection.cast())
                        .window(window.window.get());
                    ash::khr::xcb_surface::Instance::new(entry, instance).create_xcb_surface(&info, None)
                }
                (_, RawWindowHandle::Win32(window)) => {
                    let info = vk::Win32SurfaceCreateInfoKHR::default()
                        .hinstance(window.hinstance.map_or_else(Self::program, |h| h.get()))
                        .hwnd(window.hwnd.get());
                    ash::khr::win32_surface::Instance::new(entry, instance).create_win32_surface(&info, None)
                }
                (_, RawWindowHandle::AndroidNdk(window)) => {
                    let info =
                        vk::AndroidSurfaceCreateInfoKHR::default().window(window.a_native_window.as_ptr().cast());
                    ash::khr::android_surface::Instance::new(entry, instance).create_android_surface(&info, None)
                }
                _ => return Err(Error::Invalid("the window belongs to another display".to_owned())),
            }
        };
        surface.map_err(Context::error)
    }

    /// The handle of the running program, which Windows wants to have and windows need not name.
    fn program() -> isize {
        #[cfg(windows)]
        return crate::system::Library::program();
        #[cfg(not(windows))]
        0
    }
}
