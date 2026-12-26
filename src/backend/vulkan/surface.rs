use super::VulkanTexture;
use super::context::Context;
use super::queue::VulkanQueue;
use crate::TextureFormat;
use crate::backend::{QueueObject, SurfaceObject, TextureObject};
use crate::device::{Lock, QueueKind};
use crate::error::{Error, Result};
use ash::vk;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError};
use std::time::Duration;

/// An image of the swapchain.
struct Image {
    image: vk::Image,
    /// Signalled when it is ready to be shown.
    drawn: vk::Semaphore,
}

/// A window's swapchain.
pub(super) struct VulkanSurface {
    context: Arc<Context>,
    /// Gives images their first layout.
    beginner: Arc<VulkanQueue>,
    functions: ash::khr::surface::Instance,
    swapchains: ash::khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    format: TextureFormat,
    color_space: vk::ColorSpaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<Image>,
    /// Signalled when the acquired image can be drawn to.
    free: vk::Fence,
    current: Option<(u32, Arc<VulkanTexture>)>,
    /// What the images were made for, while they can be used.
    made: Option<(u32, u32, bool)>,
    /// Whether others would suit the window better. They are made when the
    /// program asks for any, not by themselves: some systems always say so.
    stale: bool,
    /// Whether the window has another size than was asked for.
    misfits: bool,
}

impl VulkanSurface {
    /// # Safety
    ///
    /// Display and window must be valid.
    pub unsafe fn new(beginner: &Arc<VulkanQueue>, display: RawDisplayHandle, window: RawWindowHandle) -> Result<Self> {
        let context = beginner.context();
        let (entry, instance) = (&context.instance.entry, &context.instance.instance);
        if !context.abilities.can_present() {
            return Err(Error::Unavailable("the Vulkan device cannot draw to windows".to_owned()));
        }
        // The functions of an extension that is missing must not be called.
        let (system, wanted) = match window {
            RawWindowHandle::Wayland(_) => ("Wayland", ash::khr::wayland_surface::NAME),
            RawWindowHandle::Xlib(_) => ("Xlib", ash::khr::xlib_surface::NAME),
            RawWindowHandle::Xcb(_) => ("XCB", ash::khr::xcb_surface::NAME),
            RawWindowHandle::Win32(_) => ("Windows", ash::khr::win32_surface::NAME),
            RawWindowHandle::AndroidNdk(_) => ("Android", ash::khr::android_surface::NAME),
            _ => return Err(Error::Unavailable("Vulkan cannot draw to windows of this system".to_owned())),
        };
        if ![ash::khr::surface::NAME, wanted].iter().all(|name| context.instance.has(name)) {
            return Err(Error::Unavailable(format!("Vulkan's drivers cannot draw to windows of {system}")));
        }
        let gone = || Error::Invalid("the window has no connection to its display".to_owned());
        // SAFETY: the caller gives valid handles; the structures live until
        // after each call.
        let surface = unsafe {
            match (display, window) {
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
                        .hinstance(window.hinstance.map_or(0, |h| h.get()))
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
        let surface = surface.map_err(Context::error)?;
        let mut this = Self {
            context: context.clone(),
            beginner: beginner.clone(),
            functions: ash::khr::surface::Instance::new(entry, instance),
            swapchains: ash::khr::swapchain::Device::new(instance, &context.device),
            surface,
            format: TextureFormat::BGRA8UnormSRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            swapchain: vk::SwapchainKHR::null(),
            images: Vec::new(),
            free: vk::Fence::null(),
            current: None,
            made: None,
            stale: false,
            misfits: false,
        };
        let (_, family) = context.queue(QueueKind::General);
        // SAFETY: surface and device are valid.
        unsafe {
            let shows = this.functions.get_physical_device_surface_support(context.physical, family, surface);
            if !shows.map_err(Context::error)? {
                return Err(Error::Unavailable("the Vulkan device cannot draw to this window".to_owned()));
            }
            let formats = this.functions.get_physical_device_surface_formats(context.physical, surface);
            let formats = formats.map_err(Context::error)?;
            let known = [
                (vk::Format::B8G8R8A8_SRGB, TextureFormat::BGRA8UnormSRGB),
                (vk::Format::R8G8B8A8_SRGB, TextureFormat::RGBA8UnormSRGB),
            ];
            let chosen = known.iter().find_map(|(format, own)| {
                let found = formats
                    .iter()
                    .find(|f| f.format == *format && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)?;
                Some((*own, found.color_space))
            });
            (this.format, this.color_space) =
                chosen.ok_or_else(|| Error::Unavailable("the window takes no sRGB images".to_owned()))?;
            let info = vk::FenceCreateInfo::default();
            this.free = context.device.create_fence(&info, None).map_err(Context::error)?;
        }
        Ok(this)
    }

    /// Makes sure that nobody draws to the acquired image any more, whoever
    /// still has it.
    fn release(&mut self) -> Option<(u32, Arc<VulkanTexture>)> {
        let current = self.current.take()?;
        let _alone = self.context.images.write().unwrap_or_else(PoisonError::into_inner);
        current.1.gone.store(true, Ordering::Release);
        Some(current)
    }

    /// Destroys the swapchain's images and gives the swapchain, which has to
    /// be destroyed after its successor was made.
    fn retire(&mut self) -> vk::SwapchainKHR {
        self.made = None;
        self.release();
        self.context.wait_idle();
        for image in self.images.drain(..) {
            // SAFETY: the device is idle.
            unsafe { self.context.device.destroy_semaphore(image.drawn, None) };
        }
        std::mem::replace(&mut self.swapchain, vk::SwapchainKHR::null())
    }

    /// Gives back an image that cannot be shown, which is only possible with
    /// the whole swapchain. The next `acquire` asks for another one.
    fn give_up(&mut self) {
        let old = self.retire();
        // SAFETY: the device is idle, and nothing else uses it.
        unsafe { self.swapchains.destroy_swapchain(old, None) };
    }
}

impl Drop for VulkanSurface {
    fn drop(&mut self) {
        self.give_up();
        // SAFETY: the device is idle, and nothing else uses these.
        unsafe {
            self.context.device.destroy_fence(self.free, None);
            self.functions.destroy_surface(self.surface, None);
        }
    }
}

impl SurfaceObject for VulkanSurface {
    fn format(&self) -> TextureFormat {
        self.format
    }

    fn configure(&mut self, width: u32, height: u32, vsync: bool) -> Result<()> {
        let physical = self.context.physical;
        // SAFETY: the surface is valid.
        let limits = unsafe { self.functions.get_physical_device_surface_capabilities(physical, self.surface) };
        let limits = limits.map_err(Context::error)?;
        let (least, most) = (limits.min_image_extent, limits.max_image_extent);
        // Systems whose windows have a size of their own insist on it; the
        // frontend asks for that size again after a resize. Until then there are
        // no images, and nothing has to stop for that.
        let extent = vk::Extent2D {
            width: width.clamp(least.width, most.width.max(least.width)),
            height: height.clamp(least.height, most.height.max(least.height)),
        };
        self.misfits = extent != (vk::Extent2D { width, height });
        if self.misfits || (self.made == Some((width, height, vsync)) && !self.stale) {
            return Ok(());
        }
        let old = self.retire();
        // SAFETY: the surface is valid; the structures live until after each
        // call; the old swapchain is not used any more.
        unsafe {
            let result = (|| {
                let modes = self.functions.get_physical_device_surface_present_modes(physical, self.surface)?;
                let fast = [vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE];
                let fast = fast.into_iter().find(|mode| !vsync && modes.contains(mode));
                let ceiling = if limits.max_image_count == 0 { u32::MAX } else { limits.max_image_count };
                let wanted = vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST;
                // Frames can be read, and frames of other devices are copied.
                if !limits.supported_usage_flags.contains(wanted) {
                    return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
                }
                let identity = vk::SurfaceTransformFlagsKHR::IDENTITY;
                let upright = limits.supported_transforms.contains(identity);
                let alpha = [
                    vk::CompositeAlphaFlagsKHR::OPAQUE,
                    vk::CompositeAlphaFlagsKHR::INHERIT,
                    vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
                ];
                let alpha = alpha.into_iter().find(|a| limits.supported_composite_alpha.contains(*a));
                // Queues of every kind can read and write frames.
                let families = &self.context.sharing;
                let shared = families.len() > 1;
                let sharing = if shared { vk::SharingMode::CONCURRENT } else { vk::SharingMode::EXCLUSIVE };
                let info = vk::SwapchainCreateInfoKHR::default()
                    .surface(self.surface)
                    .min_image_count((limits.min_image_count + 1).min(ceiling))
                    .image_format(super::VulkanBackend::format(self.format))
                    .image_color_space(self.color_space)
                    .image_extent(extent)
                    .image_array_layers(1)
                    .image_usage(wanted)
                    .image_sharing_mode(sharing)
                    .queue_family_indices(if shared { families } else { &[] })
                    .pre_transform(if upright { identity } else { limits.current_transform })
                    .composite_alpha(alpha.unwrap_or(vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED))
                    .present_mode(fast.unwrap_or(vk::PresentModeKHR::FIFO))
                    .clipped(true)
                    .old_swapchain(old);
                self.swapchains.create_swapchain(&info, None)
            })();
            self.swapchains.destroy_swapchain(old, None);
            self.swapchain = result.map_err(Context::error)?;
            let images = self.swapchains.get_swapchain_images(self.swapchain).map_err(Context::error)?;
            for image in images {
                let info = vk::SemaphoreCreateInfo::default();
                let drawn = self.context.device.create_semaphore(&info, None).map_err(Context::error)?;
                self.images.push(Image { image, drawn });
            }
        }
        self.made = Some((width, height, vsync));
        self.stale = false;
        Ok(())
    }

    fn acquire(&mut self) -> Result<Option<Arc<dyn TextureObject>>> {
        /// Some systems have no images for windows that nobody sees.
        const PATIENCE: Duration = Duration::from_secs(1);
        if self.misfits || self.made.is_none() {
            return Ok(None);
        }
        if let Some((_, texture)) = &self.current {
            return Ok(Some(texture.clone()));
        }
        let fences = [self.free];
        let patience = PATIENCE.as_nanos() as u64;
        // SAFETY: the fence is not in use: it was waited for.
        let index = unsafe {
            let acquired =
                self.swapchains.acquire_next_image(self.swapchain, patience, vk::Semaphore::null(), self.free);
            let index = match acquired {
                Ok((index, is_suboptimal)) => {
                    self.stale |= is_suboptimal;
                    index
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.made = None;
                    return Ok(None);
                }
                Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => return Err(Error::Timeout),
                Err(error) => return Err(Context::error(error)),
            };
            self.context.device.wait_for_fences(&fences, true, u64::MAX).map_err(Context::error)?;
            self.context.device.reset_fences(&fences).map_err(Context::error)?;
            index
        };
        let image = self.images.get(index as usize).ok_or_else(|| Context::failed("an unknown swapchain image"))?;
        let home = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        let mut texture = VulkanTexture::new(&self.context, image.image, false, self.format, home);
        if let Err(error) = texture.begin(&self.beginner) {
            self.give_up();
            return Err(error);
        }
        let texture = Arc::new(texture);
        self.current = Some((index, texture.clone()));
        Ok(Some(texture))
    }

    fn present(&mut self, queue: &dyn QueueObject) -> Result<()> {
        let Some((index, texture)) = self.current.clone() else { return Ok(()) };
        let Some(queue) = queue.as_any().downcast_ref::<VulkanQueue>() else {
            return Err(Context::failed("a queue of another backend"));
        };
        if !Arc::ptr_eq(queue.context(), &self.context) {
            return Err(Context::failed("a queue of another device"));
        }
        let drawn = [self.images[index as usize].drawn];
        // Before the image is handed over: others may still have the texture.
        self.release();
        let handed = queue.run(&[], texture.begun(), &drawn, |encoder| {
            encoder.hand_over(&texture);
            Ok(())
        });
        if let Err(error) = handed {
            self.give_up();
            return Err(error);
        }
        let (swapchains, indices) = ([self.swapchain], [index]);
        let info =
            vk::PresentInfoKHR::default().wait_semaphores(&drawn).swapchains(&swapchains).image_indices(&indices);
        let queue = Lock::get(queue.queue());
        // SAFETY: the queue is locked; the structures live until after the
        // call.
        match unsafe { self.swapchains.queue_present(*queue, &info) } {
            // The next `acquire` asks for new images if they are needed.
            Ok(is_suboptimal) => {
                self.stale |= is_suboptimal;
                Ok(())
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(()),
            Err(error) => {
                // The image may not be the window's again.
                drop(queue);
                self.give_up();
                Err(Context::error(error))
            }
        }
    }
}
