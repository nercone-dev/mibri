//! A window's swapchain.

use super::context::Context;
use super::queue::VulkanQueue;
use super::texture::VulkanTexture;
use super::timeline::FrameUse;
use crate::TextureFormat;
use crate::backend::{QueueObject, SurfaceObject, TextureObject};
use crate::device::{Lock, QueueKind};
use crate::error::{Error, Result};
use ash::vk;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

/// An image of the swapchain.
struct Image {
    image: vk::Image,
    /// Signalled when it is ready to be shown.
    drawn: vk::Semaphore,
    /// Work that draws to it or reads it.
    uses: Vec<FrameUse>,
    /// Signalled when the window system does not need `drawn` any more. Null
    /// where it does not tell.
    shown: vk::Fence,
    /// The queue that showed it, until `shown` was waited for.
    shown_by: Option<Arc<Mutex<vk::Queue>>>,
}

impl Image {
    /// Notes what was done with a frame of this image.
    fn note(&mut self, texture: &VulkanTexture) {
        self.uses.retain(|usage| !usage.is_over());
        self.uses.append(&mut Lock::get(&texture.uses));
    }
}

/// A window's swapchain.
pub(super) struct VulkanSurface {
    context: Arc<Context>,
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
}

impl VulkanSurface {
    /// How long the window system may take. Some have no images for windows that
    /// nobody sees.
    const PATIENCE: Duration = Duration::from_secs(1);

    /// # Safety
    ///
    /// Display and window must be valid.
    pub unsafe fn new(context: &Arc<Context>, display: RawDisplayHandle, window: RawWindowHandle) -> Result<Self> {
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
        // SAFETY: the surface was just made, and the window stays, as the caller says.
        unsafe { Self::of(context, surface.map_err(Context::error)?) }
    }

    /// Takes a surface of the driver, which is destroyed with this.
    ///
    /// # Safety
    ///
    /// It is one of this instance, nobody else uses it, and what it shows outlives it.
    unsafe fn of(context: &Arc<Context>, surface: vk::SurfaceKHR) -> Result<Self> {
        let (entry, instance) = (&context.instance.entry, &context.instance.instance);
        let mut this = Self {
            context: context.clone(),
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
        };
        let family = context.family_index(QueueKind::General);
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
    fn close(&mut self) -> Option<(u32, Arc<VulkanTexture>)> {
        let current = self.current.take()?;
        let _alone = self.context.images.write().unwrap_or_else(PoisonError::into_inner);
        current.1.gone.store(true, Ordering::Release);
        Some(current)
    }

    /// The same, and notes what is still done with it.
    fn release(&mut self) {
        if let Some((index, texture)) = self.close()
            && let Some(image) = self.images.get_mut(index as usize)
        {
            image.note(&texture);
        }
    }

    /// Waits until the window system does not need the semaphore of an image
    /// any more.
    fn settle(&mut self, index: usize) {
        let device = &self.context.device;
        let Some(image) = self.images.get_mut(index) else { return };
        let Some(queue) = image.shown_by.take() else { return };
        if image.shown != vk::Fence::null() {
            let fences = [image.shown];
            // SAFETY: the fence was given to the window system and not reset.
            let told = unsafe { device.wait_for_fences(&fences, true, Self::PATIENCE.as_nanos() as u64) };
            // SAFETY: the fence is signalled.
            if told.is_ok() && unsafe { device.reset_fences(&fences) }.is_ok() {
                return;
            }
        }
        let queue = Lock::get(&queue);
        // SAFETY: the queue is locked. If the device is lost there is nothing to
        // wait for.
        let _ = unsafe { device.queue_wait_idle(*queue) };
        // The fence may still be signalled some time, so another one takes its
        // place. (Without one, the queue is what is waited for.)
        if image.shown != vk::Fence::null() {
            // SAFETY: the queue has nothing left that would use the old one.
            unsafe {
                device.destroy_fence(image.shown, None);
                image.shown = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap_or_default();
            }
        }
    }

    /// Waits until the image that was acquired is free, and makes the fence
    /// ready for the next one.
    fn wait_for_free(&mut self) -> Result<()> {
        let (device, fences) = (&self.context.device, [self.free]);
        // SAFETY: the fence was given to the window system, and is signalled
        // when it is reset. A new one takes its place if that is not possible.
        unsafe {
            loop {
                match device.wait_for_fences(&fences, true, u64::MAX) {
                    Ok(()) => break,
                    Err(vk::Result::ERROR_DEVICE_LOST) => return Err(self.context.lose()),
                    // The driver had no memory to wait with.
                    Err(_) => std::thread::sleep(Duration::from_millis(1)),
                }
            }
            if device.reset_fences(&fences).is_err() {
                let free = device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(Context::error)?;
                device.destroy_fence(std::mem::replace(&mut self.free, free), None);
            }
        }
        Ok(())
    }

    /// Destroys the swapchain's images and gives the swapchain, which has to
    /// be destroyed after its successor was made.
    fn retire(&mut self) -> vk::SwapchainKHR {
        self.made = None;
        self.release();
        // Only for what has to do with the window: other work may take long, and
        // whoever submits some would wait, too.
        for index in 0..self.images.len() {
            self.images[index].uses.drain(..).for_each(|usage| usage.wait());
            self.settle(index);
        }
        for image in self.images.drain(..) {
            // SAFETY: neither the device nor the window system uses them.
            unsafe {
                self.context.device.destroy_semaphore(image.drawn, None);
                self.context.device.destroy_fence(image.shown, None);
            }
        }
        std::mem::replace(&mut self.swapchain, vk::SwapchainKHR::null())
    }

    /// Gives back an image that cannot be shown, which is only possible with
    /// the whole swapchain. The next `acquire` asks for another one.
    fn give_up(&mut self) {
        let old = self.retire();
        // SAFETY: no work uses its images, and nothing else uses it.
        unsafe { self.swapchains.destroy_swapchain(old, None) };
    }
}

impl Drop for VulkanSurface {
    fn drop(&mut self) {
        self.give_up();
        // SAFETY: the swapchain is gone, and nothing else uses these.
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
        if extent != (vk::Extent2D { width, height }) {
            self.made = None;
            return Ok(());
        }
        if self.made == Some((width, height, vsync)) && !self.stale {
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
                    .image_format(VulkanTexture::format_of(self.format))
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
                let (shown, uses) = (vk::Fence::null(), Vec::new());
                self.images.push(Image { image, drawn, uses, shown, shown_by: None });
                if let Some(image) = self.images.last_mut()
                    && self.context.abilities.tells_shown
                {
                    let info = vk::FenceCreateInfo::default();
                    image.shown = self.context.device.create_fence(&info, None).map_err(Context::error)?;
                }
            }
        }
        self.made = Some((width, height, vsync));
        self.stale = false;
        Ok(())
    }

    fn acquire(&mut self) -> Result<Option<Arc<dyn TextureObject>>> {
        if self.made.is_none() {
            return Ok(None);
        }
        if let Some((_, texture)) = &self.current {
            return Ok(Some(texture.clone()));
        }
        let patience = Self::PATIENCE.as_nanos() as u64;
        // SAFETY: the fence is not in use: it was waited for.
        let index = unsafe {
            let acquired =
                self.swapchains.acquire_next_image(self.swapchain, patience, vk::Semaphore::null(), self.free);
            match acquired {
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
            }
        };
        if let Err(error) = self.wait_for_free() {
            // The image was taken, and nobody can draw to it.
            self.give_up();
            return Err(error);
        }
        let image = self.images.get(index as usize).ok_or_else(|| Context::failed("an unknown swapchain image"))?;
        let home = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        let texture = Arc::new(VulkanTexture::of_image(&self.context, image.image, false, self.format, home));
        self.current = Some((index, texture.clone()));
        Ok(Some(texture))
    }

    fn present(&mut self, queue: &dyn QueueObject) -> Result<()> {
        let Some(queue) = queue.as_any().downcast_ref::<VulkanQueue>() else {
            return Err(Context::failed("a queue of another backend"));
        };
        if !Arc::ptr_eq(queue.context(), &self.context) {
            return Err(Context::failed("a queue of another device"));
        }
        // Before the image is handed over: others may still have the texture.
        let Some((index, texture)) = self.close() else { return Ok(()) };
        let finished = queue.finish_frame(&texture);
        self.images[index as usize].note(&texture);
        // The image was free, so the window system is long done with its semaphore. Only a
        // fence has to be made ready again; without one nobody waits here.
        if self.images[index as usize].shown != vk::Fence::null() {
            self.settle(index as usize);
        }
        let drawn = [self.images[index as usize].drawn];
        if let Err(error) = finished.and_then(|()| queue.signal(drawn[0])) {
            self.give_up();
            return Err(error);
        }
        let image = &mut self.images[index as usize];
        let (swapchains, indices, fences) = ([self.swapchain], [index], [image.shown]);
        let mut told = vk::SwapchainPresentFenceInfoEXT::default().fences(&fences);
        let mut info =
            vk::PresentInfoKHR::default().wait_semaphores(&drawn).swapchains(&swapchains).image_indices(&indices);
        if self.context.abilities.tells_shown {
            info = info.push_next(&mut told);
        }
        image.shown_by = Some(queue.queue().clone());
        let queue = Lock::get(queue.queue());
        // SAFETY: the queue is locked; the structures live until after the
        // call; the fence is not in use.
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

/// Pictures for a window that is not there, on every device that can do that. The validation
/// layers look on.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::vulkan::VulkanBackend;
    use crate::prelude::*;
    use crate::{DeviceOptions, Fence, Surface};

    struct Windowless;

    impl Windowless {
        const SIZE: [u32; 2] = [64, 32];

        fn surface(device: &Device) -> Option<Surface> {
            let backend = device.backend().as_any().downcast_ref::<VulkanBackend>()?;
            let context = &backend.context;
            let is_there = context.instance.has(ash::ext::headless_surface::NAME) && context.abilities.can_present();
            is_there.then(|| {
                let (entry, instance) = (&context.instance.entry, &context.instance.instance);
                let functions = ash::ext::headless_surface::Instance::new(entry, instance);
                // SAFETY: the extension is there, and there is no window that could go.
                let object = unsafe {
                    let info = vk::HeadlessSurfaceCreateInfoEXT::default();
                    VulkanSurface::of(context, functions.create_headless_surface(&info, None).unwrap()).unwrap()
                };
                let [width, height] = Self::SIZE;
                Surface::with_object(device, device.clone(), Box::new(object), Box::new(()), width, height).unwrap()
            })
        }

        fn each(test: impl Fn(&Device, Surface)) {
            for info in Device::list_of(BackendKind::Vulkan) {
                let device = Device::open(&info, DeviceOptions { validation: true, ..Default::default() }).unwrap();
                if let Some(surface) = Self::surface(&device) {
                    test(&device, surface);
                    device.wait().unwrap();
                }
            }
        }

        /// Clears the texture, or a part of it with what is kept around.
        fn clear(queue: Commands, texture: &Texture, load: Load<[f32; 4]>) -> Commands {
            let mut commands = queue;
            commands.render(&Targets::new(texture, load), |_| Ok(())).unwrap();
            commands
        }

        const WHITE: Load<[f32; 4]> = Load::Clear([1.0; 4]);
        const BLACK: Load<[f32; 4]> = Load::Clear([0.0, 0.0, 0.0, 1.0]);
    }

    /// What one submission drew is there for the next one, and frames can follow each other.
    #[test]
    fn frames_are_drawn_by_any_number_of_submissions() {
        Windowless::each(|device, mut surface| {
            for number in 0..12 {
                let frame = surface.frame().unwrap().unwrap();
                let color = if number % 2 == 0 { Windowless::WHITE } else { Windowless::BLACK };
                Windowless::clear(device.commands(), &frame.texture, color).submit().unwrap();
                for _ in 0..number % 3 {
                    Windowless::clear(device.commands(), &frame.texture, Load::Keep).submit().unwrap();
                }
                let expected = if number % 2 == 0 { [255; 4] } else { [0, 0, 0, 255] };
                let texels = frame.texture.read(0).unwrap();
                assert!(texels.as_chunks::<4>().0.iter().all(|texel| *texel == expected), "frame {number}");
                surface.present(frame).unwrap();
            }
        });
    }

    #[test]
    fn frames_without_a_picture_can_be_shown() {
        Windowless::each(|_, mut surface| {
            for _ in 0..6 {
                let frame = surface.frame().unwrap().unwrap();
                surface.present(frame).unwrap();
            }
        });
    }

    /// Other queues draw to a frame and read it, and need not be done when it is shown.
    #[test]
    fn frames_can_go_from_queue_to_queue() {
        Windowless::each(|device, mut surface| {
            let others = [crate::QueueKind::General, crate::QueueKind::Compute, crate::QueueKind::Copy];
            let others = others.map(|kind| device.queue(kind).unwrap());
            let bytes = (Windowless::SIZE[0] * Windowless::SIZE[1] * 4) as usize;
            let texels = vec![255u8; bytes];
            for number in 0..12 {
                let frame = surface.frame().unwrap().unwrap();
                let other = &others[number % others.len()];
                let copy = device.buffer::<u8>(bytes).unwrap();
                // Whoever is first gives the image its layout.
                let after = |commands: &mut Commands, fence: Option<&Fence>| {
                    if let Some(fence) = fence {
                        commands.wait_for(fence);
                    }
                };
                let draw = |fence: Option<&Fence>| {
                    let mut commands = device.commands();
                    after(&mut commands, fence);
                    Windowless::clear(commands, &frame.texture, Windowless::WHITE).submit().unwrap()
                };
                let write = |fence: Option<&Fence>| {
                    let mut commands = other.commands();
                    after(&mut commands, fence);
                    commands.write_texture(&frame.texture, 0, &texels).unwrap();
                    commands.submit().unwrap()
                };
                let last = if number < 6 { write(Some(&draw(None))) } else { draw(Some(&write(None))) };
                let mut commands = other.commands();
                commands.wait_for(&last);
                commands.copy_texture_to_buffer(&frame.texture, 0, &copy).unwrap();
                let copied = commands.submit().unwrap();
                surface.present(frame).unwrap();
                copied.wait().unwrap();
                assert_eq!(copy.read().unwrap(), texels, "frame {number}");
            }
        });
    }

    /// The image of a frame may be destroyed while a list of commands still names it.
    #[test]
    fn lists_with_a_frame_that_is_gone_are_refused() {
        Windowless::each(|device, mut surface| {
            let [width, height] = Windowless::SIZE;
            let mut lists = Vec::new();
            for number in 0..4 {
                let frame = surface.frame().unwrap().unwrap();
                lists.push(Windowless::clear(device.commands(), &frame.texture, Windowless::WHITE));
                if number % 2 == 0 {
                    surface.present(frame).unwrap();
                }
                surface.resize(width + number, height).unwrap();
            }
            let frame = surface.frame().unwrap().unwrap();
            lists.push(Windowless::clear(device.commands(), &frame.texture, Windowless::WHITE));
            drop((frame, surface));
            for list in lists {
                assert!(matches!(list.submit(), Err(Error::Invalid(_))));
            }
            let values = device.buffer_from(&[7u32; 4]).unwrap();
            assert_eq!(values.read().unwrap(), [7; 4]);
        });
    }
}
