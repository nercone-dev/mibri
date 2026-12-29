//! A window's swapchain.
//!
//! An image goes around. `acquire` takes it from the window system, and waits until it is free. The program gets it as a
//! texture. `present` takes it away from whoever still has the texture (`close`), and gives it back to the window system
//! after the work that uses it. The swapchain is replaced as a whole (`retire`), when nobody needs its images any more.

mod image;
#[cfg(test)]
mod tests;
mod window;

use super::context::Context;
use super::queue::VulkanQueue;
use super::texture::VulkanTexture;
use crate::TextureFormat;
use crate::backend::{QueueObject, SurfaceObject, TextureObject};
use crate::device::QueueKind;
use crate::error::{Error, Result};
use crate::system::Lock;
use ash::prelude::VkResult;
use ash::vk;
use image::Image;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError};
use std::time::{Duration, Instant};
use window::Window;

/// What the images of a window are made for.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Configuration {
    width: u32,
    height: u32,
    vsync: bool,
}

/// A window's swapchain.
pub(super) struct VulkanSurface {
    context: Arc<Context>,
    functions: ash::khr::surface::Instance,
    swapchains: ash::khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    format: TextureFormat,
    swapchain: vk::SwapchainKHR,
    images: Vec<Image>,
    /// Signalled when the acquired image can be drawn to.
    acquired: vk::Fence,
    current: Option<(u32, Arc<VulkanTexture>)>,
    /// That of the images, while they can be used.
    configuration: Option<Configuration>,
    /// Whether others would suit the window better. They are made when the
    /// program asks for any, not by themselves: some systems always say so.
    stale: bool,
}

impl VulkanSurface {
    /// How long the window system may take. Some have no images for windows that
    /// nobody sees.
    const PATIENCE: Duration = Duration::from_secs(1);
    const COLOR_SPACE: vk::ColorSpaceKHR = vk::ColorSpaceKHR::SRGB_NONLINEAR;

    /// # Safety
    ///
    /// Display and window must be valid.
    pub unsafe fn new(context: &Arc<Context>, display: RawDisplayHandle, window: RawWindowHandle) -> Result<Self> {
        if !context.abilities.can_present() {
            return Err(Error::Unavailable("the Vulkan device cannot draw to windows".to_owned()));
        }
        // SAFETY: the caller gives valid handles, and the window stays.
        unsafe { Self::of(context, Window { display, window }.surface(&context.instance)?) }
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
            swapchain: vk::SwapchainKHR::null(),
            images: Vec::new(),
            acquired: vk::Fence::null(),
            current: None,
            configuration: None,
            stale: false,
        };
        let family = context.families.index(QueueKind::General);
        // SAFETY: surface and device are valid.
        unsafe {
            let shows = this.functions.get_physical_device_surface_support(context.physical, family, surface);
            if !shows.map_err(Context::error)? {
                return Err(Error::Unavailable("the Vulkan device cannot draw to this window".to_owned()));
            }
            let formats = this.functions.get_physical_device_surface_formats(context.physical, surface);
            let formats = formats.map_err(Context::error)?;
            this.format = Self::choose_format(&formats)
                .ok_or_else(|| Error::Unavailable("the window takes no sRGB images".to_owned()))?;
            this.acquired = Self::fence(&context.device).map_err(Context::error)?;
        }
        Ok(this)
    }

    /// The first format that the window takes, of those that Mibri draws to windows in.
    fn choose_format(offered: &[vk::SurfaceFormatKHR]) -> Option<TextureFormat> {
        [TextureFormat::BGRA8UnormSRGB, TextureFormat::RGBA8UnormSRGB].into_iter().find(|format| {
            let format = VulkanTexture::format_of(*format);
            offered.iter().any(|f| f.format == format && f.color_space == Self::COLOR_SPACE)
        })
    }

    fn fence(device: &ash::Device) -> VkResult<vk::Fence> {
        // SAFETY: the structure lives until after the call.
        unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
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

    /// Waits until the image that was acquired is free, and makes the fence
    /// ready for the next one.
    fn wait_until_acquired(&mut self) -> Result<()> {
        let (device, fences) = (&self.context.device, [self.acquired]);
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
                let fence = Self::fence(device).map_err(Context::error)?;
                device.destroy_fence(std::mem::replace(&mut self.acquired, fence), None);
            }
        }
        Ok(())
    }

    /// Destroys the swapchain's images and gives the swapchain, which has to
    /// be destroyed after its successor was made.
    fn retire(&mut self) -> vk::SwapchainKHR {
        self.configuration = None;
        self.release();
        let device = &self.context.device;
        // Only for what has to do with the window: other work may take long, and
        // whoever submits some would wait, too.
        self.images.iter_mut().for_each(Image::wait_until_unused);
        // (From here on it is the window system that may take so long, for all of them.)
        let deadline = Instant::now() + Self::PATIENCE;
        self.images.iter_mut().for_each(|image| image.wait_until_shown(&self.context, deadline));
        for image in self.images.drain(..) {
            // SAFETY: neither the device nor the window system uses them.
            unsafe { image.destroy(device) };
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

    /// Makes a swapchain in place of an old one.
    ///
    /// # Safety
    ///
    /// Nothing uses the old one any more.
    unsafe fn make_swapchain(
        &self,
        limits: &vk::SurfaceCapabilitiesKHR,
        wanted: Configuration,
        old: vk::SwapchainKHR,
    ) -> VkResult<vk::SwapchainKHR> {
        let Configuration { width, height, vsync } = wanted;
        let physical = self.context.physical;
        // SAFETY: the surface is valid.
        let modes = unsafe { self.functions.get_physical_device_surface_present_modes(physical, self.surface) }?;
        let fast = [vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE];
        let fast = fast.into_iter().find(|mode| !vsync && modes.contains(mode));
        // Frames can be read, and frames of other devices are copied.
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        if !limits.supported_usage_flags.contains(usage) {
            return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
        }
        let ceiling = if limits.max_image_count == 0 { u32::MAX } else { limits.max_image_count };
        let identity = vk::SurfaceTransformFlagsKHR::IDENTITY;
        let upright = limits.supported_transforms.contains(identity);
        let alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::INHERIT,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        ];
        let alpha = alpha.into_iter().find(|a| limits.supported_composite_alpha.contains(*a));
        let (sharing, families) = self.context.families.sharing();
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count((limits.min_image_count + 1).min(ceiling))
            .image_format(VulkanTexture::format_of(self.format))
            .image_color_space(Self::COLOR_SPACE)
            .image_extent(vk::Extent2D { width, height })
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(sharing)
            .queue_family_indices(families)
            .pre_transform(if upright { identity } else { limits.current_transform })
            .composite_alpha(alpha.unwrap_or(vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED))
            .present_mode(fast.unwrap_or(vk::PresentModeKHR::FIFO))
            .clipped(true)
            .old_swapchain(old);
        // SAFETY: the structures live until after the call, and the caller vouches for the old one.
        unsafe { self.swapchains.create_swapchain(&info, None) }
    }

    /// Gets the images of a new swapchain.
    fn fill(&mut self) -> Result<()> {
        let device = &self.context.device;
        // SAFETY: the swapchain is valid.
        let images = unsafe { self.swapchains.get_swapchain_images(self.swapchain) }.map_err(Context::error)?;
        for image in images {
            // In the list at once, so that it is cleaned up if there is no fence.
            let image = self.images.push_mut(Image::new(device, image)?);
            if self.context.abilities.tells_shown {
                image.shown = Self::fence(device).map_err(Context::error)?;
            }
        }
        Ok(())
    }
}

impl Drop for VulkanSurface {
    fn drop(&mut self) {
        self.give_up();
        // SAFETY: the swapchain is gone, and nothing else uses these.
        unsafe {
            self.context.device.destroy_fence(self.acquired, None);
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
        let is_allowed = width == width.clamp(least.width, most.width.max(least.width))
            && height == height.clamp(least.height, most.height.max(least.height));
        if !is_allowed {
            self.configuration = None;
            return Ok(());
        }
        let wanted = Configuration { width, height, vsync };
        if self.configuration == Some(wanted) && !self.stale {
            return Ok(());
        }
        let old = self.retire();
        // SAFETY: the old swapchain is not used any more.
        unsafe {
            let made = self.make_swapchain(&limits, wanted, old);
            self.swapchains.destroy_swapchain(old, None);
            self.swapchain = made.map_err(Context::error)?;
        }
        self.fill()?;
        self.configuration = Some(wanted);
        self.stale = false;
        Ok(())
    }

    fn acquire(&mut self) -> Result<Option<Arc<dyn TextureObject>>> {
        if self.configuration.is_none() {
            return Ok(None);
        }
        if let Some((_, texture)) = &self.current {
            return Ok(Some(texture.clone()));
        }
        let patience = Self::PATIENCE.as_nanos() as u64;
        // SAFETY: the fence is not in use: it was waited for.
        let index = unsafe {
            let acquired =
                self.swapchains.acquire_next_image(self.swapchain, patience, vk::Semaphore::null(), self.acquired);
            match acquired {
                Ok((index, is_suboptimal)) => {
                    self.stale |= is_suboptimal;
                    index
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.configuration = None;
                    return Ok(None);
                }
                Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => return Err(Error::Timeout),
                Err(error) => return Err(Context::error(error)),
            }
        };
        if let Err(error) = self.wait_until_acquired() {
            // The image was taken, and nobody can draw to it.
            self.give_up();
            return Err(error);
        }
        let image = self.images.get(index as usize).ok_or_else(|| Context::failed("an unknown swapchain image"))?;
        let layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        let texture = Arc::new(VulkanTexture::of_image(&self.context, image.image, false, self.format, layout));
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
        let image = &mut self.images[index as usize];
        image.note(&texture);
        // The image was free, so the window system is long done with its semaphore. Only a
        // fence has to be made ready again; without one nobody waits here.
        if image.shown != vk::Fence::null() {
            image.wait_until_shown(&self.context, Instant::now() + Self::PATIENCE);
        }
        let drawn = [image.drawn];
        if let Err(error) = finished.and_then(|()| queue.signal(drawn[0])) {
            self.give_up();
            return Err(error);
        }
        image.shown_by = Some(queue.queue().clone());
        let (swapchains, indices, fences) = ([self.swapchain], [index], [image.shown]);
        let mut told = vk::SwapchainPresentFenceInfoEXT::default().fences(&fences);
        let mut info =
            vk::PresentInfoKHR::default().wait_semaphores(&drawn).swapchains(&swapchains).image_indices(&indices);
        if self.context.abilities.tells_shown {
            info = info.push_next(&mut told);
        }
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
                if Image::is_short_of_memory(error) {
                    // Only then was nothing given to the window system.
                    self.images[index as usize].wait_until_drawn(&self.context);
                }
                self.give_up();
                Err(Context::error(error))
            }
        }
    }
}
