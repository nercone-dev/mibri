//! The images of a swapchain.

use super::VulkanSurface;
use crate::backend::vulkan::context::Context;
use crate::backend::vulkan::texture::VulkanTexture;
use crate::backend::vulkan::timeline::FrameUse;
use crate::error::Result;
use crate::system::Lock;
use ash::vk;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// An image of the swapchain, and who still needs what of it.
pub struct Image {
    pub image: vk::Image,
    /// Signalled when it is ready to be shown.
    pub drawn: vk::Semaphore,
    /// Work that draws to it or reads it.
    uses: Vec<FrameUse>,
    /// Signalled when the window system does not need `drawn` any more. Null
    /// where it does not tell.
    pub shown: vk::Fence,
    /// The queue that showed it, until `shown` was waited for.
    pub shown_by: Option<Arc<Mutex<vk::Queue>>>,
}

impl Image {
    /// Without the fence.
    pub fn new(device: &ash::Device, image: vk::Image) -> Result<Self> {
        // SAFETY: the structure lives until after the call.
        let drawn = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) };
        let (drawn, shown) = (drawn.map_err(Context::error)?, vk::Fence::null());
        Ok(Self { image, drawn, uses: Vec::new(), shown, shown_by: None })
    }

    /// Notes what was done with a frame of this image.
    pub fn note(&mut self, texture: &VulkanTexture) {
        self.uses.retain(|usage| !usage.is_over());
        self.uses.append(&mut Lock::get(&texture.uses));
    }

    /// Waits until no work uses the image any more.
    pub fn wait_until_unused(&mut self) {
        self.uses.drain(..).for_each(|usage| usage.wait());
    }

    /// Waits until the window system does not need the semaphore any more, and makes the fence ready
    /// for the next time.
    pub fn wait_until_shown(&mut self, context: &Context, deadline: Instant) {
        let Some(queue) = self.shown_by.take() else { return };
        if self.shown == vk::Fence::null() {
            return Self::wait_until_idle(context, &queue);
        }
        let (device, fences) = (&context.device, [self.shown]);
        // (With no time left this only asks.)
        let left = deadline.saturating_duration_since(Instant::now()).as_nanos() as u64;
        // SAFETY: the fence was given to the window system and not reset.
        if unsafe { device.wait_for_fences(&fences, true, left) }.is_err() {
            // The queue waits for the fences of what it showed, too.
            Self::wait_until_idle(context, &queue);
        }
        // SAFETY: the fence belongs to this device, and one that is signalled is not in use.
        let is_ready =
            unsafe { device.get_fence_status(self.shown) == Ok(true) && device.reset_fences(&fences).is_ok() };
        if !is_ready {
            // The window system may still signal the old one: some drivers do not wait for it with the queue.
            let new = VulkanSurface::fence(device).unwrap_or_default();
            context.destroy_later(std::mem::replace(&mut self.shown, new));
        }
    }

    /// Instead of the above, if the window system was not given the image after all: then its fence
    /// is never signalled, but work of the queue still signals the semaphore.
    pub fn wait_until_drawn(&mut self, context: &Context) {
        if let Some(queue) = self.shown_by.take() {
            Self::wait_until_idle(context, &queue);
        }
    }

    /// Waits until a queue has done all that it was given.
    fn wait_until_idle(context: &Context, queue: &Mutex<vk::Queue>) {
        let start = Instant::now();
        loop {
            // (The lock is free again before the next line.)
            // SAFETY: the queue is locked.
            let result = unsafe { context.device.queue_wait_idle(*Lock::get(queue)) };
            // Without memory the driver cannot wait, which may pass. After other errors, such as a
            // lost device, there is nothing to wait for.
            if !result.is_err_and(Self::is_short_of_memory) || start.elapsed() > VulkanSurface::PATIENCE {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    pub fn is_short_of_memory(error: vk::Result) -> bool {
        matches!(error, vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
    }

    /// # Safety
    ///
    /// Neither the device nor the window system uses it.
    pub unsafe fn destroy(self, device: &ash::Device) {
        // SAFETY: passed on to the caller. (The image itself belongs to the swapchain.)
        unsafe {
            device.destroy_semaphore(self.drawn, None);
            device.destroy_fence(self.shown, None);
        }
    }
}
