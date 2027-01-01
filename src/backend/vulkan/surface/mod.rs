#[cfg(test)]
mod tests;

use super::VulkanMemory;
use super::api::{self, Code, Constant, StructureType};
use super::context::{Context, Instance};
use super::queue::{Queue, Semaphore};
use crate::backend::{BufferArgument, Presenter};
use crate::device::{PixelOrder, Screen, Window};
use crate::error::{Error, Result};
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::Arc;

/// The images that go around between the device and a window.
#[derive(Debug)]
struct Swapchain {
    context: Arc<Context>,
    queue: Arc<Queue>,
    functions: api::SwapchainFunctions,
    handle: api::Swapchain,
    /// Each with what the window waits for before it shows the image. One for each:
    /// that the window gives an image back is the only sign that it does not wait
    /// for the semaphore any more.
    images: Vec<(api::Image, Arc<Semaphore>)>,
    size: [u32; 2],
    transform: api::Flags,
    /// Whether the driver asks for another one.
    stale: bool,
    /// Whether this one was made because the driver asked for it, while the window
    /// stayed as it was. If it then calls this one suboptimal, too, that is passed
    /// over: some never find another, such as Android's while the screen is turned.
    renewed: bool,
}

impl Swapchain {
    /// Pictures are copied to the images. (The tests look at what is in them.)
    const USAGE: api::Flags = match cfg!(test) {
        true => Constant::IMAGE_USAGE_TRANSFER_DST | Constant::IMAGE_USAGE_TRANSFER_SRC,
        false => Constant::IMAGE_USAGE_TRANSFER_DST,
    };

    /// How long the window may take to give an image back, in nanoseconds. Some
    /// give none while nobody sees them.
    const PATIENCE: u64 = 1_000_000_000;

    /// Finds the images of a new swapchain.
    fn fill(&mut self) -> Result<()> {
        // SAFETY: `list` gives the places that the function writes to.
        let images = Code::list("vkGetSwapchainImagesKHR", 0, |count, place| unsafe {
            (self.functions.get_swapchain_images)(self.context.device, self.handle, count, place)
        })?;
        for image in images {
            self.images.push((image, Arc::new(Semaphore::new(&self.context)?)));
        }
        Ok(())
    }

    /// The number of an image that the window does not need. The device can use it
    /// once `acquired` is signalled. `None`, and no signal, if the window gives none.
    fn acquire(&mut self, acquired: &Semaphore) -> Result<Option<u32>> {
        let mut index = 0;
        // SAFETY: `&mut` keeps others from the swapchain, and the caller has a
        // semaphore that nothing signals or waits for.
        let code = unsafe {
            let (device, next) = (self.context.device, self.functions.acquire_next_image);
            next(device, self.handle, Self::PATIENCE, acquired.handle, 0, &mut index)
        };
        self.stale |= self.asks(code);
        match code {
            Code::SUCCESS | Code::SUBOPTIMAL => Ok(Some(index)),
            Code::ERROR_OUT_OF_DATE | Code::TIMEOUT | Code::NOT_READY => Ok(None),
            code => Err(code.error("vkAcquireNextImageKHR")),
        }
    }

    /// Whether the driver asks for another swapchain with this answer.
    fn asks(&self, code: Code) -> bool {
        code == Code::ERROR_OUT_OF_DATE || (code == Code::SUBOPTIMAL && !self.renewed)
    }

    /// Turns an image from one layout into another: after copies before this, and
    /// before the stage `next`. `access` says what is written before and used after.
    fn turn(
        &self,
        commands: api::CommandBuffer,
        image: api::Image,
        layouts: [u32; 2],
        access: [api::Flags; 2],
        next: api::Flags,
    ) {
        let barrier = api::ImageMemoryBarrier {
            structure: StructureType::IMAGE_MEMORY_BARRIER,
            next: null(),
            src_access_mask: access[0],
            dst_access_mask: access[1],
            old_layout: layouts[0],
            new_layout: layouts[1],
            src_queue_family_index: Constant::QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: Constant::QUEUE_FAMILY_IGNORED,
            image,
            aspect_mask: Constant::IMAGE_ASPECT_COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let copies = Constant::PIPELINE_STAGE_TRANSFER;
        // SAFETY: the command buffer is being recorded, the image is one that the
        // window gave, and the barrier lives until the call returns.
        unsafe {
            let turn = self.context.functions.cmd_pipeline_barrier;
            turn(commands, copies, next, 0, 0, null(), 0, null(), 1, &barrier);
        }
    }

    /// Writes the copy of a picture to an image, which is ready for the window then.
    fn record(&self, commands: api::CommandBuffer, image: api::Image, source: api::Buffer, offset: u64) {
        let target = Constant::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        let write = Constant::ACCESS_TRANSFER_WRITE;
        let region = self.region(offset);
        // Batches wait for images where they copy, so this does, too: the layout
        // must not change before the window is done with the image.
        let layouts = [Constant::IMAGE_LAYOUT_UNDEFINED, target];
        self.turn(commands, image, layouts, [0, write], Constant::PIPELINE_STAGE_TRANSFER);
        // SAFETY: the command buffer is being recorded, the image has this layout
        // now, and the caller has a picture of its size in the buffer.
        unsafe { (self.context.functions.cmd_copy_buffer_to_image)(commands, source, image, target, 1, &region) };
        // (The semaphore of the image lets the window see the copy.)
        let layouts = [target, Constant::IMAGE_LAYOUT_PRESENT_SRC];
        self.turn(commands, image, layouts, [write, 0], Constant::PIPELINE_STAGE_BOTTOM_OF_PIPE);
    }

    /// An image, and the rows of a buffer that follow each other from `offset` on.
    fn region(&self, offset: u64) -> api::BufferImageCopy {
        api::BufferImageCopy {
            buffer_offset: offset,
            buffer_row_length: 0,
            buffer_image_height: 0,
            aspect_mask: Constant::IMAGE_ASPECT_COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
            image_offset: [0; 3],
            image_extent: [self.size[0], self.size[1], 1],
        }
    }

    /// Gives an image to the window, which shows it after `drawn` is signalled. The
    /// caller holds the lock of the queue.
    fn present(&self, queue: api::Queue, index: u32, drawn: &Semaphore) -> Code {
        let info = api::PresentInfo {
            structure: StructureType::PRESENT_INFO,
            next: null(),
            wait_semaphore_count: 1,
            wait_semaphores: &drawn.handle,
            swapchain_count: 1,
            swapchains: &self.handle,
            image_indices: &index,
            results: null_mut(),
        };
        // SAFETY: the queue is locked, the structures live until the call returns,
        // the image was acquired, and work that signals the semaphore was started.
        unsafe { (self.functions.queue_present)(queue, &info) }
    }
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        // Work may still write to the images, and the window may still wait for
        // their semaphores. Vulkan counts both among what an idle queue is done with.
        self.queue.idle();
        // SAFETY: as above, and nobody else has the swapchain.
        unsafe { (self.functions.destroy_swapchain)(self.context.device, self.handle, null()) };
    }
}

/// Shows pictures in a window.
#[derive(Debug)]
pub struct VulkanPresenter {
    context: Arc<Context>,
    queue: Arc<Queue>,
    surfaces: api::SurfaceFunctions,
    swapchains: api::SwapchainFunctions,
    surface: api::Surface,
    format: api::SurfaceFormat,
    mode: u32,
    swapchain: Option<Swapchain>,
    /// Signalled when an image can be written. Those that no batch holds any more
    /// are used again.
    acquired: Vec<Arc<Semaphore>>,
}

impl VulkanPresenter {
    /// # Safety
    ///
    /// As [`crate::Surface::new`].
    pub unsafe fn new(context: Arc<Context>, queue: Arc<Queue>, window: Window, vsync: bool) -> Result<Self> {
        let (Some(surfaces), Some(swapchains)) = (context.instance.surfaces().copied(), context.swapchains) else {
            return Err(Error::Unavailable("the driver of Vulkan shows nothing in windows".to_owned()));
        };
        // SAFETY: the caller's promise.
        let surface = unsafe { Self::surface(&context.instance, window) }?;
        // (From here on `drop` destroys the surface, if something fails.)
        let (format, mode) = (api::SurfaceFormat::default(), Constant::PRESENT_MODE_FIFO);
        let acquired = Vec::new();
        let mut presenter =
            Self { context, queue, surfaces, swapchains, surface, format, mode, swapchain: None, acquired };
        presenter.choose(vsync)?;
        Ok(presenter)
    }

    /// Makes a surface of a window.
    ///
    /// # Safety
    ///
    /// As [`crate::Surface::new`].
    unsafe fn surface(instance: &Instance, window: Window) -> Result<api::Surface> {
        let given = |handle: *mut c_void| match handle.is_null() {
            true => Err(Error::Invalid("a handle of the window is null".to_owned())),
            false => Ok(handle),
        };
        let (next, flags) = (null(), 0);
        // SAFETY: each function gets the structure that belongs to it, with the
        // handles that the caller vouches for.
        unsafe {
            match window {
                Window::Wayland { display, surface } => {
                    let structure = StructureType::WAYLAND_SURFACE_CREATE_INFO;
                    let (display, surface) = (given(display)?, given(surface)?);
                    let info = api::WaylandSurfaceCreateInfo { structure, next, flags, display, surface };
                    instance.surface(c"vkCreateWaylandSurfaceKHR", &info)
                }
                Window::Xlib { display, window } => {
                    let structure = StructureType::XLIB_SURFACE_CREATE_INFO;
                    let info = api::XlibSurfaceCreateInfo { structure, next, flags, display: given(display)?, window };
                    instance.surface(c"vkCreateXlibSurfaceKHR", &info)
                }
                Window::Xcb { connection, window } => {
                    let (structure, connection) = (StructureType::XCB_SURFACE_CREATE_INFO, given(connection)?);
                    let info = api::XcbSurfaceCreateInfo { structure, next, flags, connection, window };
                    instance.surface(c"vkCreateXcbSurfaceKHR", &info)
                }
                Window::Win32 { instance: module, window } => {
                    let (structure, window) = (StructureType::WIN32_SURFACE_CREATE_INFO, given(window)?);
                    let info = api::Win32SurfaceCreateInfo { structure, next, flags, instance: module, window };
                    instance.surface(c"vkCreateWin32SurfaceKHR", &info)
                }
                Window::Android { window } => {
                    let (structure, window) = (StructureType::ANDROID_SURFACE_CREATE_INFO, given(window)?);
                    let info = api::AndroidSurfaceCreateInfo { structure, next, flags, window };
                    instance.surface(c"vkCreateAndroidSurfaceKHR", &info)
                }
                Window::Headless => {
                    let structure = StructureType::HEADLESS_SURFACE_CREATE_INFO;
                    let info = api::HeadlessSurfaceCreateInfo { structure, next, flags };
                    instance.surface(c"vkCreateHeadlessSurfaceEXT", &info)
                }
                other => Err(Error::Unavailable(format!("Vulkan reaches no window such as {other:?}"))),
            }
        }
    }

    /// Checks that the queue of the device reaches the window, and chooses what of
    /// all that the window takes it is given.
    fn choose(&mut self, vsync: bool) -> Result<()> {
        let (device, surface) = (self.context.description.handle, self.surface);
        let mut supported = 0;
        // SAFETY: the device and the surface are of one instance.
        unsafe {
            (self.surfaces.get_physical_device_surface_support)(device, self.context.family, surface, &mut supported)
        }
        .check("vkGetPhysicalDeviceSurfaceSupportKHR")?;
        if supported != Constant::TRUE {
            return Err(Error::Unavailable("the queue of the device cannot show pictures in this window".to_owned()));
        }
        if self.limits()?.supported_usage_flags & Swapchain::USAGE != Swapchain::USAGE {
            return Err(Error::Unavailable("nothing can be copied to this window".to_owned()));
        }

        // SAFETY: `list` gives the places that the function writes to; the rest is
        // as above.
        let formats = Code::list("vkGetPhysicalDeviceSurfaceFormatsKHR", self.format, |count, place| unsafe {
            (self.surfaces.get_physical_device_surface_formats)(device, surface, count, place)
        })?;
        let wanted = [Constant::FORMAT_R8G8B8A8_UNORM, Constant::FORMAT_B8G8R8A8_UNORM];
        let wanted =
            wanted.map(|format| api::SurfaceFormat { format, color_space: Constant::COLOR_SPACE_SRGB_NONLINEAR });
        self.format = wanted
            .into_iter()
            .find(|format| formats.contains(format))
            .ok_or_else(|| Error::Unavailable("the window takes no pixels of four bytes".to_owned()))?;

        // SAFETY: as above.
        let modes = Code::list("vkGetPhysicalDeviceSurfacePresentModesKHR", 0, |count, place| unsafe {
            (self.surfaces.get_physical_device_surface_present_modes)(device, surface, count, place)
        })?;
        // (Every window has FIFO, which keeps to the pace of the screen.)
        let free = [Constant::PRESENT_MODE_MAILBOX, Constant::PRESENT_MODE_IMMEDIATE];
        let free = free.into_iter().find(|mode| !vsync && modes.contains(mode));
        self.mode = free.unwrap_or(Constant::PRESENT_MODE_FIFO);
        Ok(())
    }

    /// What the window takes at the moment.
    fn limits(&self) -> Result<api::SurfaceCapabilities> {
        let mut limits = api::SurfaceCapabilities::default();
        // SAFETY: the device and the surface are of one instance, and the function
        // fills the structure.
        unsafe {
            let ask = self.surfaces.get_physical_device_surface_capabilities;
            ask(self.context.description.handle, self.surface, &mut limits)
        }
        .check("vkGetPhysicalDeviceSurfaceCapabilitiesKHR")?;
        Ok(limits)
    }

    /// Makes a swapchain in place of the one that there is.
    fn renew(&mut self, limits: &api::SurfaceCapabilities, size: [u32; 2], transform: api::Flags) -> Result<()> {
        // One more than the window keeps, so that there is one to draw to. (Zero
        // stands for no limit.)
        let most = if limits.max_image_count == 0 { u32::MAX } else { limits.max_image_count };
        let alpha = [
            Constant::COMPOSITE_ALPHA_OPAQUE,
            Constant::COMPOSITE_ALPHA_INHERIT,
            Constant::COMPOSITE_ALPHA_PRE_MULTIPLIED,
            Constant::COMPOSITE_ALPHA_POST_MULTIPLIED,
        ];
        let alpha = alpha.into_iter().find(|alpha| limits.supported_composite_alpha & alpha != 0);
        let old = self.swapchain.take();
        let info = api::SwapchainCreateInfo {
            structure: StructureType::SWAPCHAIN_CREATE_INFO,
            next: null(),
            flags: 0,
            surface: self.surface,
            min_image_count: limits.min_image_count.saturating_add(1).min(most),
            image_format: self.format.format,
            image_color_space: self.format.color_space,
            image_extent: size,
            image_array_layers: 1,
            image_usage: Swapchain::USAGE,
            image_sharing_mode: Constant::SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            queue_family_indices: null(),
            pre_transform: transform,
            composite_alpha: alpha.unwrap_or(Constant::COMPOSITE_ALPHA_OPAQUE),
            present_mode: self.mode,
            clipped: Constant::TRUE,
            old_swapchain: old.as_ref().map_or(0, |old| old.handle),
        };
        let mut handle = 0;
        // SAFETY: the structure lives until the call returns, and asks for what the
        // window said that it takes. `&mut` keeps others from the surface and from
        // the old swapchain, which is of the same surface.
        let code = unsafe { (self.swapchains.create_swapchain)(self.context.device, &info, null(), &mut handle) };
        let renewed = old.as_ref().is_some_and(|old| old.size == size && old.transform == transform);
        // (The old one is of no use any more, even if there is no new one.)
        drop(old);
        code.check("vkCreateSwapchainKHR")?;
        let swapchain = self.swapchain.insert(Swapchain {
            context: self.context.clone(),
            queue: self.queue.clone(),
            functions: self.swapchains,
            handle,
            images: Vec::new(),
            size,
            transform,
            stale: false,
            renewed,
        });
        let filled = swapchain.fill();
        if filled.is_err() {
            self.swapchain = None;
        }
        filled
    }

    /// A semaphore that nothing signals or waits for.
    fn semaphore(&mut self) -> Result<Arc<Semaphore>> {
        match self.acquired.iter_mut().position(|semaphore| Arc::get_mut(semaphore).is_some()) {
            Some(unused) => Ok(self.acquired.swap_remove(unused)),
            None => Ok(Arc::new(Semaphore::new(&self.context)?)),
        }
    }

    /// The number of an image for a picture of `size`, or `None` if it cannot be
    /// shown now.
    fn acquire(&mut self, acquired: &Semaphore, size: [u32; 2]) -> Result<Option<u32>> {
        match self.swapchain.as_mut().filter(|swapchain| swapchain.size == size) {
            Some(swapchain) => swapchain.acquire(acquired),
            None => Ok(None),
        }
    }
}

impl Presenter for VulkanPresenter {
    fn prepare(&mut self, size: [u32; 2]) -> Result<Screen> {
        let limits = self.limits()?;
        let size = match limits.current_extent {
            // The window has no size of its own, and takes that of its pictures.
            [u32::MAX, u32::MAX] => std::array::from_fn(|axis| {
                size[axis].max(limits.min_image_extent[axis]).min(limits.max_image_extent[axis])
            }),
            extent => extent,
        };
        // The system turns pictures where it has to, if it can.
        let transform = match limits.supported_transforms & Constant::SURFACE_TRANSFORM_IDENTITY {
            0 => limits.current_transform,
            identity => identity,
        };
        let fits =
            |swapchain: &Swapchain| swapchain.size == size && swapchain.transform == transform && !swapchain.stale;
        if !size.contains(&0) && !self.swapchain.as_ref().is_some_and(fits) {
            self.renew(&limits, size, transform)?;
        }
        let order = match self.format.format {
            Constant::FORMAT_R8G8B8A8_UNORM => PixelOrder::RGBA,
            _ => PixelOrder::BGRA,
        };
        Ok(Screen { size, order })
    }

    unsafe fn show(&mut self, pixels: BufferArgument, size: [u32; 2]) -> Result<()> {
        let source = VulkanMemory::of(&pixels, &self.queue)?.clone();
        let acquired = self.semaphore()?;
        let mut index = self.acquire(&acquired, size)?;
        if index.is_none() && self.swapchain.as_ref().is_some_and(|swapchain| swapchain.stale) {
            // The window has changed since `prepare`. If the picture does not fit any
            // more, it is left out: the program hears of the new size, too.
            self.prepare(size)?;
            index = self.acquire(&acquired, size)?;
        }
        let (Some(index), Some(swapchain)) = (index, &mut self.swapchain) else {
            self.acquired.push(acquired);
            return Ok(());
        };
        let (image, drawn) = &swapchain.images[index as usize];
        let (buffer, offset) = (source.buffer, source.offset + pixels.offset);
        let shown = self.queue.frame(
            source,
            [acquired.clone(), drawn.clone()],
            |commands| swapchain.record(commands, *image, buffer, offset),
            |queue| swapchain.present(queue, index, drawn),
        );
        let shown = shown.and_then(|code| match code {
            Code::SUCCESS | Code::SUBOPTIMAL | Code::ERROR_OUT_OF_DATE => Ok(code),
            code => Err(code.error("vkQueuePresentKHR")),
        });
        match shown {
            Ok(code) => {
                swapchain.stale |= swapchain.asks(code);
                self.acquired.push(acquired);
                Ok(())
            }
            Err(error) => {
                // The image did not go back to the window, which is only possible
                // with the whole swapchain. (`acquired` may be signalled, and is not
                // used again.)
                self.swapchain = None;
                Err(error)
            }
        }
    }
}

impl Drop for VulkanPresenter {
    fn drop(&mut self) {
        // The swapchain is one of the surface, and lets go of the window's
        // semaphores.
        self.swapchain = None;
        // SAFETY: nothing else uses the surface.
        unsafe { self.context.instance.destroy_surface(self.surface) };
    }
}
