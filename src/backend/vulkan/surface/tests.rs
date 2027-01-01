//! What is in the images that a window is given, and what follows the answers of a
//! driver. Neither can be seen from outside.

use super::super::VulkanBackend;
use super::super::memory::{Allocator, Place};
use super::*;
use crate::backend::Backend;
use crate::device::DeviceOptions;
use crate::system::Library;
use std::cell::RefCell;
use std::collections::HashSet;

/// Functions in place of those of the driver.
struct Answer;

impl Answer {
    fn of_driver<F: Copy>(name: &std::ffi::CStr) -> F {
        let library = Library::open(&["libvulkan.so.1", "libvulkan.so", "vulkan-1.dll"]).expect("there is a device");
        // SAFETY: the loader has the functions of Vulkan by their names, and the
        // tests ask for them with the types of the header. (The backend keeps the
        // library open.)
        unsafe { library.function(name) }.expect("the loader has the function")
    }

    /// The images that this thread gave to windows.
    fn shown<R>(work: impl FnOnce(&mut HashSet<(api::Swapchain, u32)>) -> R) -> R {
        thread_local!(static SHOWN: RefCell<HashSet<(api::Swapchain, u32)>> = RefCell::default());
        SHOWN.with_borrow_mut(work)
    }

    /// What the driver answers. Remembers the image.
    unsafe extern "system" fn present(queue: api::Queue, info: *const api::PresentInfo) -> Code {
        // SAFETY: the presenter gives a structure with one swapchain and image.
        Self::shown(|shown| shown.insert(unsafe { (*(*info).swapchains, *(*info).image_indices) }));
        type Present = unsafe extern "system" fn(api::Queue, *const api::PresentInfo) -> Code;
        // SAFETY: the caller's promise.
        unsafe { Self::of_driver::<Present>(c"vkQueuePresentKHR")(queue, info) }
    }

    unsafe extern "system" fn suboptimal(_: api::Queue, _: *const api::PresentInfo) -> Code {
        Code::SUBOPTIMAL
    }

    unsafe extern "system" fn lost(_: api::Queue, _: *const api::PresentInfo) -> Code {
        Code::ERROR_SURFACE_LOST
    }

    unsafe extern "system" fn out_of_date(
        _: api::Device,
        _: api::Swapchain,
        _: u64,
        _: api::Semaphore,
        _: api::Fence,
        _: *mut u32,
    ) -> Code {
        Code::ERROR_OUT_OF_DATE
    }

    unsafe extern "system" fn timeout(
        _: api::Device,
        _: api::Swapchain,
        _: u64,
        _: api::Semaphore,
        _: api::Fence,
        _: *mut u32,
    ) -> Code {
        Code::TIMEOUT
    }
}

/// A device and its way to a window.
struct Shop {
    backend: VulkanBackend,
    presenter: VulkanPresenter,
}

impl Shop {
    /// Every device that shows pictures, with the validation layer where it is
    /// installed.
    fn all() -> Result<Vec<Self>> {
        let mut shops = Vec::new();
        for info in VulkanBackend::list() {
            let open =
                |validation| VulkanBackend::open(&info, DeviceOptions { validation, ..DeviceOptions::default() });
            let backend = open(true).or_else(|_| open(false))?;
            let (context, queue) = (backend.context.clone(), backend.queue.clone());
            // SAFETY: there is no window.
            let mut presenter = match unsafe { VulkanPresenter::new(context, queue, Window::Headless, true) } {
                Err(Error::Unavailable(_)) => continue,
                presenter => presenter?,
            };
            presenter.swapchains.queue_present = Answer::present;
            shops.push(Self { backend, presenter });
        }
        Ok(shops)
    }

    /// The bytes of the picture of a frame: other ones for each frame, place and
    /// part of a pixel.
    fn picture(frame: u32, size: [u32; 2]) -> Vec<u8> {
        (0..size[0] * size[1] * 4).map(|place| (place.wrapping_mul(2_654_435_761) >> 13) as u8 ^ frame as u8).collect()
    }

    /// Shows a picture as a program would, and draws over it.
    fn show(&mut self, frame: u32, size: [u32; 2]) -> Result<()> {
        assert_eq!(self.presenter.prepare(size)?.size, size);
        let memory = self.backend.allocate(12 + size[0] as u64 * size[1] as u64 * 4)?;
        memory.write(12, &Self::picture(frame, size))?;
        // SAFETY: the picture is written behind the first bytes.
        unsafe { self.presenter.show(BufferArgument { memory: memory.clone(), offset: 12, slot: 0 }, size) }?;
        memory.write(12, &Self::picture(255, size))
    }

    /// The swapchain, which is there after a picture was shown.
    fn swapchain(&mut self) -> &mut Swapchain {
        self.presenter.swapchain.as_mut().expect("a picture was shown")
    }

    /// Takes the next image back from the window, reads it, and shows it again.
    /// `None` if it never held a picture.
    fn look(&mut self) -> Result<Option<Vec<u8>>> {
        type Copy = unsafe extern "system" fn(
            api::CommandBuffer,
            api::Image,
            u32,
            api::Buffer,
            u32,
            *const api::BufferImageCopy,
        );
        let copy = Answer::of_driver::<Copy>(c"vkCmdCopyImageToBuffer");
        let acquired = self.presenter.semaphore()?;
        let context = self.presenter.context.clone();
        let swapchain = self.swapchain();
        let index = swapchain.acquire(&acquired)?.expect("no window holds the images for long");
        let known = Answer::shown(|shown| shown.contains(&(swapchain.handle, index)));
        let (image, drawn) = &swapchain.images[index as usize];
        let bytes = swapchain.size[0] as usize * swapchain.size[1] as usize * 4;
        let target = Arc::new(Arc::new(Allocator::new(context, Place::Host)).allocate(bytes as u64)?);
        let (source, shown) = (Constant::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, Constant::IMAGE_LAYOUT_PRESENT_SRC);
        let before = if known { shown } else { Constant::IMAGE_LAYOUT_UNDEFINED };
        let record = |commands| {
            let read = Constant::ACCESS_TRANSFER_READ;
            swapchain.turn(commands, *image, [before, source], [0, read], Constant::PIPELINE_STAGE_TRANSFER);
            // SAFETY: the image has this layout now, and can be copied from in
            // tests; the target has room for it.
            unsafe { copy(commands, *image, source, target.buffer, 1, &swapchain.region(target.offset)) };
            swapchain.turn(commands, *image, [source, shown], [0, 0], Constant::PIPELINE_STAGE_BOTTOM_OF_PIPE);
        };
        let present = |queue| swapchain.present(queue, index, drawn);
        let code = swapchain.queue.frame(target.clone(), [acquired.clone(), drawn.clone()], record, present)?;
        assert_eq!(code, Code::SUCCESS);
        if !known {
            // What it holds now is still no picture.
            Answer::shown(|shown| shown.remove(&(swapchain.handle, index)));
        }
        swapchain.queue.wait()?;
        self.presenter.acquired.push(acquired);
        // SAFETY: the device is done with the copy, which wrote as many bytes.
        Ok(known.then(|| unsafe { std::slice::from_raw_parts(target.pointer, bytes) }.to_vec()))
    }

    /// Looks until the picture of the frame `last` comes back, among those of
    /// frames before it and nothing else.
    fn find(&mut self, last: u32) -> Result<()> {
        let size = self.swapchain().size;
        for _ in 0..4 * self.swapchain().images.len() {
            let Some(bytes) = self.look()? else { continue };
            match (0..=last).rev().find(|frame| bytes == Self::picture(*frame, size)) {
                Some(frame) if frame == last => return Ok(()),
                Some(_) => {}
                None => panic!("an image of {size:?} holds none of the pictures"),
            }
        }
        panic!("the window of {size:?} never got the picture {last}")
    }
}

#[test]
fn a_window_gets_the_bytes_of_the_pictures() -> Result<()> {
    for mut shop in Shop::all()? {
        for size in [[5, 3], [64, 64], [333, 77], [1, 1], [1920, 1080]] {
            for frame in 0..12 {
                shop.show(frame, size)?;
                if frame % 3 == 2 {
                    shop.find(frame)?;
                }
            }
        }
        drop(shop.presenter);
        shop.backend.wait()?;
    }
    Ok(())
}

#[test]
fn the_answers_of_a_driver_are_followed() -> Result<()> {
    let size = [20, 10];
    for mut shop in Shop::all()? {
        // A swapchain that is out of date is replaced, and the picture is shown.
        shop.show(1, size)?;
        shop.swapchain().functions.acquire_next_image = Answer::out_of_date;
        shop.show(2, size)?;
        shop.find(2)?;

        // A window that gives no image back does not hold up the program, and gets
        // the next picture.
        let next = std::mem::replace(&mut shop.swapchain().functions.acquire_next_image, Answer::timeout);
        shop.show(3, size)?;
        shop.swapchain().functions.acquire_next_image = next;
        shop.show(4, size)?;
        shop.find(4)?;
        shop.backend.wait()?;

        // A swapchain that is not the best is replaced once, and not for every
        // picture.
        shop.presenter.swapchains.queue_present = Answer::suboptimal;
        shop.show(5, [size[0], size[1] + 1])?;
        shop.show(6, [size[0], size[1] + 1])?;
        assert!(shop.swapchain().renewed && !shop.swapchain().stale);
        // One of another size is a new case.
        shop.show(7, size)?;
        assert!(!shop.swapchain().renewed && shop.swapchain().stale);

        // A window that is gone is an error, and the device works on.
        shop.presenter.swapchains.queue_present = Answer::lost;
        assert!(matches!(shop.show(8, size), Err(Error::Unavailable(_))));
        assert!(shop.presenter.swapchain.is_none());
        drop(shop.presenter);
        shop.backend.wait()?;
    }
    Ok(())
}
