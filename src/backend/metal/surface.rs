use super::MetalMemory;
use super::framework::{MTLDevice, MTLSize};
use super::layer::CAMetalLayer;
use super::objc::Pool;
use super::queue::Queue;
use crate::backend::{BufferArgument, Presenter};
use crate::device::{PixelOrder, Screen, Window};
use crate::error::{Error, Result};
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Shows pictures in a layer.
#[derive(Debug)]
pub struct MetalPresenter {
    layer: CAMetalLayer,
    queue: Arc<Queue>,
    size: [u32; 2],
}

impl MetalPresenter {
    /// # Safety
    ///
    /// As [`crate::Surface::new`].
    pub unsafe fn new(device: &MTLDevice, queue: Arc<Queue>, window: Window, vsync: bool) -> Result<Self> {
        Pool::with(|| {
            // SAFETY: the caller's promise.
            let layer = unsafe {
                match window {
                    Window::AppKit { view } => {
                        let layer = CAMetalLayer::new()?;
                        layer.attach(view)?;
                        layer
                    }
                    Window::MetalLayer { layer } => CAMetalLayer::of(layer)?,
                    Window::Headless => CAMetalLayer::new()?,
                    other => return Err(Error::Unavailable(format!("Metal reaches no window such as {other:?}"))),
                }
            };
            layer.configure(device, vsync)?;
            Ok(Self { layer, queue, size: [0; 2] })
        })
    }
}

impl Presenter for MetalPresenter {
    fn prepare(&mut self, size: [u32; 2]) -> Result<Screen> {
        // The layer scales pictures of any size that a texture can have. Whoever made
        // the layer may have changed its size, so it is set for each picture.
        let size = size.map(|length| length.min(MTLDevice::TEXTURE));
        if self.size != size {
            Pool::with(|| self.layer.set_drawable_size(size));
            self.size = size;
        }
        Ok(Screen { size, order: PixelOrder::BGRA })
    }

    unsafe fn show(&mut self, pixels: BufferArgument, size: [u32; 2]) -> Result<()> {
        Pool::with(|| {
            let (memory, offset) = MetalMemory::of(&pixels)?;
            // Without a drawable the window is hidden, or the screen is behind: the
            // frame is left out.
            let Some(drawable) = self.layer.next_drawable() else { return Ok(()) };
            let Some(texture) = drawable.texture() else { return Ok(()) };
            // The program may have given its layer another size since `prepare`.
            if texture.size() != size.map(|length| length as usize) {
                self.size = [0; 2];
                return Ok(());
            }
            self.queue.submit(|buffer, batch| {
                buffer.copy_to_texture(&memory.buffer, offset, &texture, MTLSize::new([size[0], size[1], 1]));
                buffer.present_drawable(&drawable);
                memory.used.store(batch, Ordering::Relaxed);
            })
        })
    }
}
