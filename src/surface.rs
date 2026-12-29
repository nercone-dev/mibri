//! Windows.

use crate::backend::SurfaceObject;
use crate::device::{BackendKind, Device, DeviceOptions};
use crate::error::{Error, Result};
use crate::ir::TextureModel;
use crate::texture::{Texture, TextureDescriptor, TextureFormat, TextureMemory, TextureStorage};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::any::Any;
use std::fmt;

/// The contents of a window.
///
/// Devices that have no way to a window of their own (CPU, CUDA and HIP) draw
/// to a texture, which another device brings to the window.
pub struct Surface {
    // Dropped in this order: the surface has to go before its window.
    object: Box<dyn SurfaceObject>,
    /// The device that owns `object`.
    presenter: Device,
    device: Device,
    size: [u32; 2],
    vsync: bool,
    canvas: Option<Texture>,
    /// The frame that can be presented.
    current: Option<TextureMemory>,
    _window: Box<dyn Any + Send + Sync>,
}

impl fmt::Debug for Surface {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Surface").field("size", &self.size).field("vsync", &self.vsync).finish_non_exhaustive()
    }
}

/// The image a window shows next.
#[derive(Debug)]
pub struct Frame {
    /// What to draw to: a render target.
    pub texture: Texture,
    shown: Texture,
}

impl Surface {
    /// Connects a device to a window, which the surface keeps: an
    /// `Arc<winit::window::Window>`, for example. Some systems want this to
    /// happen on the main thread.
    pub fn new<W>(device: &Device, window: W, width: u32, height: u32) -> Result<Self>
    where
        W: HasDisplayHandle + HasWindowHandle + Send + Sync + 'static,
    {
        let gone = |_| Error::Invalid("the window has no handle now".to_owned());
        let display_handle = window.display_handle().map_err(gone)?.as_raw();
        let window_handle = window.window_handle().map_err(gone)?.as_raw();
        // SAFETY: the window is kept until after the surface is dropped.
        let connect = |presenter: &Device| unsafe { presenter.backend().surface(display_handle, window_handle) };
        let (presenter, object) = if device.backend().target().textures == TextureModel::Hardware {
            (device.clone(), connect(device)?)
        } else {
            Self::presenter(connect)?
        };
        Self::with_object(device, presenter, object, Box::new(window), width, height)
    }

    /// Takes what `presenter` made for a window.
    pub(crate) fn with_object(
        device: &Device,
        presenter: Device,
        object: Box<dyn SurfaceObject>,
        window: Box<dyn Any + Send + Sync>,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let mut surface = Self {
            object,
            presenter,
            device: device.clone(),
            size: [0; 2],
            vsync: true,
            canvas: None,
            current: None,
            _window: window,
        };
        surface.resize(width, height)?;
        Ok(surface)
    }

    /// The best device that can be connected to the window. (Not every GPU of a machine
    /// can.)
    fn presenter(
        connect: impl Fn(&Device) -> Result<Box<dyn SurfaceObject>>,
    ) -> Result<(Device, Box<dyn SurfaceObject>)> {
        let mut refused = None;
        let infos = [BackendKind::Metal, BackendKind::Vulkan].into_iter().flat_map(Device::list_of);
        for info in infos {
            let device = Device::open(&info, DeviceOptions::default());
            match device.and_then(|device| connect(&device).map(|object| (device, object))) {
                Ok(connected) => return Ok(connected),
                Err(error) => _ = refused.get_or_insert(error),
            }
        }
        Err(refused.unwrap_or_else(|| Error::Unavailable("no device can draw to windows".to_owned())))
    }

    /// The format of the frames, which pipelines are made for by themselves.
    pub fn format(&self) -> TextureFormat {
        self.object.format()
    }

    /// Width and height of the frames in pixels.
    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Has to be called when the window changed its size. A size of zero, as
    /// of a minimized window, is remembered but gives no frames.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<()> {
        self.current = None;
        if self.size != [width, height] {
            self.canvas = None;
        }
        if width != 0 && height != 0 {
            // (Some systems would give smaller images without a word.)
            TextureDescriptor::new(self.object.format(), width, height).target().check()?;
            self.object.configure(width, height, self.vsync)?;
        }
        // Only now: frames are described with the size their images have.
        self.size = [width, height];
        Ok(())
    }

    /// Whether frames wait for the display, which they do at first.
    pub fn set_vsync(&mut self, vsync: bool) -> Result<()> {
        self.vsync = vsync;
        let [width, height] = self.size;
        self.resize(width, height)
    }

    /// The next frame to draw. `None` if the window cannot show one now, for
    /// example because it is minimized; try again at the next redraw.
    pub fn frame(&mut self) -> Result<Option<Frame>> {
        let [width, height] = self.size;
        if width == 0 || height == 0 {
            return Ok(None);
        }
        let image = match self.object.acquire() {
            Ok(None) => {
                self.resize(width, height)?;
                self.object.acquire()
            }
            acquired => acquired,
        };
        let image = match image {
            Ok(Some(image)) => image,
            // Nobody sees the window now.
            Ok(None) | Err(Error::Timeout) => return Ok(None),
            Err(error) => return Err(error),
        };
        let descriptor = TextureDescriptor::new(self.object.format(), width, height).target();
        let memory = TextureMemory { descriptor, storage: TextureStorage::Object(image) };
        self.current = Some(memory.clone());
        let shown = Texture { device: self.presenter.clone(), memory };
        let texture = if self.presenter.is(&self.device) {
            shown.clone()
        } else {
            match &self.canvas {
                Some(canvas) => canvas.clone(),
                None => self.canvas.insert(self.device.texture(descriptor)?).clone(),
            }
        };
        Ok(Some(Frame { texture, shown }))
    }

    /// Shows a frame after everything submitted to the device's own queue. Only
    /// the last frame since the last [`resize`](Self::resize) can be shown.
    pub fn present(&mut self, frame: Frame) -> Result<()> {
        if !self.current.as_ref().is_some_and(|current| current.is(&frame.shown.memory)) {
            return Err(Error::Invalid("the frame is not the last one the surface gave".to_owned()));
        }
        self.current = None;
        if !self.presenter.is(&self.device) {
            let all = frame.texture.descriptor().level(0);
            frame.texture.read_with(all, |texels| frame.shown.write(0, texels))?;
        }
        self.object.present(&**self.presenter.own_queue().object())
    }
}
