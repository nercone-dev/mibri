//! Pictures in windows.

use super::image::{Image, Plane, PlaneMut, Rgba8};
use super::{BackendKind, Device, DeviceOptions};
use crate::backend::{BufferArgument, Presenter};
use crate::error::{Error, Result};
use crate::kernel;
use crate::kernel::{Expr, Grid, Vector2, Vector4};
use std::ffi::{c_ulong, c_void};

/// A window of the system, as the library that made it hands it out (`winit`,
/// SDL, the system itself).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Window {
    /// An `NSView` of macOS. The surface puts a layer of its own into it, which
    /// has to happen on the main thread.
    AppKit { view: *mut c_void },
    /// A `CAMetalLayer`, as the layer of a `UIView` whose class asks for one.
    MetalLayer { layer: *mut c_void },
    /// A `wl_surface` and its `wl_display`.
    Wayland { display: *mut c_void, surface: *mut c_void },
    /// A window of X11 and its `Display`.
    Xlib { display: *mut c_void, window: c_ulong },
    /// A window of X11 and its `xcb_connection_t`.
    Xcb { connection: *mut c_void, window: u32 },
    /// An `HWND` of Windows and the `HINSTANCE` of its module.
    Win32 { instance: *mut c_void, window: *mut c_void },
    /// An `ANativeWindow` of Android.
    Android { window: *mut c_void },
    /// A canvas of a page, by the number that `canvas` of `mibri.js` gives for it. It gets
    /// the size of each picture, and the page shows it as large as its style says.
    Canvas { number: u32 },
    /// No window: frames are made and thrown away, for tests.
    Headless,
}

/// The order of the parts of a pixel that a window takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PixelOrder {
    /// Red, green, blue: as in [`Rgba8`].
    RGBA,
    /// Blue, green, red.
    BGRA,
}

/// The pictures that a window takes at the moment.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Screen {
    /// The width and the height in pixels; zero while nothing can be shown, as in
    /// a window that is minimized.
    pub size: [u32; 2],
    pub order: PixelOrder,
}

/// Shows pictures in a window.
///
/// The pictures may be of any device. Metal, Vulkan and WebGPU reach windows themselves;
/// pictures of the CPU, of CUDA and of HIP are copied to a device that does.
#[derive(Debug)]
pub struct Surface {
    // Dropped before the device that it belongs to.
    presenter: Box<dyn Presenter>,
    device: Device,
    /// What a picture of another device is copied to.
    copy: Option<Image<Rgba8>>,
    /// What a picture is converted to if the window takes no such pictures.
    frame: Option<Image<Rgba8>>,
}

impl Surface {
    /// Connects a device to a window. With `vsync`, [`Surface::show`] keeps to the
    /// pace of the screen, and no frame is torn.
    ///
    /// # Safety
    ///
    /// The window exists, is of the kind that `window` says, and is closed only
    /// after the surface was dropped.
    pub unsafe fn new(device: &Device, window: Window, vsync: bool) -> Result<Self> {
        let connect = |device: Device| -> Result<Self> {
            // SAFETY: the caller's promise.
            let presenter = unsafe { device.backend().presenter(window, vsync) }?;
            Ok(Self { presenter, device, copy: None, frame: None })
        };
        let refusal = match connect(device.clone()) {
            Err(Error::Unavailable(refusal)) => refusal,
            other => return other,
        };
        let others = [BackendKind::Metal, BackendKind::Vulkan, BackendKind::WebGPU].into_iter().filter(|kind| *kind != device.info().backend);
        let mut others = others.filter_map(|kind| Device::with_backend(kind, DeviceOptions::default()).ok());
        others.find_map(|other| connect(other).ok()).ok_or(Error::Unavailable(refusal))
    }

    /// Shows a picture. Its parts are taken for amounts of light as they are
    /// stored for screens (sRGB), and how opaque it is does not matter.
    ///
    /// A picture of another size than the window is scaled to it. Pictures of the
    /// size of the window, in its pixels, are the fastest and the sharpest.
    ///
    /// The picture can be drawn over as soon as this returns: work on it that is
    /// asked for later happens later.
    pub fn show(&mut self, image: &Image<Rgba8>) -> Result<()> {
        if image.size().contains(&0) {
            return Err(Error::Invalid("a picture without pixels cannot be shown".to_owned()));
        }
        let screen = self.presenter.prepare(image.size())?;
        if screen.size.contains(&0) {
            return Ok(());
        }
        let own = image.pixels().device().is(&self.device);
        let image = match own {
            true => image,
            false => {
                let copy = Self::image(&self.device, &mut self.copy, image.size())?;
                copy.write(&image.read()?)?;
                copy
            }
        };
        let fits = image.size() == screen.size && screen.order == PixelOrder::RGBA;
        let image = match fits {
            true => image,
            false => {
                let frame = Self::image(&self.device, &mut self.frame, screen.size)?;
                self.device.run(Self::convert(image, frame, image.size() != screen.size, screen.order == PixelOrder::BGRA), screen.size)?;
                frame
            }
        };
        let pixels = image.pixels();
        // SAFETY: the picture is of the device of the presenter, has the size and
        // the order that it asked for, and holds as many pixels.
        unsafe {
            let argument = BufferArgument { memory: pixels.memory().clone(), offset: pixels.offset(), slot: 0 };
            self.presenter.show(argument, screen.size)
        }
    }

    /// The picture in `slot`, which is made anew if it has another size.
    fn image<'a>(device: &Device, slot: &'a mut Option<Image<Rgba8>>, size: [u32; 2]) -> Result<&'a Image<Rgba8>> {
        if slot.as_ref().is_none_or(|image| image.size() != size) {
            *slot = Some(Image::new(device, size[0], size[1])?);
        }
        Ok(slot.as_ref().expect("made above"))
    }

    /// Each pixel of the target from the place of the source that lies under it.
    #[kernel]
    fn convert(source: &Image<Rgba8>, target: &mut Image<Rgba8>, #[constant] scale: bool, #[constant] swap: bool) {
        let id = Grid::id();
        let pixel = if scale { Self::scaled(source, target) } else { source.get(id.x, id.y) };
        let pixel = if swap { Vector4::of(pixel.z, pixel.y, pixel.x, pixel.w) } else { pixel };
        target.set(id.x, id.y, pixel);
    }

    fn scaled(source: Plane<Rgba8>, target: PlaneMut<Rgba8>) -> Vector4<Expr<u8>> {
        let id = Grid::id();
        let place = |at: Expr<u32>, from: Expr<u32>, to: Expr<u32>| (at.cast::<f32>() + 0.5) * from.cast::<f32>() / to.cast::<f32>();
        let position: Vector2<Expr<f32>> = Vector2 { x: place(id.x, source.width(), target.width()), y: place(id.y, source.height(), target.height()) };
        source.sample(position).map(|part| (part + 0.5).cast())
    }
}
