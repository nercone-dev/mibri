//! The layers of Core Animation that Metal draws to, under the names that Apple
//! gives them.

use super::framework::{MTLDevice, MTLTexture};
use super::objc::Object;
use crate::error::{Error, Result};
use crate::system::Library;
use std::ffi::c_void;
use std::sync::OnceLock;

/// The size of a layer or of its pictures.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct CGSize {
    width: f64,
    height: f64,
}

/// A layer that shows what a GPU draws.
#[derive(Debug)]
pub struct CAMetalLayer(Object);

// SAFETY: Apple lets every thread ask a layer for drawables and set the size of
// them, one at a time. Whoever holds the layer uses it with `&mut` alone.
unsafe impl Send for CAMetalLayer {}

impl CAMetalLayer {
    /// `MTLPixelFormatBGRA8Unorm`, the only format of four bytes that layers take.
    const BGRA8: usize = 80;

    /// Loads a framework once, for as long as the program runs.
    fn framework(cell: &'static OnceLock<Option<Library>>, path: &str) -> Result<&'static Library> {
        let library = cell.get_or_init(|| Library::open(&[path]).ok()).as_ref();
        library.ok_or_else(|| Error::Unavailable(format!("this system has no {path}")))
    }

    /// A new layer, which belongs to no window yet.
    pub fn new() -> Result<Self> {
        static QUARTZ: OnceLock<Option<Library>> = OnceLock::new();
        Self::framework(&QUARTZ, "/System/Library/Frameworks/QuartzCore.framework/QuartzCore")?;
        let layer = Object::new(c"CAMetalLayer");
        layer.map(Self).ok_or_else(|| Error::Unavailable("this system has no layers for Metal".to_owned()))
    }

    /// A layer of the program.
    ///
    /// # Safety
    ///
    /// `layer` is a `CAMetalLayer`, or null.
    pub unsafe fn of(layer: *mut c_void) -> Result<Self> {
        // SAFETY: the caller's promise.
        unsafe { Object::shared(layer) }.map(Self).ok_or_else(|| Error::Invalid("the window has no layer".to_owned()))
    }

    /// Makes this the layer of an `NSView`, on the main thread.
    ///
    /// # Safety
    ///
    /// `view` is an `NSView`, or null.
    pub unsafe fn attach(&self, view: *mut c_void) -> Result<()> {
        let thread =
            Object::class(c"NSThread").ok_or_else(|| Error::Unavailable("there is no Foundation".to_owned()))?;
        // SAFETY: `isMainThread` takes nothing and gives a `BOOL`. The view takes a
        // layer and a `BOOL`; set in this order, the layer is the program's to
        // fill, and always as large as the view.
        unsafe {
            let view = Object::shared(view).ok_or_else(|| Error::Invalid("the window has no view".to_owned()))?;
            let main: u8 = Object::ask(thread, c"isMainThread");
            if main == 0 {
                return Err(Error::Invalid("a window is connected on the main thread".to_owned()));
            }
            view.send::<()>(c"setLayer:", (self.0.as_ptr(),));
            view.send::<()>(c"setWantsLayer:", (1u8,));
        }
        Ok(())
    }

    /// Prepares the layer for pictures that are copied to it.
    pub fn configure(&self, device: &MTLDevice, vsync: bool) -> Result<()> {
        // SAFETY: the setters take a device, a number, a colour space, and a
        // `BOOL` each. The layer keeps the device and the colour space, whose first
        // reference this gives up.
        unsafe {
            self.0.send::<()>(c"setDevice:", (device.as_ptr(),));
            self.0.send::<()>(c"setPixelFormat:", (Self::BGRA8,));
            self.0.send::<()>(c"setFramebufferOnly:", (0u8,));
            self.0.send::<()>(c"setOpaque:", (1u8,));
            if self.0.responds_to(c"setDisplaySyncEnabled:") {
                self.0.send::<()>(c"setDisplaySyncEnabled:", (vsync as u8,));
            }
            let space = Self::srgb()?;
            self.0.send::<()>(c"setColorspace:", (space.as_ptr(),));
        }
        Ok(())
    }

    /// The colours of pictures for screens. A layer without them shows numbers as
    /// the colours of the screen itself, which are too strong on most of Apple's.
    fn srgb() -> Result<Object> {
        static GRAPHICS: OnceLock<Option<Library>> = OnceLock::new();
        let graphics = Self::framework(&GRAPHICS, "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")?;
        type Create = unsafe extern "C" fn(*const c_void) -> *mut c_void;
        // SAFETY: the symbol is a variable that holds the name of the space, and
        // the function gives a colour space that the caller owns. Such an object
        // can be retained and released as those of Objective-C can.
        unsafe {
            let name = graphics.symbol(c"kCGColorSpaceSRGB")?.cast::<*const c_void>().read();
            let create = graphics.function::<Create>(c"CGColorSpaceCreateWithName")?;
            Object::owned(create(name)).ok_or_else(|| Error::Unavailable("the system knows no sRGB".to_owned()))
        }
    }

    /// Sets the size of the pictures; the layer scales them to its own.
    pub fn set_drawable_size(&mut self, [width, height]: [u32; 2]) {
        // SAFETY: the method takes a size by value and gives nothing.
        unsafe { self.0.send(c"setDrawableSize:", (CGSize { width: width as f64, height: height as f64 },)) }
    }

    /// The next picture to fill. This waits while all are on their way to the
    /// screen, for a second at most.
    pub fn next_drawable(&mut self) -> Option<CAMetalDrawable> {
        // SAFETY: the method takes nothing and gives a drawable, or null.
        unsafe { self.0.send_for_shared(c"nextDrawable", ()).map(CAMetalDrawable) }
    }
}

/// A picture of a layer.
#[derive(Debug)]
pub struct CAMetalDrawable(pub(super) Object);

impl CAMetalDrawable {
    pub fn texture(&self) -> Option<MTLTexture> {
        // SAFETY: the method takes nothing and gives the texture of the drawable.
        unsafe { self.0.send_for_shared(c"texture", ()).map(MTLTexture) }
    }
}
