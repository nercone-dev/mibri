//! Shows a turning triangle in a page, and the number of its pixels, which the
//! program reads back without holding up the page.
//!
//! ```bash
//! cargo build --release -p mibri-web --target wasm32-unknown-unknown
//! python3 -m http.server
//! ```
//!
//! Then open <http://localhost:8000/examples/web/>.
#![cfg(all(target_arch = "wasm32", target_os = "unknown"))]

use mibri::algorithm::{Fold, Reduce};
use mibri::backend::webgpu::Page;
use mibri::prelude::*;
use mibri::render::{Renderer, State, Target};
use mibri::{Surface, Uniform, Window};
use std::cell::{Cell, RefCell};

/// A corner of the triangle.
#[derive(Clone, Copy, KernelType)]
#[repr(C)]
struct Corner {
    /// Where it lies on the circle around the middle, in radians.
    angle: f32,
    color: Float3,
}

#[derive(Clone, Copy, KernelType)]
#[repr(C)]
struct View {
    /// How far the triangle has turned, in radians.
    angle: f32,
    /// The width of the picture, where its height is 1.
    aspect: f32,
}

#[function]
fn vertex(corner: Corner, view: View) -> (Float4, Float3) {
    let turn = corner.angle + view.angle;
    (Vector4::of(turn.cos() * 0.8 / view.aspect, turn.sin() * 0.8, 0.0, 1.0), corner.color)
}

/// The light of the corners is mixed, and stored as screens take it (sRGB).
#[function]
fn fragment(color: Float3, _view: View) -> Float4 {
    Vector4::of(Color::encode(color.x), Color::encode(color.y), Color::encode(color.z), 1.0)
}

/// Marks the pixels that are not the background.
#[kernel]
fn mark(picture: &Image<Rgba8>, marks: &mut [u32], background: Rgba8) {
    let id = Grid::id();
    let pixel = picture.get(id.x, id.y);
    marks[id.y * picture.width() + id.x] = if pixel.x != background.x || pixel.y != background.y || pixel.z != background.z { 1u32 } else { 0 };
}

struct App {
    device: Device,
    surface: Surface,
    renderer: Renderer<Corner, Float3, Uniform<View>, Rgba8>,
    corners: Buffer<Corner>,
    target: Option<Target<Rgba8>>,
}

thread_local! {
    static APP: RefCell<Option<App>> = const { RefCell::new(None) };
    /// What the page shows above the picture.
    static SAID: RefCell<String> = const { RefCell::new(String::new()) };
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

impl App {
    const BACKGROUND: Rgba8 = Rgba8::new(0x18, 0x18, 0x18, 255);

    async fn new(canvas: u32) -> mibri::Result<Self> {
        let device = Device::new_async().await?;
        // SAFETY: the page keeps its canvas.
        let surface = unsafe { Surface::new(&device, Window::Canvas { number: canvas }, true) }?;
        let third = std::f32::consts::TAU / 3.0;
        let corners = device.buffer_from(&[
            Corner { angle: 0.0, color: Float3::new(1.0, 0.0, 0.0) },
            Corner { angle: third, color: Float3::new(0.0, 1.0, 0.0) },
            Corner { angle: 2.0 * third, color: Float3::new(0.0, 0.0, 1.0) },
        ])?;
        let renderer = Renderer::new(&device, vertex, fragment)?;
        Ok(Self { device, surface, renderer, corners, target: None })
    }

    fn draw(&mut self, angle: f32, [width, height]: [u32; 2]) -> mibri::Result<()> {
        if self.target.as_ref().is_none_or(|target| target.color().size() != [width, height]) {
            self.target = Some(Target::new(&Image::new(&self.device, width, height)?)?);
        }
        let target = self.target.as_ref().expect("made above");
        let view = View { angle, aspect: width as f32 / height as f32 };
        target.clear(Self::BACKGROUND, 1.0)?;
        self.renderer.draw(&self.corners, None, &Uniform(view), target, &State::default())?;
        self.surface.show(target.color())?;
        // One count at a time: the next begins when this one has come back.
        if !COUNTING.replace(true) {
            let marks = self.device.buffer::<u32>(width as usize * height as usize)?;
            self.device.run(mark(target.color(), &marks, Self::BACKGROUND), [width, height])?;
            let name = self.device.info().name.clone();
            Page::spawn(async move {
                match Reduce::fold_async(&marks, Fold::Sum).await {
                    Ok(count) => Self::say(format!("{name}: {count} pixels")),
                    Err(error) => Self::say(error.to_string()),
                }
                COUNTING.set(false);
            });
        }
        Ok(())
    }

    fn say(text: String) {
        SAID.with_borrow_mut(|said| *said = text);
    }
}

/// Opens the device, which a browser gives later.
#[unsafe(no_mangle)]
pub extern "C" fn start(canvas: u32) {
    Page::spawn(async move {
        match App::new(canvas).await {
            Ok(app) => APP.with_borrow_mut(|place| *place = Some(app)),
            Err(error) => App::say(error.to_string()),
        }
    });
}

/// Draws the picture of a moment, once there is a device.
#[unsafe(no_mangle)]
pub extern "C" fn frame(time: f64, width: u32, height: u32) {
    APP.with_borrow_mut(|app| {
        let drawn = app.as_mut().map(|app| app.draw((time % std::f64::consts::TAU) as f32, [width, height]));
        if let Some(Err(error)) = drawn {
            App::say(error.to_string());
        }
    });
}

/// Where the text for the page begins.
#[unsafe(no_mangle)]
pub extern "C" fn said() -> *const u8 {
    SAID.with_borrow(|said| said.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn said_length() -> usize {
    SAID.with_borrow(String::len)
}
