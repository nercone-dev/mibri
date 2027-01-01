//! Shows a turning triangle, for as long as the window is open.
//!
//! ```bash
//! cargo run --release -p mibri-window
//! ```

use mibri::prelude::*;
use mibri::render::{Renderer, State, Target};
use mibri::{Surface, Uniform, Window};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use std::ptr::null_mut;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{WindowAttributes, WindowId};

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

/// The handles of a window, in the way that Mibri takes them.
fn handles(window: &winit::window::Window) -> Option<Window> {
    let pointer =
        |pointer: Option<std::ptr::NonNull<std::ffi::c_void>>| pointer.map_or(null_mut(), |pointer| pointer.as_ptr());
    let display = window.display_handle().ok()?.as_raw();
    Some(match (window.window_handle().ok()?.as_raw(), display) {
        (RawWindowHandle::AppKit(handle), _) => Window::AppKit { view: handle.ns_view.as_ptr() },
        (RawWindowHandle::Wayland(handle), RawDisplayHandle::Wayland(display)) => {
            Window::Wayland { display: display.display.as_ptr(), surface: handle.surface.as_ptr() }
        }
        (RawWindowHandle::Xlib(handle), RawDisplayHandle::Xlib(display)) => {
            Window::Xlib { display: pointer(display.display), window: handle.window }
        }
        (RawWindowHandle::Xcb(handle), RawDisplayHandle::Xcb(display)) => {
            Window::Xcb { connection: pointer(display.connection), window: handle.window.get() }
        }
        (RawWindowHandle::Win32(handle), _) => Window::Win32 {
            instance: handle.hinstance.map_or(null_mut(), |instance| instance.get() as *mut _),
            window: handle.hwnd.get() as *mut _,
        },
        _ => return None,
    })
}

struct App {
    device: Device,
    start: Instant,
    /// The surface goes before its window.
    shown: Option<(Surface, winit::window::Window)>,
    renderer: Renderer<Corner, Float3, Uniform<View>, Rgba8>,
    corners: Buffer<Corner>,
    target: Option<Target<Rgba8>>,
}

impl App {
    const BACKGROUND: Rgba8 = Rgba8::new(0x18, 0x18, 0x18, 255);

    fn new(device: Device) -> mibri::Result<Self> {
        let third = std::f32::consts::TAU / 3.0;
        let corners = device.buffer_from(&[
            Corner { angle: 0.0, color: Float3::new(1.0, 0.0, 0.0) },
            Corner { angle: third, color: Float3::new(0.0, 1.0, 0.0) },
            Corner { angle: 2.0 * third, color: Float3::new(0.0, 0.0, 1.0) },
        ])?;
        let renderer = Renderer::new(&device, vertex, fragment)?;
        Ok(Self { device, start: Instant::now(), shown: None, renderer, corners, target: None })
    }

    fn draw(&mut self) -> mibri::Result<()> {
        let Some((surface, window)) = &mut self.shown else { return Ok(()) };
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        if self.target.as_ref().is_none_or(|target| target.color().size() != [size.width, size.height]) {
            self.target = Some(Target::new(&Image::new(&self.device, size.width, size.height)?)?);
        }
        let target = self.target.as_ref().expect("made above");
        let view = View { angle: self.start.elapsed().as_secs_f32(), aspect: size.width as f32 / size.height as f32 };
        target.clear(Self::BACKGROUND, 1.0)?;
        self.renderer.draw(&self.corners, None, &Uniform(view), target, &State::default())?;
        surface.show(target.color())?;
        window.request_redraw();
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        let window = events.create_window(WindowAttributes::default().with_title("Mibri")).expect("a window opens");
        let handles = handles(&window).expect("Mibri knows this kind of window");
        // SAFETY: the window lives beside the surface, which is dropped first.
        let surface = unsafe { Surface::new(&self.device, handles, true) }.expect("a device reaches the window");
        window.request_redraw();
        self.shown = Some((surface, window));
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::RedrawRequested => self.draw().expect("the frame is drawn"),
            _ => {}
        }
    }
}

fn main() -> mibri::Result<()> {
    let device = Device::new()?;
    println!("{}: {}", device.info().backend, device.info().name);
    let mut app = App::new(device)?;
    EventLoop::new().and_then(|events| events.run_app(&mut app)).expect("the window runs");
    Ok(())
}
