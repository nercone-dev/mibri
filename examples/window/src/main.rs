//! A turning triangle in a window.
//!
//! ```bash
//! cargo run --release -p window
//! ```

use mibri::prelude::*;
use mibri::{Result, Surface};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

#[vertex]
fn corner(angle: f32, aspect: f32) -> (Float4, Float3) {
    let i = Vertex::index();
    let turn = angle + i as f32 * 2.0943951;
    let color = float3((i == 0) as u32 as f32, (i == 1) as u32 as f32, (i == 2) as u32 as f32);
    (float4(turn.cos() * 0.8 / aspect, turn.sin() * 0.8, 0.0, 1.0), color)
}

#[fragment]
fn colored(#[input] color: Float3) -> Float4 {
    color.extend(1.0)
}

struct Shown {
    window: Arc<Window>,
    surface: Surface,
    /// Whether other windows cover all of it, or it is minimized.
    is_hidden: bool,
}

struct Example {
    device: Device,
    start: Instant,
    shown: Option<Shown>,
    /// Frames until the example ends by itself.
    frames: Option<u32>,
}

impl Example {
    fn draw(&mut self) -> Result<()> {
        let Some(Shown { window, surface, is_hidden }) = &mut self.shown else { return Ok(()) };
        // Nobody would see it. When that changes there is an event, which asks for the next
        // picture.
        // (Whoever asks for a number of them wants an end, seen or not.)
        if (*is_hidden && self.frames.is_none()) || surface.size().contains(&0) {
            return Ok(());
        }
        // There may be none for a moment, as while the window changes its size.
        if let Some(frame) = surface.frame()? {
            let size = window.inner_size();
            let aspect = size.width as f32 / size.height.max(1) as f32;
            let angle = self.start.elapsed().as_secs_f32();
            let mut commands = self.device.commands();
            commands.render(&Targets::new(&frame.texture, Load::Clear([0.02, 0.02, 0.03, 1.0])), |pass| {
                pass.draw(corner(angle, aspect), colored(), DrawState::default(), 0..3, 0..1)
            })?;
            commands.submit()?;
            surface.present(frame)?;
            if let Some(frames) = &mut self.frames {
                *frames = frames.saturating_sub(1);
            }
        }
        window.request_redraw();
        Ok(())
    }
}

impl ApplicationHandler for Example {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        let attributes = Window::default_attributes().with_title("Mibri");
        let window = match events.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(error) => {
                eprintln!("no window: {error}");
                return events.exit();
            }
        };
        let size = window.inner_size();
        match Surface::new(&self.device, window.clone(), size.width, size.height) {
            Ok(surface) => self.shown = Some(Shown { window, surface, is_hidden: false }),
            Err(error) => {
                eprintln!("no surface: {error}");
                events.exit();
            }
        }
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let result = match event {
            WindowEvent::CloseRequested => {
                events.exit();
                Ok(())
            }
            WindowEvent::Resized(size) => match &mut self.shown {
                Some(shown) => {
                    shown.window.request_redraw();
                    shown.surface.resize(size.width, size.height)
                }
                None => Ok(()),
            },
            WindowEvent::Occluded(is_hidden) => {
                if let Some(shown) = &mut self.shown {
                    shown.is_hidden = is_hidden;
                    shown.window.request_redraw();
                }
                Ok(())
            }
            WindowEvent::RedrawRequested => self.draw(),
            _ => Ok(()),
        };
        if let Err(error) = result {
            eprintln!("{error}");
            events.exit();
        }
        if self.frames == Some(0) {
            events.exit();
        }
    }
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut arguments = std::env::args().skip(1);
    let device = match arguments.next().as_deref().map(BackendKind::from_name) {
        Some(Some(backend)) => Device::with_backend(backend)?,
        Some(None) => return Err("usage: window [backend] [frames]".into()),
        None => Device::new()?,
    };
    println!("{:?}", device.info());
    let frames = arguments.next().map(|frames| frames.parse()).transpose()?;
    let mut example = Example { device, start: Instant::now(), shown: None, frames };
    EventLoop::new()?.run_app(&mut example)?;
    Ok(())
}
