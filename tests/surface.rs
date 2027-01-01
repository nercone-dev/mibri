//! Pictures in windows. What reaches the window is looked at with a device whose
//! window is a list of pictures.

mod common;

use common::Devices;
use mibri::backend::cpu::CPUBackend;
use mibri::backend::{Arguments, Backend, BufferArgument, Memory, Presenter, Program};
use mibri::ir::{Kernel, Target};
use mibri::prelude::*;
use mibri::{DeviceInfo, Error, PixelOrder, Result, Screen, Surface, Window};
use std::sync::{Arc, Mutex};

type Shown = Arc<Mutex<Vec<([u32; 2], Vec<u8>)>>>;

/// The processor with a window that takes pictures as `screen` says, or of any
/// size if that is `None`.
struct Windowed {
    processor: CPUBackend,
    screen: Option<[u32; 2]>,
    order: PixelOrder,
    shown: Shown,
}

#[derive(Debug)]
struct Recorder {
    screen: Option<[u32; 2]>,
    order: PixelOrder,
    shown: Shown,
}

impl Backend for Windowed {
    fn info(&self) -> &DeviceInfo {
        self.processor.info()
    }

    fn target(&self) -> &Target {
        self.processor.target()
    }

    fn allocate(&self, bytes: u64) -> Result<Arc<dyn Memory>> {
        self.processor.allocate(bytes)
    }

    fn compile(&self, kernel: Kernel) -> Result<Arc<dyn Program>> {
        self.processor.compile(kernel)
    }

    unsafe fn run(&self, program: &Arc<dyn Program>, arguments: Arguments, size: [u32; 3]) -> Result<()> {
        // SAFETY: the caller's promise.
        unsafe { self.processor.run(program, arguments, size) }
    }

    fn wait(&self) -> Result<()> {
        self.processor.wait()
    }

    unsafe fn presenter(&self, _: Window, _: bool) -> Result<Box<dyn Presenter>> {
        Ok(Box::new(Recorder { screen: self.screen, order: self.order, shown: self.shown.clone() }))
    }
}

impl Presenter for Recorder {
    fn prepare(&mut self, size: [u32; 2]) -> Result<Screen> {
        Ok(Screen { size: self.screen.unwrap_or(size), order: self.order })
    }

    unsafe fn show(&mut self, pixels: BufferArgument, size: [u32; 2]) -> Result<()> {
        let mut bytes = vec![0; (size[0] * size[1] * 4) as usize];
        pixels.memory.read(pixels.offset, &mut bytes)?;
        self.shown.lock().unwrap().push((size, bytes));
        Ok(())
    }
}

fn windowed(screen: Option<[u32; 2]>, order: PixelOrder) -> (Device, Shown) {
    let shown = Shown::default();
    let info = Device::list_of(BackendKind::CPU).remove(0);
    let processor = CPUBackend::open(&info, DeviceOptions::default()).expect("the processor opens");
    (Device::from_backend(Box::new(Windowed { processor, screen, order, shown: shown.clone() })), shown)
}

fn surface(device: &Device) -> Result<Surface> {
    // SAFETY: there is no window.
    unsafe { Surface::new(device, Window::Headless, true) }
}

fn pixels(count: u8) -> Vec<Rgba8> {
    (0..count).map(|i| Rgba8::new(i, 100 + i, 200 - i, 255)).collect()
}

#[test]
fn a_picture_that_fits_is_shown_as_it_is() -> Result<()> {
    let (device, shown) = windowed(None, PixelOrder::RGBA);
    // A part of a buffer, so that its place in the memory counts.
    let all = device.buffer_from(&pixels(20))?;
    surface(&device)?.show(&Image::from_buffer(all.slice(5..11), 3, 2)?)?;
    let expected: Vec<u8> = pixels(11)[5..].iter().flat_map(|pixel| pixel.to_array()).collect();
    assert_eq!(*shown.lock().unwrap(), [([3, 2], expected)]);
    Ok(())
}

#[test]
fn a_window_gets_the_order_of_colours_that_it_takes() -> Result<()> {
    let (device, shown) = windowed(None, PixelOrder::BGRA);
    surface(&device)?.show(&Image::from_pixels(&device, 2, 3, &pixels(6))?)?;
    let expected: Vec<u8> = pixels(6).iter().flat_map(|pixel| [pixel.z, pixel.y, pixel.x, pixel.w]).collect();
    assert_eq!(*shown.lock().unwrap(), [([2, 3], expected)]);
    Ok(())
}

#[test]
fn a_picture_is_scaled_to_the_window() -> Result<()> {
    let (device, shown) = windowed(Some([4, 1]), PixelOrder::RGBA);
    let (black, white) = (Rgba8::new(0, 0, 0, 255), Rgba8::new(255, 255, 255, 255));
    let mut surface = surface(&device)?;
    surface.show(&Image::from_pixels(&device, 2, 1, &[black, white])?)?;
    surface.show(&Image::from_pixels(&device, 8, 1, &[black, black, black, black, white, white, white, white])?)?;
    let reds = |at: usize| shown.lock().unwrap()[at].1.iter().step_by(4).copied().collect::<Vec<u8>>();
    assert_eq!(reds(0), [0, 64, 191, 255]);
    assert_eq!(reds(1), [0, 0, 255, 255]);
    Ok(())
}

#[test]
fn a_window_without_pixels_shows_nothing() -> Result<()> {
    let (device, shown) = windowed(Some([0, 7]), PixelOrder::RGBA);
    surface(&device)?.show(&Image::from_pixels(&device, 1, 1, &pixels(1))?)?;
    assert!(shown.lock().unwrap().is_empty());
    Ok(())
}

#[test]
fn pictures_of_other_devices_are_copied() -> Result<()> {
    let (device, shown) = windowed(None, PixelOrder::RGBA);
    let mut surface = surface(&device)?;
    let other = Devices::reference();
    for count in [6, 4] {
        surface.show(&Image::from_pixels(&other, count as u32 / 2, 2, &pixels(count))?)?;
    }
    let expected = |count: u8| pixels(count).iter().flat_map(|pixel| pixel.to_array()).collect::<Vec<u8>>();
    assert_eq!(*shown.lock().unwrap(), [([3, 2], expected(6)), ([2, 2], expected(4))]);
    Ok(())
}

#[test]
fn a_picture_without_pixels_is_an_error() -> Result<()> {
    let (device, _) = windowed(None, PixelOrder::RGBA);
    let shown = surface(&device)?.show(&Image::new(&device, 0, 5)?);
    assert!(matches!(shown, Err(Error::Invalid(_))), "{shown:?}");
    Ok(())
}

#[kernel]
fn plain(target: &mut Image<Rgba8>, shade: u32) {
    let id = Grid::id();
    let shade = (shade & 255).cast::<u8>();
    target.set(id.x, id.y, Vector4::of(shade, shade, shade, 255));
}

/// Frames of changing sizes through a driver that shows pictures, where the
/// machine has one: nothing fails, and the picture can be drawn over at once.
#[test]
fn drivers_take_frames() -> Result<()> {
    let device = Devices::tested();
    let mut surface = match surface(&device) {
        Err(Error::Unavailable(_)) => return Ok(()),
        other => other?,
    };
    for (frame, size) in
        [[64, 64], [64, 64], [200, 100], [31, 77], [64, 64], [64, 64], [64, 64], [64, 64]].into_iter().enumerate()
    {
        let image = Image::new(&device, size[0], size[1])?;
        device.run(plain(&image, frame as u32 * 30), size)?;
        surface.show(&image)?;
        device.run(plain(&image, 0), size)?;
    }
    drop(surface);
    device.wait()
}
