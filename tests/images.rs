//! Pictures as arguments of kernels.

mod common;

use common::Devices;
use mibri::prelude::*;

#[kernel]
fn invert(source: &Image<Rgba8>, target: &mut Image<Rgba8>) {
    let id = Grid::id();
    let pixel = source.get(id.x, id.y);
    target.set(id.x, id.y, Vector4::of(255 - pixel.x, 255 - pixel.y, 255 - pixel.z, pixel.w));
}

/// The mean of each pixel and its eight neighbours, with the edge repeated.
#[kernel]
fn blur(source: &Image<f32>, target: &mut Image<f32>) {
    let id = Grid::id();
    let (x, y) = (id.x as i32, id.y as i32);
    let mut sum = 0.0f32;
    for dy in 0..3i32 {
        for dx in 0..3i32 {
            sum += source.nearest(x + dx - 1, y + dy - 1);
        }
    }
    target.set(id.x, id.y, sum / 9.0);
}

/// Each pixel of the target from the place of the source that lies under it.
#[kernel]
fn resize(source: &Image<Rgba8>, target: &mut Image<Rgba8>) {
    let id = Grid::id();
    let scale =
        Vector2::of(source.width() as f32 / target.width() as f32, source.height() as f32 / target.height() as f32);
    let place = Vector2::of((id.x as f32 + 0.5) * scale.x, (id.y as f32 + 0.5) * scale.y);
    target.set(id.x, id.y, Color::to_bytes(source.sample(place) * (1.0f32 / 255.0)));
}

#[kernel]
fn positions(target: &mut Image<u32>) {
    let id = Grid::id();
    // Twice as many columns as the picture has: the others are outside.
    target.set(id.x, id.y, id.y * 1000 + id.x + 1);
    target.set(id.x + target.width(), id.y, 7);
}

#[test]
fn kernels_read_and_write_pixels() -> mibri::Result<()> {
    let device = Devices::tested();
    let pixels: Vec<Rgba8> = (0..12u8).map(|i| Rgba8::new(i, 2 * i, 255 - i, 200)).collect();
    let source = Image::from_pixels(&device, 4, 3, &pixels)?;
    let target = Image::new(&device, 4, 3)?;
    device.run(invert(&source, &target), source.size())?;
    let expected: Vec<Rgba8> = pixels.iter().map(|p| Rgba8::new(255 - p.x, 255 - p.y, 255 - p.z, p.w)).collect();
    assert_eq!(target.read()?, expected);
    Ok(())
}

#[test]
fn positions_outside_of_a_picture_are_no_pixels_of_other_rows() -> mibri::Result<()> {
    let device = Devices::tested();
    let target = Image::<u32>::new(&device, 3, 4)?;
    device.run(positions(&target), [6, 5])?;
    let expected: Vec<u32> = (0..12).map(|i| i / 3 * 1000 + i % 3 + 1).collect();
    assert_eq!(target.read()?, expected);
    Ok(())
}

#[test]
fn neighbours_beyond_the_edge_are_the_edge() -> mibri::Result<()> {
    let device = Devices::tested();
    let pixels: Vec<f32> = (0..20).map(|i| (i * i % 7) as f32).collect();
    let source = Image::from_pixels(&device, 5, 4, &pixels)?;
    let target = Image::new(&device, 5, 4)?;
    device.run(blur(&source, &target), source.size())?;
    let at = |x: i32, y: i32| pixels[(y.clamp(0, 3) * 5 + x.clamp(0, 4)) as usize];
    let blurred = target.read()?;
    for y in 0..4 {
        for x in 0..5 {
            let mut sum = 0.0f32;
            for dy in 0..3 {
                for dx in 0..3 {
                    sum += at(x + dx - 1, y + dy - 1);
                }
            }
            // (GPUs may round quotients wrongly in the last places.)
            let difference = (blurred[(y * 5 + x) as usize] - sum / 9.0).abs();
            assert!(difference <= sum * 1.0e-7, "at {x}, {y}: off by {difference}");
        }
    }
    Ok(())
}

#[test]
fn a_picture_is_sampled_between_its_pixels() -> mibri::Result<()> {
    let device = Devices::tested();
    // Two columns, black and white: half the size gives their mean.
    let (black, white) = (Rgba8::new(0, 0, 0, 255), Rgba8::new(255, 255, 255, 255));
    let source = Image::from_pixels(&device, 2, 2, &[black, white, black, white])?;
    let half = Image::new(&device, 1, 1)?;
    device.run(resize(&source, &half), half.size())?;
    assert_eq!(half.read()?, [Rgba8::new(128, 128, 128, 255)]);
    // The same size gives the same picture.
    let same = Image::new(&device, 2, 2)?;
    device.run(resize(&source, &same), same.size())?;
    assert_eq!(same.read()?, source.read()?);
    // Twice the size: the columns at the edges keep their colours.
    let double = Image::new(&device, 4, 2)?;
    device.run(resize(&source, &double), double.size())?;
    let row: Vec<u8> = double.read()?[..4].iter().map(|pixel| pixel.x).collect();
    assert_eq!(row, [0, 64, 191, 255]);
    Ok(())
}

#[test]
fn a_picture_has_as_many_pixels_as_its_size_says() {
    let device = Devices::tested();
    assert!(Image::from_pixels(&device, 3, 3, &[0u8; 8]).is_err());
    assert!(Image::<u8>::new(&device, 1 << 20, 1 << 20).is_err());
}
