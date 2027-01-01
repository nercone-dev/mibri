//! What is the WebGPU backend's own. Runs in a browser (`.docs/testing.md`).
#![cfg(all(feature = "webgpu", target_arch = "wasm32"))]

use mibri::algorithm::{Fold, Reduce};
use mibri::backend::idle::IdleBackend;
use mibri::backend::webgpu::Page;
use mibri::compile::Format;
use mibri::precompile::{Code, Precompiled};
use mibri::prelude::*;
use mibri::system::Blocking;
use mibri::{Engine, Engines, Error, Profile, Result, Surface, Window};
use std::cell::Cell;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

fn opened(engines: Engines, precompiled: Vec<&'static Precompiled>) -> Result<Device> {
    Device::with_backend(BackendKind::WebGPU, DeviceOptions { engines, precompiled, ..DeviceOptions::default() })
}

fn device() -> Result<Device> {
    opened(Engines::ALL, Vec::new())
}

#[kernel]
fn add(a: &[u32], b: &[u32], out: &mut [u32]) {
    let i = Grid::id().x;
    out[i] = a[i] + b[i];
}

/// The kernel `add` as a build script compiles it, with a source that `change` makes.
fn compiled(change: impl FnOnce(String) -> String) -> Result<&'static Precompiled> {
    let (profile, kernels) = (Profile::webgpu(), Arc::new(Mutex::new(Vec::new())));
    let idle = Device::from_backend(Box::new(IdleBackend::new(profile.info, profile.target, kernels.clone())));
    idle.run(add(&idle.buffer(4)?, &idle.buffer(4)?, &idle.buffer(4)?), 4)?;
    let kernel = &kernels.lock().expect("no thread panics")[0];
    let source = String::from_utf8(Format::WGSL.write(kernel, "")?).expect("WGSL is text");
    let table = vec![(Format::WGSL.fingerprint(kernel).0, Code::Bytes(change(source).leak().as_bytes()))];
    // SAFETY: the code is what the kernel was compiled to, or is refused by the browser.
    Ok(Box::leak(Box::new(unsafe { Precompiled::new(table.leak()) })))
}

#[test]
fn kernels_that_came_with_the_program_are_used() -> Result<()> {
    let device = opened(Engines::only(Engine::Precompiled), vec![compiled(|source| source)?])?;
    let (a, b, out) = (device.buffer_from(&[1u32, 2, 3])?, device.buffer_from(&[10u32, 20, 30])?, device.buffer(3)?);
    device.run(add(&a, &b, &out), 3)?;
    assert_eq!(out.read()?, [11, 22, 33]);
    // Buffers in one memory need a module of their own, which may not be written now.
    assert!(matches!(device.run(add(&a, &b, &a), 3), Err(Error::Compile(_))));
    assert!(matches!(a.fill(1), Err(Error::Compile(_))));
    Ok(())
}

/// The browser compiles later than `run` returns, and whoever waits is told.
#[test]
fn what_the_browser_refuses_is_an_error_of_compiling() -> Result<()> {
    let device = opened(Engines::ALL, vec![compiled(|source| source.replace("let v", "nonsense v"))?])?;
    let values = device.buffer_from(&[1u32, 2])?;
    let out = device.buffer(2)?;
    let _ = device.run(add(&values, &values.slice(..), &out), 2);
    let other = device.buffer_from(&[1u32, 2])?;
    let _ = device.run(add(&values, &other, &out), 2);
    let told = out.read();
    assert!(matches!(told, Err(Error::Compile(_))), "{told:?}");
    Ok(())
}

/// Copies of every length at every place in a word leave everything around them.
#[test]
fn bytes_are_copied_to_and_from_any_place() -> Result<()> {
    let device = device()?;
    for start in 0..6usize {
        for length in 0..11usize {
            let buffer = device.buffer_from(&[0xeeu8; 19])?;
            let part = buffer.slice(start..start + length);
            let bytes: Vec<u8> = (1..=length as u8).collect();
            part.write(&bytes)?;
            assert_eq!(part.read()?, bytes);
            let mut expected = [0xeeu8; 19];
            expected[start..start + length].copy_from_slice(&bytes);
            assert_eq!(buffer.read()?, expected, "{length} bytes at {start}");
        }
    }
    Ok(())
}

#[kernel]
fn double(values: &mut [u8]) {
    let i = Grid::id().x;
    values[i] = values[i] * 2;
}

/// Runs are collected, and copies still come between those before and after them.
#[test]
fn copies_keep_their_place_between_runs() -> Result<()> {
    let device = device()?;
    let (one, other) = (device.buffer_from(&[1u8; 7])?, device.buffer_from(&[1u8; 7])?);
    device.run(double(&one), 7)?;
    other.slice(2..5).write(&[5, 6, 7])?;
    device.run(double(&other), 7)?;
    one.slice(1..2).write(&[50])?;
    device.run(double(&one), 7)?;
    other.slice(..1).write(&[9])?;
    assert_eq!(one.read()?, [4, 100, 4, 4, 4, 4, 4]);
    assert_eq!(other.read()?, [9, 2, 10, 12, 14, 2, 2]);
    Ok(())
}

/// Neighbours that store to parts of one word do not disturb each other.
#[test]
fn neighbours_store_to_one_word() -> Result<()> {
    #[kernel]
    fn number(bytes: &mut [u8], shorts: &mut [i16], parts: &mut [Vector4<u8>]) {
        let i = Grid::id().x;
        bytes[i] = (i * 7) as u8;
        shorts[i] = -(i as i16);
        // (Three parts of an element alone do not fill its word.)
        parts[i].x = i as u8;
        parts[i].w = (i + 1) as u8;
    }
    let device = device()?;
    let (bytes, shorts) = (device.buffer::<u8>(10_001)?, device.buffer::<i16>(10_001)?);
    let parts = device.buffer_from(&vec![Vector4::<u8>::new(1, 2, 3, 4); 10_001])?;
    device.run(number(&bytes, &shorts, &parts), 10_001)?;
    assert!(bytes.read()?.iter().enumerate().all(|(i, value)| *value == (i * 7) as u8));
    assert!(shorts.read()?.iter().enumerate().all(|(i, value)| *value == -(i as i16)));
    assert!(parts.read()?.iter().enumerate().all(|(i, value)| *value == Vector4::new(i as u8, 2, 3, (i + 1) as u8)));
    Ok(())
}

/// One memory as integers with and without a sign, with the operations that differ.
#[test]
fn signed_and_unsigned_limits_share_a_memory() -> Result<()> {
    #[kernel]
    fn limits(signed: &mut [i32], unsigned: &mut [i32]) {
        let i = Grid::id().x;
        signed.atomic_min(0, 50 - i as i32);
        signed.atomic_max(1, i as i32 - 50);
        unsigned.atomic_add(0, 1);
    }
    #[kernel]
    fn plain(values: &mut [u32]) {
        let i = Grid::id().x;
        values.atomic_max(0, i);
        values.atomic_min(1, i + 7);
    }
    let device = device()?;
    let all = device.buffer_from(&[0i32, 0, 0])?;
    device.run(limits(&all.slice(..2), &all.slice(2..)), 1000)?;
    assert_eq!(all.read()?, [50 - 999, 999 - 50, 1000]);
    let values = device.buffer_from(&[0u32, u32::MAX])?;
    device.run(plain(&values), 1000)?;
    assert_eq!(values.read()?, [999, 7]);
    Ok(())
}

/// Futures end without anybody who waits for them in the program.
#[test]
fn futures_read_what_was_computed_before() -> Result<()> {
    let result = Rc::new(Cell::new(None));
    let place = result.clone();
    Page::spawn(async move {
        let work = async {
            let device = Device::with_backend_async(BackendKind::WebGPU, DeviceOptions::default()).await?;
            let values = device.buffer_from(&(0..1000u32).collect::<Vec<_>>())?;
            device.run(add(&values, &values, &values), 1000)?;
            device.wait_async().await?;
            let image = Image::from_buffer(values.slice(..4), 2, 2)?;
            assert_eq!(image.read_async().await?, [0, 2, 4, 6]);
            Reduce::fold_async(&values, Fold::Sum).await
        };
        place.set(Some(work.await));
    });
    let device = device()?;
    for _ in 0..1000 {
        if let Some(sum) = result.take() {
            assert_eq!(sum?, 999_000);
            return Ok(());
        }
        // (Each round gives the page time.)
        let buffer = device.buffer::<u32>(1)?;
        Blocking::wait(buffer.read_async())?;
    }
    panic!("the future never ended");
}

#[test]
fn a_number_of_no_canvas_is_an_error() -> Result<()> {
    let device = device()?;
    // SAFETY: there is no window.
    let surface = unsafe { Surface::new(&device, Window::Canvas { number: u32::MAX }, true) };
    let shown = surface.and_then(|mut surface| surface.show(&Image::new(&device, 2, 2)?));
    assert!(matches!(shown, Err(Error::Invalid(_))), "{shown:?}");
    Ok(())
}

/// A future may wake itself, or wait for something that is not of Mibri.
#[test]
fn waiting_ends_when_a_future_is_woken() -> Result<()> {
    let mut rounds = 0;
    let again = std::future::poll_fn(|context| {
        rounds += 1;
        context.waker().wake_by_ref();
        if rounds < 5 { std::task::Poll::Pending } else { std::task::Poll::Ready(Ok(rounds)) }
    });
    assert_eq!(Blocking::wait(again)?, 5);
    // Another future of the page ends this one.
    let (done, waker) = (Rc::new(Cell::new(false)), Rc::new(Cell::new(None::<std::task::Waker>)));
    let (ended, woken) = (done.clone(), waker.clone());
    Page::spawn(async move {
        let device = Device::with_backend_async(BackendKind::WebGPU, DeviceOptions::default()).await.expect("a device opens");
        // Here the page calls, and nothing may wait.
        let refused = device.buffer::<u32>(1).and_then(|buffer| buffer.read());
        assert!(matches!(refused, Err(Error::Unavailable(_))), "{refused:?}");
        ended.set(true);
        if let Some(waker) = woken.take() {
            waker.wake();
        }
    });
    Blocking::wait(std::future::poll_fn(|context| {
        waker.set(Some(context.waker().clone()));
        if done.get() { std::task::Poll::Ready(Ok(())) } else { std::task::Poll::Pending }
    }))
}

/// Rows, columns and grids that are narrow in any direction.
#[test]
fn narrow_grids_run_every_position_once() -> Result<()> {
    #[kernel]
    fn visit(visits: &mut [u32]) {
        let (id, size) = (Grid::id(), Grid::size());
        visits.atomic_add((id.z * size.y + id.y) * size.x + id.x, 1);
    }
    let device = device()?;
    for size in [[1, 1000, 1], [1, 1, 1000], [3, 500, 2], [2, 3, 300], [1000, 3, 3], [15, 17, 1], [7, 9, 5], [17, 16, 1], [8, 8, 4]] {
        let visits = device.buffer::<u32>(size.iter().product::<u32>() as usize)?;
        device.run(visit(&visits), size)?;
        assert!(visits.read()?.iter().all(|count| *count == 1), "{size:?}");
    }
    Ok(())
}

/// The arrays of WGSL have words for small elements.
#[test]
fn arrays_that_are_too_large_as_words_are_refused_at_once() -> Result<()> {
    #[kernel]
    fn table(out: &mut [u8], #[constant] large: bool) {
        let i = Grid::id().x;
        out[i] = if large { Array::<u8, 8192>::filled(3)[i] } else { Array::<u8, 2048>::filled(3)[i] };
    }
    let device = device()?;
    let out = device.buffer::<u8>(4)?;
    assert!(matches!(device.run(table(&out, true), 4), Err(Error::Compile(_))));
    device.run(table(&out, false), 4)?;
    assert_eq!(out.read()?, [3; 4]);
    Ok(())
}
