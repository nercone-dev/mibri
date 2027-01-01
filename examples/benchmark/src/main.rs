//! Measures the devices and engines of this machine.
//!
//! ```bash
//! cargo run --release -p mibri-benchmark
//! ```

mod kernels;

use kernels::Work;
use mibri::{BackendKind, Device, DeviceOptions, Engine, Engines, Result};
use std::time::Instant;

mibri::precompiled!(static KERNELS);

/// The least time of some runs, in milliseconds, and what the last run gave.
fn measure(mut work: impl FnMut() -> Result<f64>) -> Result<(f64, f64)> {
    let mut best = f64::INFINITY;
    let mut result = 0.0;
    let started = Instant::now();
    for _ in 0..20 {
        let start = Instant::now();
        result = work()?;
        best = best.min(start.elapsed().as_secs_f64() * 1000.0);
        if started.elapsed().as_secs_f64() > 0.7 {
            break;
        }
    }
    Ok((best, result))
}

/// Opens a device, and runs a small kernel for the first time: what a program
/// waits for when it starts. Gives both times in milliseconds.
fn start(open: impl FnOnce() -> Result<Device>) -> Result<(Device, f64, f64)> {
    let begin = Instant::now();
    let device = open()?;
    let opened = begin.elapsed();
    let begin = Instant::now();
    let _ = Work::Saxpy.run(&device, 16)?;
    Ok((device, opened.as_secs_f64() * 1000.0, begin.elapsed().as_secs_f64() * 1000.0))
}

fn main() -> Result<()> {
    let mut devices = Vec::new();
    println!("The start: opening the device, and the first small kernel");
    let mut add = |name: String, open: &dyn Fn() -> Result<Device>| match start(open) {
        Ok((device, opened, first)) => {
            println!("  {opened:9.3} ms {first:9.3} ms  {name}");
            devices.push((name, device));
        }
        Err(error) => println!("          -            -     {name}: {error}"),
    };
    // One thread shows what the code of a kernel is worth next to plain Rust.
    let single = DeviceOptions { precompiled: vec![&KERNELS], threads: Some(1), ..DeviceOptions::default() };
    add("cpu, Precompiled, one thread".to_owned(), &|| Device::with_backend(BackendKind::CPU, single.clone()));
    for engine in [Engine::Precompiled, Engine::JIT, Engine::Interpreter] {
        let options =
            DeviceOptions { engines: Engines::only(engine), precompiled: vec![&KERNELS], ..DeviceOptions::default() };
        add(format!("cpu, {engine:?}"), &|| Device::with_backend(BackendKind::CPU, options.clone()));
    }
    for info in Device::list().into_iter().filter(|info| info.backend != BackendKind::CPU) {
        add(format!("{}, {}", info.backend, info.name), &|| Device::open(&info, DeviceOptions::default()));
    }

    for work in Work::all() {
        println!("\n{work:?}, {}", work.size());
        let mut plain = work.plain();
        let (time, expected) = measure(|| Ok(plain()))?;
        println!("  {time:9.3} ms  plain Rust on one thread");
        for (name, device) in &devices {
            let outcome = work.run(device, work.size()).and_then(measure);
            match outcome {
                Ok((time, result)) => {
                    let same = result == expected;
                    let note = if same { "" } else { "  (another result than plain Rust!)" };
                    println!("  {:9.3} ms  {name}{note}", time);
                }
                Err(error) => println!("          -     {name}: {error}"),
            }
        }
    }
    Ok(())
}
