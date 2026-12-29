//! Measures what each device of this machine reaches.
//!
//! ```bash
//! cargo run --release -p benchmark
//! ```
//!
//! The build script compiles the kernels for processors. `precompiled`, `jit` or
//! `interpreter` as an argument measures only this engine.

mod benchmark;

use benchmark::Benchmark;
use mibri::{BackendKind, Device, DeviceOptions, Engine, Engines, Error, Result};

mibri::precompiled!(static KERNELS);

fn main() -> Result<()> {
    Benchmark::check_arguments()?;
    let wanted = std::env::var("MIBRI_BACKEND").ok().filter(|name| !name.is_empty());
    let mut is_measured = false;
    let asked = Engine::ALL.into_iter().find(|engine| Benchmark::is_asked(&engine.to_string().to_lowercase()));
    let engines = asked.map_or(Engines::ALL, Engines::only);
    for info in Device::list() {
        if wanted.as_ref().is_some_and(|name| !name.eq_ignore_ascii_case(&info.backend.to_string())) {
            continue;
        }
        // (The build script only compiles for processors, and nothing else interprets.)
        if info.backend != BackendKind::CPU && asked.is_some_and(|engine| engine != Engine::JIT) {
            continue;
        }
        let options = DeviceOptions { precompiled: vec![&KERNELS], engines, ..DeviceOptions::default() };
        let device = Device::open(&info, options.clone())?;
        let alone = match info.backend {
            BackendKind::CPU => Device::open(&info, DeviceOptions { threads: Some(1), ..options })?,
            _ => device.clone(),
        };
        is_measured = true;
        println!("{}: {}, subgroups of {}", info.backend, info.name, device.info().subgroup_size);
        Benchmark { device, alone, is_rehearsal: false }.run()?;
    }
    if is_measured { Ok(()) } else { Err(Error::Unavailable("no device was found for these arguments".to_owned())) }
}
