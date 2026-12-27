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
use mibri::{Device, DeviceOptions, Engine, Engines, Precompiled, Result};

static KERNELS: Precompiled = mibri::precompiled!();

fn main() -> Result<()> {
    let wanted = std::env::var("MIBRI_BACKEND").ok();
    let asked = Engine::ALL.into_iter().find(|engine| Benchmark::is_asked(&engine.to_string().to_lowercase()));
    let engines = asked.map_or(Engines::ALL, Engines::only);
    for info in Device::list() {
        if wanted.as_ref().is_some_and(|name| !name.eq_ignore_ascii_case(&info.backend.to_string())) {
            continue;
        }
        let device =
            Device::open(&info, DeviceOptions { precompiled: vec![&KERNELS], engines, ..DeviceOptions::default() })?;
        println!("{}: {}, subgroups of {}", info.backend, info.name, device.info().subgroup_size);
        Benchmark { device, is_rehearsal: false }.run()?;
    }
    Ok(())
}
