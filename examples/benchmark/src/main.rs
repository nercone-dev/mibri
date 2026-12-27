//! Measures what each device of this machine reaches.
//!
//! ```bash
//! cargo run --release -p benchmark
//! ```
//!
//! The build script compiles the kernels for processors. `interpret` as an
//! argument measures the CPU without them.

mod benchmark;

use benchmark::Benchmark;
use mibri::{Device, DeviceOptions, Precompiled, Result};

static KERNELS: Precompiled = mibri::precompiled!();

fn main() -> Result<()> {
    let wanted = std::env::var("MIBRI_BACKEND").ok();
    let precompiled = if Benchmark::is_asked("interpret") { Vec::new() } else { vec![&KERNELS] };
    for info in Device::list() {
        if wanted.as_ref().is_some_and(|name| !name.eq_ignore_ascii_case(&info.backend.to_string())) {
            continue;
        }
        let device =
            Device::open(&info, DeviceOptions { precompiled: precompiled.clone(), ..DeviceOptions::default() })?;
        println!("{}: {}, subgroups of {}", info.backend, info.name, device.info().subgroup_size);
        Benchmark { device, is_rehearsal: false }.run()?;
    }
    Ok(())
}
