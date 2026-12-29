//! Compiles the kernels of the benchmark for processors.

#[allow(dead_code)]
#[path = "src/benchmark/mod.rs"]
mod benchmark;

use benchmark::Benchmark;
use mibri::{Precompiler, Result};

fn main() -> Result<()> {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/benchmark");
    let mut precompiler = Precompiler::for_build_script()?;
    for profile in precompiler.processors()? {
        precompiler.record(profile, |device| {
            Benchmark { device: device.clone(), alone: device.clone(), is_rehearsal: true }.run()
        })?;
    }
    precompiler.finish()
}
