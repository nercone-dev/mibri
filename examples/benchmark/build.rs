//! Compiles the kernels of the benchmark with it: the program is gone through
//! once, on a device that computes nothing.

#[allow(dead_code)]
#[path = "src/kernels.rs"]
mod kernels;

use mibri::{Precompiler, Profile, Result};

fn main() -> Result<()> {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/kernels.rs");
    let mut precompiler = Precompiler::for_build_script()?;
    precompiler.record(&Profile::processor(), |device| {
        // Sizes do not matter here, only which kernels are asked for.
        kernels::Work::all().iter().try_for_each(|work| work.run(device, 16).map(drop))
    })?;
    precompiler.finish()
}
