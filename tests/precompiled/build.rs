//! Compiles the random kernels of the first seeds, the kernels of `src/lib.rs` and
//! those of the algorithms with the tests: for the processor, for Metal and Vulkan,
//! and some for the GPU of AMD whose architecture `MIBRI_HIP` names (`gfx1200`).

#[allow(dead_code)]
#[path = "../common/algorithms.rs"]
mod algorithms;
#[allow(dead_code)]
#[path = "src/lib.rs"]
mod kernels;
#[allow(dead_code)]
#[path = "../common/random.rs"]
mod random;

use mibri::{Precompiler, Profile, Result};
use random::{Abilities, Comparison};

fn main() -> Result<()> {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/lib.rs");
    println!("cargo::rerun-if-changed=../common/random.rs");
    println!("cargo::rerun-if-changed=../common/algorithms.rs");
    let mut precompiler = Precompiler::for_build_script()?;
    // No GPU is needed here: the kernels for them are written, not run.
    for profile in [Profile::processor(), Profile::metal(), Profile::vulkan(true, true)] {
        precompiler.record(&profile, |device| {
            for seed in 0..kernels::SEEDS {
                Comparison::run(device, seed, Abilities::of(device), false)?;
            }
            kernels::rehearse(device)?;
            algorithms::Work::run(device, device.info().float64).map(drop)
        })?;
    }
    println!("cargo::rerun-if-env-changed=MIBRI_HIP");
    if let Ok(architecture) = std::env::var("MIBRI_HIP") {
        // (Few: each takes ROCm's compiler a fifth of a second.)
        precompiler.record(&Profile::hip(&architecture), |device| {
            for seed in 0..kernels::HIP_SEEDS {
                Comparison::run(device, seed, Abilities::of(device), false)?;
            }
            kernels::rehearse(device)
        })?;
    }
    precompiler.finish()
}
