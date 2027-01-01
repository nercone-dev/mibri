//! Random kernels on the tested device, compared with the reference.

mod common;

use common::Devices;
use common::random::Comparison;

/// The seeds of this run: `MIBRI_SEEDS=first..last`, or the first few hundred.
fn seeds() -> std::ops::Range<u64> {
    let named = std::env::var("MIBRI_SEEDS").ok();
    let named = named.as_deref().and_then(|seeds| seeds.split_once(".."));
    let parsed = named.and_then(|(first, last)| Some(first.parse().ok()?..last.parse().ok()?));
    parsed.unwrap_or(0..300)
}

#[test]
fn random_kernels_give_what_the_reference_gives() {
    let wrong = Comparison::check(&Devices::tested(), &Devices::reference(), seeds());
    assert!(wrong.is_empty(), "the kernels of these seeds differ from the reference: {wrong:?}");
}

/// The engine that makes machine code has to run every one of them, and not leave
/// some to the interpreter.
#[cfg(all(
    feature = "jit",
    any(target_arch = "aarch64", target_arch = "arm", target_arch = "riscv32", target_arch = "riscv64", target_arch = "x86", target_arch = "x86_64")
))]
#[test]
fn the_jit_runs_random_kernels() {
    let wrong = Comparison::check(&Devices::processor(mibri::Engine::JIT), &Devices::reference(), seeds());
    assert!(wrong.is_empty(), "the kernels of these seeds differ from the reference, or were refused: {wrong:?}");
}

/// Prints the kernel of the seed that `MIBRI_SHOW` names, as Rust for processors.
#[test]
fn show_a_kernel() {
    let Some(seed) = std::env::var("MIBRI_SHOW").ok().and_then(|seed| seed.parse().ok()) else { return };
    let mut kernel = common::random::Kernel::recorded(seed, common::random::Abilities::ALL);
    kernel.lower(&mibri::ir::Target::processor());
    println!("{}", mibri::compile::rust::Writer::write(&kernel, "kernel").expect("kernels for rows become Rust"));
}
