//! Programs for the processor.
//!
//! There are three ways to run a kernel, one for each [`Engine`](crate::Engine):
//!
//! - [`precompiled`]: it was written as Rust when the program was built, and the
//!   compiler of the program turned it into machine code
//!   ([`Precompiler`](crate::precompile::Precompiler)).
//! - `jit`: Cranelift makes machine code of it now. That takes the feature `jit`,
//!   a processor that Cranelift knows, and a system that lets programs make code.
//! - `interpreter`: it is gone through step by step, by code that is a part of
//!   this library.
//!
//! All of them run one subgroup at a time, and come back at each barrier until
//! every subgroup of the workgroup has come so far. [`ProcessorProgram`] is a kernel for any
//! of them, with the loop over the subgroups. What they share:
//!
//! - `analysis`: what is known about the values of a kernel.
//! - `machine`: what happens to a kernel before it becomes machine code. If its invocations need
//!   nothing of each other, one call goes through a whole row of workgroups.
//! - [`scalar`]: what each operation means for one lane.
//! - `tallies`: which buffers are only counted in, so that each thread can do so on its own.
//! - `tiles`: products of matrices.
//!
//! [`Processor`] says what the code is made for: this machine, or those that a program is
//! built for.

mod analysis;
mod host;
mod interpreter;
cfg_select! {
    all(
        feature = "jit",
        any(target_arch = "x86_64", target_arch = "aarch64"),
        target_endian = "little",
        target_pointer_width = "64",
        any(
            windows,
            target_os = "macos",
            target_os = "linux",
            target_os = "android",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "illumos"
        )
    ) => {
        mod jit;
    }
    _ => {
        #[path = "processor/jit/absent.rs"]
        mod jit;
    }
}
mod machine;
pub mod precompiled;
mod program;
pub mod scalar;
mod tallies;
mod tiles;

pub use host::{Instructions, Processor};
pub use precompiled::ProcessorCode;
pub use program::{Frame, ProcessorProgram};
pub use tallies::Tally;
