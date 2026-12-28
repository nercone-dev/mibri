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
//! every subgroup of the workgroup has come so far ([`ProcessorProgram`]). Machine
//! code goes through whole rows of workgroups at once if their invocations need
//! nothing of each other (`rows`). They
//! share what is known about the values of a kernel (`analysis`), what operations
//! mean for one lane ([`scalar`]) and the products of matrices (`tile`).

mod analysis;
mod host;
mod interpreter;
mod nothing;
mod rows;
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
pub mod precompiled;
mod program;
pub mod scalar;
mod tile;
mod uses;

pub use host::{Instructions, Processor};
pub use precompiled::ProcessorCode;
pub use program::{Frame, ProcessorProgram};
