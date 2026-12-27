//! Kernels that the compiler of a program turned into machine code.
//!
//! [`RustWriter`] writes a kernel as Rust when the program is built, and what it
//! writes is made of [`lanes`]. The program then has a [`ProcessorCode`] for it.

pub mod lanes;
mod source;
pub mod vectors;

pub use source::{RustSource, RustWriter};

use super::Frame;
use std::fmt;

/// A function that runs a subgroup of a kernel from a state on, 0 at first, and
/// gives the state at the next barrier, or 0 at the end.
#[derive(Clone, Copy)]
pub struct ProcessorCode {
    run: unsafe fn(&Frame, u32) -> u32,
    context_size: u32,
    is_optimized: bool,
}

impl ProcessorCode {
    /// `is_optimized` says whether the compiler optimizes the function: otherwise it needs much
    /// more stack.
    ///
    /// # Safety
    ///
    /// The function is what [`RustWriter`] wrote for the kernel that it is used
    /// for, and `context_size` what it told.
    pub const unsafe fn new(run: unsafe fn(&Frame, u32) -> u32, context_size: u32, is_optimized: bool) -> Self {
        Self { run, context_size, is_optimized }
    }

    pub(super) const fn is_optimized(&self) -> bool {
        self.is_optimized
    }

    pub(super) const fn context_size(&self) -> u32 {
        self.context_size
    }

    /// # Safety
    ///
    /// As for [`ProcessorProgram::run`](super::ProcessorProgram::run).
    pub(super) unsafe fn run(&self, frame: &Frame, state: u32) -> u32 {
        // SAFETY: passed on to the caller.
        unsafe { (self.run)(frame, state) }
    }
}

impl fmt::Debug for ProcessorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProcessorCode").field("context_size", &self.context_size).finish_non_exhaustive()
    }
}
