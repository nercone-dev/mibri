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
    numbers: u32,
    is_optimized: bool,
}

impl ProcessorCode {
    /// `context_size` and `numbers` are those of the [`RustSource`], and `is_optimized` says whether the compiler optimizes the function: otherwise it needs much
    /// more stack.
    ///
    /// # Safety
    ///
    /// The function is what [`RustWriter`] wrote for the kernel that it is used
    /// for, and the numbers what it told.
    pub const unsafe fn new(
        run: unsafe fn(&Frame, u32) -> u32,
        context_size: u32,
        numbers: u32,
        is_optimized: bool,
    ) -> Self {
        Self { run, context_size, numbers, is_optimized }
    }

    /// Bytes of stack that the function may take. Without optimization each value has a place, and
    /// so has each that lies between the functions which it is made of. That was some 400 bytes with
    /// eight lanes for arithmetic, and 1600 for reading memory at another place in each lane. With
    /// it, values are there that find no register.
    pub(super) const fn stack(&self) -> usize {
        self.numbers as usize * 4 * if self.is_optimized { 4 } else { 64 }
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
