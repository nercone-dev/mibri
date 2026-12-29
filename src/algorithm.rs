//! Ready-made parallel algorithms. Each is a description of what to do that
//! records its kernels into a list of commands.

// Reductions, scans and sorts have two sets of kernels. Those for GPUs make many invocations work
// together. Those for processors have names that start with `long_`, see `LongLoops`.

mod luma;
mod matmul;
mod operation;
mod reduce;
mod run_length;
mod scan;
mod sort;

pub use luma::{Luma, PixelOrder, over_opaque};
pub use matmul::MatMul;
pub use operation::Operation;
pub use reduce::Reduce;
pub use run_length::RunLength;
pub use scan::Scan;
pub use sort::{Sort, SortKey};

use crate::buffer::Buffer;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::kernel::Element;

/// Lengths these algorithms can index with 32 bits.
struct Length;

impl Length {
    fn of<T: Element>(buffer: &Buffer<T>) -> Result<u32> {
        match u32::try_from(buffer.len()) {
            Ok(length) if length <= 1 << 31 => Ok(length),
            _ => Err(Error::Invalid("the algorithms take at most 2^31 elements".to_owned())),
        }
    }
}

/// Kernels for processors. One thread is good at a long piece of memory, and at
/// taking one step after the other: there, a workgroup is a single subgroup, or
/// a single invocation, which goes through many elements.
struct LongLoops;

impl LongLoops {
    /// Elements of a workgroup: enough to be worth starting, few enough to stay in
    /// a cache and to be shared evenly between threads.
    const BLOCK: u32 = 1 << 15;

    fn suit(device: &Device) -> bool {
        device.backend().target().long_loops
    }

    /// Elements of a workgroup, which are `short` in the kernels for GPUs.
    fn block_or(device: &Device, short: u32) -> u32 {
        if Self::suit(device) { Self::BLOCK } else { short }
    }
}
