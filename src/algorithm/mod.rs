//! Algorithms that are written as kernels: every device runs them, with the same
//! results.
//!
//! Each works in a few passes over chunks of a fixed size, so that floats are added
//! in the same order everywhere; that order is said with each algorithm. What an
//! algorithm writes shares no elements with what it reads.
//!
//! [`crate::Buffer::fill`] and [`crate::Buffer::copy_from`] belong here too.

mod histogram;
mod matrix;
mod permute;
mod reduce;
mod scan;
mod sequence;
mod sort;

pub use histogram::Histogram;
pub use matrix::Matrix;
pub use permute::Permute;
pub use reduce::{Fold, Reduce};
pub use scan::Scan;
pub use sequence::{Products, Sequence};
pub use sort::{Key, Order, Sort};

use crate::device::Buffer;
use crate::error::{Error, Result};
use crate::kernel::KernelType;

/// The checks that the algorithms share.
struct Check;

impl Check {
    /// Refuses a buffer that is written and shares elements with another one.
    fn apart<T: KernelType, U: KernelType>(written: &Buffer<T>, other: &Buffer<U>) -> Result<()> {
        match written.overlaps(other) {
            true => Err(Error::Invalid("a buffer that is written shares elements with another one".to_owned())),
            false => Ok(()),
        }
    }

    /// Refuses two lengths that differ.
    fn same(what: &str, length: usize, other: usize) -> Result<()> {
        match length == other {
            true => Ok(()),
            false => Err(Error::Invalid(format!("{what} have {length} and {other} elements"))),
        }
    }
}
