//! What is known about a kernel before an engine compiles it.
//!
//! - [`Divergence`]: which values, loops and returns differ between the lanes of a subgroup.
//! - [`Uses`]: where values and variables are used, how values are computed, and between which
//!   numbers floats are (`ranges`).
//! - [`ByteFill`]: whether a loop does nothing but fill bytes.

mod divergence;
mod fill;
mod ranges;
mod uses;

pub(super) use divergence::{Divergence, Shape};
pub(super) use fill::ByteFill;
pub(super) use uses::{Span, Uses};

use crate::ir::Statement;

/// Tells the statements of a kernel apart, by where they are in memory. The kernel is borrowed
/// for as long as anything is known about it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct StatementKey(usize);

impl StatementKey {
    /// The kernel itself, which is around all statements.
    const KERNEL: Self = Self(0);

    fn of(statement: &Statement) -> Self {
        Self(std::ptr::from_ref(statement) as usize)
    }
}
