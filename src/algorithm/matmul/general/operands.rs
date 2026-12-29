//! What a kernel of a [`Panel`] reads and writes.

use super::Panel;
use crate::algorithm::matmul::Part;
use crate::ir::CompareOp;
use crate::kernel::{Expr, Float, Flow, KernelType, Subgroup, Variable, View};

/// The factors of a [`Panel`], inside of its kernel.
pub(super) struct Factors<T: Float> {
    pub(super) a: View<T>,
    pub(super) b: View<T>,
    pub(super) part: <Part as KernelType>::Value,
    pub(super) panel: Panel,
    /// Where the workgroup starts in the part.
    pub(super) row: Expr<u32>,
    pub(super) column: Expr<u32>,
    /// Whether all rows and columns of the workgroup exist.
    pub(super) inside: bool,
}

impl<T: Float> Factors<T> {
    /// The elements of a factor from one on.
    pub(super) fn starting_at(factor: View<T>, start: Expr<u32>) -> View<T> {
        factor.slice(start.cast::<u64>(), factor.len())
    }

    pub(super) fn row(&self, row: Expr<u32>) -> Expr<u32> {
        let row = self.row + row;
        self.part.row + if self.inside { row } else { row.min(self.part.rows - 1) }
    }

    pub(super) fn column(&self, column: Expr<u32>) -> Expr<u32> {
        let column = self.column + column;
        self.part.column + if self.inside { column } else { column.min(self.part.columns - 1) }
    }

    /// The steps of the inner dimension that the subgroup takes.
    pub(super) fn inner(&self) -> (Expr<u32>, Expr<u32>) {
        let (from, to) = (self.part.from, self.part.to);
        if self.panel.parts == 1 {
            return (from, to);
        }
        // Whole blocks for all but the last.
        let lanes = Subgroup::size();
        let steps = ((to - from) / (lanes * self.panel.parts)) * lanes;
        let start = from + Subgroup::id() * steps;
        let is_last = Subgroup::id().compare(CompareOp::Eq, self.panel.parts - 1);
        (start, is_last.select::<u32>(to, start + steps))
    }

    pub(super) fn left<S: Float>(&self, row: Expr<u32>, k: Expr<u32>) -> Expr<S> {
        self.a.at(Part::place(self.panel.transposed[0], row, k, self.part.a_stride)).get().cast::<S>()
    }

    pub(super) fn right<S: Float>(&self, k: Expr<u32>, column: Expr<u32>) -> Expr<S> {
        self.b.at(Part::place(self.panel.transposed[1], k, column, self.part.b_stride)).get().cast::<S>()
    }
}

/// Where the sums of a [`Panel`] go.
pub(super) struct Output<O: Float> {
    pub(super) c: View<O>,
    pub(super) part: <Part as KernelType>::Value,
    pub(super) accumulate: bool,
    /// As in [`Factors`].
    pub(super) row: Expr<u32>,
    pub(super) column: Expr<u32>,
    pub(super) inside: bool,
}

impl<O: Float> Output<O> {
    /// Writes a sum, if the place exists.
    pub(super) fn write<S: Float>(&self, row: Expr<u32>, column: Expr<u32>, sum: Expr<S>) {
        let (row, column) = (self.row + row, self.column + column);
        let exists = if self.inside {
            true.constant()
        } else {
            row.compare(CompareOp::Lt, self.part.rows) & column.compare(CompareOp::Lt, self.part.columns)
        };
        Flow::if_then(exists, || {
            let place = self.c.at((self.part.row + row) * self.part.c_stride + self.part.column + column);
            let sum = if self.accumulate { place.get().cast::<S>() + sum } else { sum };
            place.set(sum.cast::<O>());
        });
    }
}
