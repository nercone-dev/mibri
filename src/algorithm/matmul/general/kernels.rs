//! The kernels of products without matrix units.

use super::Panel;
use super::operands::{Factors, Output};
use crate::algorithm::matmul::{MatMul, MatrixViews};
use crate::ir::CompareOp;
use crate::kernel::{Expr, Float, Flow, Group, KernelType, Local, Subgroup, Variable, View};

impl MatMul {
    /// Lanes are columns of the output. All of them need the same elements of
    /// `a`: each lane loads those for one step of the inner dimension, and gives
    /// them to the others when it is their turn.
    pub(super) fn outer_kernel<T: Float, O: Float, S: Float>(panel: Panel) {
        let (lane, lanes) = (Subgroup::lane(), Subgroup::size());
        let shared = Self::room_for_parts::<S>(panel, lanes);
        Self::in_panels::<T, O>(panel, lanes * panel.columns, |factors, output| {
            let rows: Vec<_> = (0..panel.rows).map(|row| factors.row(row.constant())).collect();
            let sums = Self::sums::<S>(rows.len(), panel.columns as usize);
            // What is the same in all lanes is where a part of the matrix starts,
            // and only what differs is an index: GPUs add these two while they
            // load.
            let first_column = factors.column(0u32.constant());
            let columns: Vec<_> = (0..panel.columns)
                .map(|i| lane + i * lanes)
                .map(|column| if factors.inside { column } else { factors.column(column) - first_column })
                .collect();
            let right = |k: Expr<u32>| -> Vec<_> {
                let line = Factors::starting_at(factors.b, k * factors.part.b_stride + first_column);
                columns.iter().map(|column| line.at(*column).get().cast::<S>()).collect()
            };
            let (from, to) = factors.inner();
            let blocks = (to - from) / lanes;
            Flow::for_each(Flow::range::<u32>(0, blocks), |block: Expr<u32>| {
                let first = from + block * lanes;
                let own = |row: &Expr<u32>| {
                    if panel.transposed[0] {
                        return factors.left::<S>(*row, first + lane);
                    }
                    Factors::starting_at(factors.a, *row * factors.part.a_stride + first).at(lane).get().cast::<S>()
                };
                let own: Vec<_> = rows.iter().map(own).collect();
                for step in 0..lanes {
                    let left: Vec<_> = own.iter().map(|own| Subgroup::shuffle(*own, step)).collect();
                    Self::add_products(&sums, &left, &right(first + step));
                }
            });
            Flow::for_each(Flow::range::<u32>(from + blocks * lanes, to), |k: Expr<u32>| {
                let left: Vec<_> = rows.iter().map(|row| factors.left::<S>(*row, k)).collect();
                Self::add_products(&sums, &left, &right(k));
            });
            let sums: Vec<_> = sums.iter().flatten().map(|sum| sum.get()).collect();
            // Each lane has sums of its own, which the subgroups add up.
            let sums = Self::add_parts(panel, shared, &sums, lanes);
            Flow::if_then(Subgroup::id().compare(CompareOp::Eq, 0), || {
                for (n, sum) in (0u32..).zip(sums) {
                    let (row, i) = (n / panel.columns, n % panel.columns);
                    output.write(row.constant(), lane + i * lanes, sum);
                }
            });
        });
    }

    /// Lanes are steps of the inner dimension, and add up what they have at the
    /// end.
    pub(super) fn inner_kernel<T: Float, O: Float, S: Float>(panel: Panel) {
        let (lane, lanes) = (Subgroup::lane(), Subgroup::size());
        let shared = Self::room_for_parts::<S>(panel, 1);
        Self::in_panels::<T, O>(panel, panel.columns, |factors, output| {
            let rows: Vec<_> = (0..panel.rows).map(|row| factors.row(row.constant())).collect();
            let columns: Vec<_> = (0..panel.columns).map(|column| factors.column(column.constant())).collect();
            let sums = Self::sums::<S>(rows.len(), columns.len());
            let step = |k: Expr<u32>| {
                let left: Vec<_> = rows.iter().map(|row| factors.left::<S>(*row, k)).collect();
                let right: Vec<_> = columns.iter().map(|column| factors.right::<S>(k, *column)).collect();
                Self::add_products(&sums, &left, &right);
            };
            let (from, to) = factors.inner();
            let blocks = (to - from) / lanes;
            // For a matrix-vector product there are few independent loads
            // in one step. Issue several together, in the same sum order.
            let unroll = if panel.rows == 1 || panel.columns == 1 { 4 } else { 1 };
            let runs = blocks / unroll;
            Flow::for_each(Flow::range::<u32>(0, runs), |run: Expr<u32>| {
                let first = from + run * (unroll * lanes) + lane;
                for i in 0..unroll {
                    step(first + i * lanes);
                }
            });
            if unroll > 1 {
                Flow::for_each(Flow::range::<u32>(runs * unroll, blocks), |block: Expr<u32>| {
                    step(from + block * lanes + lane);
                });
            }
            // Compare before adding the lane. The final index can wrap.
            let end = from + blocks * lanes;
            Flow::if_then(lane.compare(CompareOp::Lt, to - end), || step(end + lane));
            let sums: Vec<_> = sums.iter().flatten().map(|sum| Subgroup::add(sum.get())).collect();
            let sums = Self::add_parts(panel, shared, &sums, 1);
            let first = Subgroup::id().compare(CompareOp::Eq, 0) & lane.compare(CompareOp::Eq, 0);
            Flow::if_then(first, || {
                for (n, sum) in (0u32..).zip(sums) {
                    let (row, column) = (n / panel.columns, n % panel.columns);
                    output.write(row.constant(), column.constant(), sum);
                }
            });
        });
    }

    /// Lanes are columns of the output, a block of the inner dimension at a
    /// time that stays in the caches of a processor.
    pub(super) fn processor_kernel<T: Float, O: Float, S: Float>(panel: Panel) {
        let [lanes, ..] = Local::size();
        Self::in_panels::<T, O>(panel, lanes * panel.columns, |factors, output| {
            let part = factors.part;
            let rows: Vec<_> = (0..panel.rows).map(|row| factors.row(row.constant())).collect();
            let columns: Vec<_> = (0..panel.columns).map(|i| factors.column(Local::index() + i * lanes)).collect();
            let sums = Self::sums::<S>(rows.len(), columns.len());
            Flow::for_each(Flow::range::<u32>(part.from, part.to), |k: Expr<u32>| {
                let right: Vec<_> = columns.iter().map(|column| factors.right::<S>(k, *column)).collect();
                let left: Vec<_> = rows.iter().map(|row| factors.left::<S>(*row, k)).collect();
                Self::add_products(&sums, &left, &right);
            });
            for (row, sums) in (0u32..).zip(&sums) {
                for (i, sum) in (0u32..).zip(sums) {
                    output.write(row.constant(), Local::index() + i * lanes, sum.get());
                }
            }
        });
    }

    /// Takes the arguments of a kernel that computes `width` columns with a
    /// workgroup, and calls `body` for the workgroup's rows and columns, once
    /// for the inside of the matrix and once for its edge. There the last row
    /// and column are computed again instead of what does not exist.
    fn in_panels<T: Float, O: Float>(panel: Panel, width: u32, body: impl Fn(&Factors<T>, &Output<O>)) {
        let MatrixViews { part, a, b, c } = MatrixViews::<T, O>::parameters();
        let group = Group::id();
        let (row, column) = (group.y() * panel.rows, group.x() * width);
        let run = |inside: bool| {
            let factors = Factors { a, b, part, panel, row, column, inside };
            body(&factors, &Output { c, part, accumulate: panel.accumulate, row, column, inside });
        };
        // (The end of the block may not fit into 32 bits.)
        let inside = (part.rows - row).compare(CompareOp::Ge, panel.rows)
            & (part.columns - column).compare(CompareOp::Ge, width);
        Flow::if_else(inside, || run(true), || run(false));
    }

    fn sums<S: Float>(rows: usize, columns: usize) -> Vec<Vec<<S as KernelType>::Place>> {
        let zero = || Flow::variable(S::from_f64(0.0).constant());
        (0..rows).map(|_| (0..columns).map(|_| zero()).collect()).collect()
    }

    /// `sums += left * right`, for a column of `a` and a row of `b`.
    fn add_products<S: Float>(sums: &[Vec<<S as KernelType>::Place>], left: &[Expr<S>], right: &[Expr<S>]) {
        for (left, sums) in left.iter().zip(sums) {
            for (right, sum) in right.iter().zip(sums) {
                sum.set(sum.get() + *left * *right);
            }
        }
    }

    /// Memory for [`add_parts`](Self::add_parts), if there is something to add. The
    /// kernels ask for it once, although they describe the product twice.
    fn room_for_parts<S: Float>(panel: Panel, lanes: u32) -> Option<View<S>> {
        (panel.parts > 1).then(|| Group::shared(panel.parts * panel.rows * panel.columns * lanes))
    }

    /// Adds up what the subgroups of a workgroup have, each of the first `lanes`
    /// lanes for itself. The first subgroup gets the result.
    fn add_parts<S: Float>(panel: Panel, shared: Option<View<S>>, sums: &[Expr<S>], lanes: u32) -> Vec<Expr<S>> {
        let Some(shared) = shared else { return sums.to_vec() };
        let count = sums.len() as u32;
        let place = |part: Expr<u32>, n: u32| (part * count + n) * lanes + Subgroup::lane();
        let takes_part = Subgroup::lane().compare(CompareOp::Lt, lanes);
        Flow::if_then(takes_part, || {
            for (n, sum) in (0u32..).zip(sums) {
                shared.at(place(Subgroup::id(), n)).set(*sum);
            }
        });
        Group::barrier();
        let totals: Vec<_> = sums.iter().map(|sum| Flow::variable(*sum)).collect();
        Flow::if_then(takes_part & Subgroup::id().compare(CompareOp::Eq, 0), || {
            for part in 1..panel.parts {
                for (n, total) in (0u32..).zip(&totals) {
                    total.set(total.get() + shared.at(place(part.constant(), n)).get());
                }
            }
        });
        totals.iter().map(|total| total.get()).collect()
    }
}
