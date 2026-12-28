//! Products without matrix units.

use super::{MatMul, Part};
use crate::buffer::Buffer;
use crate::commands::{Commands, Dispatch};
use crate::device::DeviceKind;
use crate::error::Result;
use crate::ir::{CompareOp, Stage};
use crate::kernel::{Expr, Float, Flow, Group, KernelType, Language, Local, Shader, Subgroup, Variable, View};
use crate::program::Invocation;

/// Which elements of the output a kernel of [`MatMul`] computes at a time.
#[derive(Clone, Copy, Debug)]
struct Panel {
    rows: u32,
    columns: u32,
    transposed: [bool; 2],
    accumulate: bool,
    /// Subgroups that share the inner dimension.
    parts: u32,
}

impl MatMul {
    /// Rows of `c` that a subgroup of a processor computes at a time, and
    /// columns for each lane.
    const ROWS: u32 = 4;
    const COLUMNS: u32 = 2;
    /// The most rows and columns that a kernel for GPUs holds the sums of in
    /// each lane.
    const WIDE: u32 = 8;
    /// Fewer subgroups than this leave a part of a GPU idle.
    const BUSY: u32 = 1024;
    /// Rows of `b` that are read at a time on processors with caches.
    pub(super) const CACHED: u32 = 256;

    pub(super) fn general<T: Float, O: Float, S: Float>(
        &self,
        commands: &mut Commands,
        part: Part,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let info = commands.device().info();
        let (lanes, is_processor) = (info.subgroup_size, info.kind == DeviceKind::CPU);
        let is_reused = part.rows > Self::ROWS && part.columns > lanes * Self::COLUMNS;
        if is_processor && T::SCALAR.size() < S::SCALAR.size() && is_reused {
            return self.widened::<T, O, S>(commands, part, a, b, c);
        }
        // Lanes stand for neighbours in memory. In `b` these are columns of the
        // output, or steps of the inner dimension if it is transposed; for a few
        // columns only the latter gives all lanes something to do.
        let along_inner = self.transposed[1] || part.columns < lanes;
        let most = |length: u32, most: u32| length.checked_next_power_of_two().map_or(most, |n| n.min(most));
        let (rows, columns) = match (is_processor, along_inner) {
            // Read a whole cache line or more per row of a large right
            // factor. Each accumulator has a separate dependency chain.
            (true, false) if part.rows == 1 && part.columns >= lanes * 64 => (1, 8),
            (true, true) if part.rows == 1 => (1, most(part.columns, 4)),
            (false, true) if part.rows == 1 => (1, most(part.columns, 2)),
            (false, true) if part.columns == 1 => (most(part.rows, 2), 1),
            (true, true) => (most(part.rows, Self::ROWS), most(part.columns, Self::COLUMNS)),
            (true, false) => (most(part.rows, Self::ROWS), Self::COLUMNS),
            (false, true) => (most(part.rows, Self::WIDE), most(part.columns, Self::WIDE)),
            (false, false) => (most(part.rows, Self::WIDE), Self::WIDE / 2),
        };
        // Sums between the steps are kept in `c`, which has to hold them.
        let keeps = O::SCALAR.size() >= S::SCALAR.size();
        let step = if is_processor && keeps && is_reused { Self::CACHED } else { part.to };
        let width = if along_inner { columns } else { lanes * columns };
        let groups = [part.columns.div_ceil(width), part.rows.div_ceil(rows), 1];
        // A few rows of the output are too little work for all of a GPU, unless
        // several subgroups share it.
        let parts = if is_processor {
            1
        } else {
            let missing = Self::BUSY / groups[0].saturating_mul(groups[1]).clamp(1, Self::BUSY);
            // What `add_parts` needs for each of them.
            let sums = rows * columns * if along_inner { 1 } else { lanes } * S::SCALAR.size();
            let room = (info.max_workgroup_invocations / lanes).min(info.max_shared_memory / sums);
            1 << missing.min(room).min(Self::WIDE).min((part.to - part.from) / (lanes * 2)).max(1).ilog2()
        };
        for from in (part.from..part.to).step_by(step as usize) {
            let accumulate = self.accumulate || from > part.from;
            let part = Part { from, to: part.to.min(from.saturating_add(step)), ..part };
            let panel = Panel { rows, columns, transposed: self.transposed, accumulate, parts };
            let mut kernel = Invocation::new(Stage::Compute, "matmul", concat!(module_path!(), "::matmul"));
            kernel.workgroup(lanes * parts);
            kernel.constant(&(T::SCALAR, O::SCALAR, panel, along_inner));
            Self::arguments(&mut kernel, part, a, b, c);
            kernel.body(move || {
                let body = || match (along_inner, is_processor) {
                    (true, _) => Self::inner_kernel::<T, O, S>(panel),
                    (false, true) => Self::processor_kernel::<T, O, S>(panel),
                    (false, false) => Self::outer_kernel::<T, O, S>(panel),
                };
                // SAFETY: the matrices are inside of the buffers.
                unsafe { Language::unchecked(body) }
            });
            commands.dispatch(kernel, Dispatch::Groups(groups))?;
        }
        Ok(())
    }

    /// Where an element of a factor is, by its row and column in the product.
    pub(super) fn place(transposed: bool, row: Expr<u32>, column: Expr<u32>, stride: Expr<u32>) -> Expr<u32> {
        if transposed { column * stride + row } else { row * stride + column }
    }

    /// Takes the arguments of a kernel that computes `width` columns with a
    /// workgroup, and calls `body` for the workgroup's rows and columns, once
    /// for the inside of the matrix and once for its edge. There the last row
    /// and column are computed again instead of what does not exist.
    fn panels<T: Float, O: Float>(panel: Panel, width: u32, body: impl Fn(&Factors<T>, &Output<O>)) {
        let part = Shader::argument::<Part>();
        let a = View::<T>::parameter(crate::ir::Access::Read);
        let b = View::<T>::parameter(crate::ir::Access::Read);
        let c = View::<O>::parameter(crate::ir::Access::ReadWrite);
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

    /// Lanes are columns of the output, a block of the inner dimension at a
    /// time that stays in the caches of a processor.
    fn processor_kernel<T: Float, O: Float, S: Float>(panel: Panel) {
        let [lanes, ..] = Local::size();
        Self::panels::<T, O>(panel, lanes * panel.columns, |factors, output| {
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
                    output.write(row.constant(), Local::index() + i * lanes, sum.get(), true.constant());
                }
            }
        });
    }

    /// Lanes are columns of the output. All of them need the same elements of
    /// `a`: each lane loads those for one step of the inner dimension, and gives
    /// them to the others when it is their turn.
    fn outer_kernel<T: Float, O: Float, S: Float>(panel: Panel) {
        let (lane, lanes) = (Subgroup::lane(), Subgroup::size());
        let shared = Self::room_for_parts::<S>(panel, lanes);
        Self::panels::<T, O>(panel, lanes * panel.columns, |factors, output| {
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
                let line = Factors::part(factors.b, k * factors.part.b_stride + first_column);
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
                    Factors::part(factors.a, *row * factors.part.a_stride + first).at(lane).get().cast::<S>()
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
                    output.write(row.constant(), lane + i * lanes, sum, true.constant());
                }
            });
        });
    }

    /// Lanes are steps of the inner dimension, and add up what they have at the
    /// end.
    fn inner_kernel<T: Float, O: Float, S: Float>(panel: Panel) {
        let (lane, lanes) = (Subgroup::lane(), Subgroup::size());
        let shared = Self::room_for_parts::<S>(panel, 1);
        Self::panels::<T, O>(panel, panel.columns, |factors, output| {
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
                    output.write(row.constant(), column.constant(), sum, true.constant());
                }
            });
        });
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

/// The factors of a [`Panel`], inside of its kernel.
struct Factors<T: Float> {
    a: View<T>,
    b: View<T>,
    part: <Part as KernelType>::Value,
    panel: Panel,
    /// Where the workgroup starts in the part.
    row: Expr<u32>,
    column: Expr<u32>,
    /// Whether all rows and columns of the workgroup exist.
    inside: bool,
}

impl<T: Float> Factors<T> {
    /// The elements of a factor from one on.
    fn part(factor: View<T>, start: Expr<u32>) -> View<T> {
        factor.slice(start.cast::<u64>(), factor.len())
    }

    fn row(&self, row: Expr<u32>) -> Expr<u32> {
        let row = self.row + row;
        self.part.row + if self.inside { row } else { row.min(self.part.rows - 1) }
    }

    fn column(&self, column: Expr<u32>) -> Expr<u32> {
        let column = self.column + column;
        self.part.column + if self.inside { column } else { column.min(self.part.columns - 1) }
    }

    /// The steps of the inner dimension that the subgroup takes.
    fn inner(&self) -> (Expr<u32>, Expr<u32>) {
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

    fn left<S: Float>(&self, row: Expr<u32>, k: Expr<u32>) -> Expr<S> {
        self.a.at(MatMul::place(self.panel.transposed[0], row, k, self.part.a_stride)).get().cast::<S>()
    }

    fn right<S: Float>(&self, k: Expr<u32>, column: Expr<u32>) -> Expr<S> {
        self.b.at(MatMul::place(self.panel.transposed[1], k, column, self.part.b_stride)).get().cast::<S>()
    }
}

/// Where the sums of a [`Panel`] go.
struct Output<O: Float> {
    c: View<O>,
    part: <Part as KernelType>::Value,
    accumulate: bool,
    row: Expr<u32>,
    column: Expr<u32>,
    inside: bool,
}

impl<O: Float> Output<O> {
    /// Writes a sum, if `condition` holds and the place exists.
    fn write<S: Float>(&self, row: Expr<u32>, column: Expr<u32>, sum: Expr<S>, condition: Expr<bool>) {
        let (row, column) = (self.row + row, self.column + column);
        let mut condition = condition;
        if !self.inside {
            condition = condition
                & row.compare(CompareOp::Lt, self.part.rows)
                & column.compare(CompareOp::Lt, self.part.columns);
        }
        Flow::if_then(condition, || {
            let place = self.c.at((self.part.row + row) * self.part.c_stride + self.part.column + column);
            let sum = if self.accumulate { place.get().cast::<S>() + sum } else { sum };
            place.set(sum.cast::<O>());
        });
    }
}
