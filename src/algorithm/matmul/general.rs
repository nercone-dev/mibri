//! Products without matrix units.
//!
//! A workgroup computes a panel, some neighbouring rows and columns of the output. What its lanes
//! stand for makes three kernels of it, see [`Lanes`].

mod kernels;
mod operands;

use super::{MatMul, Matrices, Part};
use crate::commands::{Commands, Dispatch};
use crate::device::{DeviceInfo, DeviceKind};
use crate::error::Result;
use crate::invocation::Invocation;
use crate::ir::Stage;
use crate::kernel::{Float, Language};

/// Neighbours in memory that the lanes of a subgroup take.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Lanes {
    /// Steps of the inner dimension, whose products are added up at the end.
    Inner,
    /// Columns of the output, on GPUs.
    Outer,
    /// Columns of the output, on processors: a block of the inner dimension at a time.
    Processor,
}

/// Which elements of the output a kernel of [`MatMul`] computes at a time.
#[derive(Clone, Copy, Debug)]
struct Panel {
    lanes: Lanes,
    rows: u32,
    /// Columns of the output, for each lane if lanes are columns.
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
        matrices: Matrices<'_, T, O>,
    ) -> Result<()> {
        let info = commands.device().info();
        let (lanes, is_processor) = (info.subgroup_size, info.kind == DeviceKind::CPU);
        let is_reused = part.rows > Self::ROWS && part.columns > lanes * Self::COLUMNS;
        if is_processor && T::SCALAR.size() < S::SCALAR.size() && is_reused {
            return self.widened::<T, O, S>(commands, part, matrices);
        }
        let mut panel = self.panel(info, part);
        let width = if panel.lanes == Lanes::Inner { panel.columns } else { lanes * panel.columns };
        let groups = [part.columns.div_ceil(width), part.rows.div_ceil(panel.rows), 1];
        if !is_processor {
            panel.parts = Self::parts(info, groups, part, panel.rows * width * S::SCALAR.size());
        }
        // Sums between the steps are kept in `c`, which has to hold them.
        let keeps = O::SCALAR.size() >= S::SCALAR.size();
        let step = if is_processor && keeps && is_reused { Self::CACHED } else { part.to };
        let first = part.from;
        for from in (first..part.to).step_by(step as usize) {
            let part = Part { from, to: part.to.min(from.saturating_add(step)), ..part };
            let panel = Panel { accumulate: self.accumulate || from > first, ..panel };
            let mut kernel = Invocation::new(Stage::Compute, "matmul", concat!(module_path!(), "::matmul"));
            kernel.workgroup(lanes * panel.parts);
            kernel.constant(&(T::SCALAR, O::SCALAR, panel));
            matrices.bind(&mut kernel, part);
            kernel.body(move || {
                let body = || match panel.lanes {
                    Lanes::Inner => Self::inner_kernel::<T, O, S>(panel),
                    Lanes::Outer => Self::outer_kernel::<T, O, S>(panel),
                    Lanes::Processor => Self::processor_kernel::<T, O, S>(panel),
                };
                // SAFETY: the matrices are inside of the buffers.
                unsafe { Language::unchecked(body) }
            });
            commands.dispatch(kernel, Dispatch::Groups(groups))?;
        }
        Ok(())
    }

    /// The panel for a part of the product, without [`parts`](Self::parts).
    fn panel(&self, info: &DeviceInfo, part: Part) -> Panel {
        let (lanes, is_processor) = (info.subgroup_size, info.kind == DeviceKind::CPU);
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
        let lanes = match (along_inner, is_processor) {
            (true, _) => Lanes::Inner,
            (false, true) => Lanes::Processor,
            (false, false) => Lanes::Outer,
        };
        Panel { lanes, rows, columns, transposed: self.transposed, accumulate: self.accumulate, parts: 1 }
    }

    /// How many subgroups share the inner dimension. A few rows of the output are too little work for
    /// all of a GPU otherwise. Each of them takes `sums` bytes for [`add_parts`](Self::add_parts).
    fn parts(info: &DeviceInfo, groups: [u32; 3], part: Part, sums: u32) -> u32 {
        let lanes = info.subgroup_size;
        let missing = Self::BUSY / groups[0].saturating_mul(groups[1]).clamp(1, Self::BUSY);
        let room = (info.max_workgroup_invocations / lanes).min(info.max_shared_memory / sums);
        1 << missing.min(room).min(Self::WIDE).min((part.to - part.from) / (lanes * 2)).max(1).ilog2()
    }
}
