//! Products of matrices.

use super::Length;
use crate::buffer::Buffer;
use crate::commands::{Commands, Dispatch};
use crate::device::{BackendKind, Device, DeviceKind};
use crate::error::{Error, Result};
use crate::ir::{Builder, CompareOp, Scalar, Stage, TileShape};
use crate::kernel::{
    Expr, Float, Flow, Global, Group, KernelType, Language, Local, Number, Shader, Subgroup, Tile, Variable, View,
};
use crate::program::Invocation;
use mibri_macros::kernel;

/// What the kernels of [`MatMul`] have to know: sizes, strides, and the part
/// of the output they compute.
#[repr(C)]
#[derive(Clone, Copy, Debug, mibri_macros::KernelType)]
struct Part {
    a_stride: u32,
    b_stride: u32,
    c_stride: u32,
    row: u32,
    column: u32,
    rows: u32,
    columns: u32,
    /// The range of the inner dimension.
    from: u32,
    to: u32,
}

/// The matrix product `c = a * b`, with matrices stored row after row.
///
/// Uses the matrix units of the device where it has any ([`Tile`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatMul {
    /// Rows of `a` and `c`.
    pub rows: u32,
    /// Columns of `a` and rows of `b`.
    pub inner: u32,
    /// Columns of `b` and `c`.
    pub columns: u32,
    /// Elements from a row to the next, for `a`, `b` and `c`.
    pub strides: [u32; 3],
    /// Whether `a` and `b` are stored column after column. Their strides are
    /// then the elements from a column to the next.
    pub transposed: [bool; 2],
    /// Adds the product to what `c` holds instead of replacing it.
    pub accumulate: bool,
}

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
    /// The same for subgroups with matrix units.
    const MANY: u32 = 256;
    /// Tiles a subgroup computes, along both axes of `c`.
    const TILES: u32 = 2;
    /// The same for a thread of a processor, at most.
    const CACHED_TILES: u32 = 4;
    /// The part of a product that whole tiles have to cover on a processor.
    const COVERED: f64 = 0.75;
    /// Workgroups that the threads of a processor can share evenly.
    const SHARED: u32 = 64;
    /// Rows of `b` that are read at a time on processors with caches.
    const CACHED: u32 = 256;
    /// Rows of `a` that are widened at a time, see [`widened`](Self::widened).
    const WIDENED: u32 = 512;

    /// Matrices without gaps between their rows.
    pub const fn new(rows: u32, inner: u32, columns: u32) -> Self {
        Self { rows, inner, columns, strides: [inner, columns, columns], transposed: [false; 2], accumulate: false }
    }

    /// Says that `a` or `b` is stored column after column, without gaps
    /// between the columns. Set other [`strides`](Self::strides) after this.
    ///
    /// Weights of neural networks are often stored so that `x * W` needs
    /// `b` this way: `MatMul::new(tokens, inputs, outputs).transposed(false, true)`
    /// takes the row of weights for each output.
    pub const fn transposed(self, a: bool, b: bool) -> Self {
        let a_stride = if a { self.rows } else { self.inner };
        let b_stride = if b { self.inner } else { self.columns };
        Self { transposed: [a, b], strides: [a_stride, b_stride, self.strides[2]], ..self }
    }

    /// How many elements lie between the starts of two rows (or columns, if transposed) of `a`, `b` and `c`.
    pub const fn strides(self, a: u32, b: u32, c: u32) -> Self {
        Self { strides: [a, b, c], ..self }
    }

    /// Adds the product to what `c` holds, instead of replacing it.
    pub const fn accumulate(self) -> Self {
        Self { accumulate: true, ..self }
    }

    /// Sums are computed with at least 32 bits, except in matrix units that
    /// only have 16.
    pub fn record<T: Float, O: Float>(
        &self,
        commands: &mut Commands,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let stored = |rows, columns, transposed| if transposed { (columns, rows) } else { (rows, columns) };
        let (a_rows, a_columns) = stored(self.rows, self.inner, self.transposed[0]);
        let (b_rows, b_columns) = stored(self.inner, self.columns, self.transposed[1]);
        let sizes = [
            (a_rows, a_columns, self.strides[0], a.len()),
            (b_rows, b_columns, self.strides[1], b.len()),
            (self.rows, self.columns, self.strides[2], c.len()),
        ];
        for ((rows, columns, stride, length), name) in sizes.into_iter().zip(["a", "b", "c"]) {
            let end = rows.saturating_sub(1) as u64 * stride as u64 + columns as u64;
            if rows == 0 || columns == 0 || stride < columns {
                return Err(Error::Invalid(format!("the matrix {name} has rows of no or too many elements")));
            }
            if end > length as u64 || end > u32::MAX as u64 {
                return Err(Error::Invalid(format!("the matrix {name} does not fit into its buffer or 2^32 elements")));
            }
        }
        if c.overlaps(a) || c.overlaps(b) {
            return Err(Error::Invalid("a product cannot be written over its factors".to_owned()));
        }
        // A packed column vector is also one contiguous row. Make this
        // explicit so the compiler sees unit stride along the inner axis,
        // even when the other factor has padding between its rows.
        let mut product = *self;
        if self.columns == 1 && !self.transposed[1] && self.strides[1] == 1 {
            product.transposed[1] = true;
            product.strides[1] = self.inner;
        }
        if self.rows == 1 && self.transposed[0] && self.strides[0] == 1 {
            product.transposed[0] = false;
            product.strides[0] = self.inner;
        }
        commands.together(|commands| product.parts(commands, a, b, c))
    }

    /// Divides the product between the kernels.
    fn parts<T: Float, O: Float>(
        &self,
        commands: &mut Commands,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let [a_stride, b_stride, c_stride] = self.strides;
        let (rows, columns) = (self.rows, self.columns);
        let whole = Part { a_stride, b_stride, c_stride, row: 0, column: 0, rows, columns, from: 0, to: self.inner };
        let device = commands.device().clone();
        let target = device.backend().target();
        let alignment = target.tile_alignment as u64;
        let is_aligned = |shape: &TileShape| {
            // From one tile to the next, along both axes and in both factors.
            let steps = [shape.rows, shape.inner, shape.columns, a_stride, b_stride];
            let starts = [a.pointer().address(), b.pointer().address()];
            steps.iter().map(|n| *n as u64 * T::SCALAR.size() as u64).chain(starts).all(|n| n.is_multiple_of(alignment))
        };
        let fits = |shape: &&TileShape| shape.a == T::SCALAR && shape.b == T::SCALAR && is_aligned(shape);
        let mut shapes: Vec<_> = target.tiles.iter().filter(fits).copied().collect();
        // The most precise sums, of the largest tiles.
        let precise = shapes.iter().map(|shape| shape.accumulator.size()).max();
        shapes.retain(|shape| Some(shape.accumulator.size()) == precise && shape.inner <= self.inner);
        shapes.sort_by_key(|shape| std::cmp::Reverse(shape.rows * shape.inner * shape.columns));
        // Prefer complete coverage for short batches. A 12-row tile
        // would leave a second kernel to compute the last four of 16.
        if device.info().kind == DeviceKind::CPU && rows <= 16 {
            shapes.sort_by_key(|s| rows % s.rows);
        }
        self.cover(commands, &shapes, whole, a, b, c)
    }

    /// Computes a part of the output: as much as possible with whole tiles of
    /// the first shape, and what is left at the edges with the shapes after it,
    /// or without any.
    fn cover<T: Float, O: Float>(
        &self,
        commands: &mut Commands,
        shapes: &[TileShape],
        part: Part,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let Some((shape, smaller)) = shapes.split_first() else {
            return match T::SCALAR {
                Scalar::F64 => self.general::<T, O, f64>(commands, part, a, b, c),
                _ => self.general::<T, O, f32>(commands, part, a, b, c),
            };
        };
        // Several tiles share what is loaded for them, if that leaves enough
        // subgroups to do. A single one is still better than none.
        let lengths = [(part.rows, shape.rows), (part.columns, shape.columns)];
        let tiles = if commands.device().info().kind == DeviceKind::CPU {
            // One thread takes many, as it has a cache for them, if there are
            // enough for all threads.
            let tiles = |most: u32| lengths.map(|(length, tile)| (length / tile).clamp(1, most));
            let groups = |[down, across]: [u32; 2]| {
                (part.rows / (shape.rows * down)).saturating_mul(part.columns / (shape.columns * across))
            };
            let is_enough = |tiles: &[u32; 2]| groups(*tiles) >= Self::SHARED;
            (2..=Self::CACHED_TILES).rev().map(tiles).find(is_enough).unwrap_or([1; 2])
        } else {
            let [down, across] = lengths.map(|(length, tile)| length / (tile * Self::TILES));
            let is_large = down.saturating_mul(across) >= Self::MANY;
            [down, across].map(|count| if is_large && count > 0 { Self::TILES } else { 1 })
        };
        // Not every device has room for the sums of the largest.
        let is_direct = Self::stores_tiles(commands.device(), O::SCALAR, shape);
        let has_room = |[down, across]: &[u32; 2]| {
            let sums = (shape.rows * down) as u64 * (shape.columns * across) as u64;
            is_direct || sums * shape.accumulator.size() as u64 <= commands.device().info().max_shared_memory as u64
        };
        let Some(tiles) = [tiles, [1, tiles[1]], [tiles[0], 1], [1; 2]].into_iter().find(has_room) else {
            return self.cover(commands, smaller, part, a, b, c);
        };
        let (height, width) = (shape.rows * tiles[0], shape.columns * tiles[1]);
        let inside = Part { rows: part.rows / height * height, columns: part.columns / width * width, ..part };
        // A processor is not that much slower without tiles, and loses more time
        // where large edges are left.
        let work = |part: Part, inner: u32| part.rows as f64 * part.columns as f64 * inner as f64;
        let covered = work(inside, part.to / shape.inner * shape.inner) / work(part, part.to);
        let is_worth_it = commands.device().info().kind != DeviceKind::CPU || covered >= Self::COVERED;
        if inside.rows == 0 || inside.columns == 0 || !is_worth_it {
            return self.cover(commands, smaller, part, a, b, c);
        }
        // What is left of the inner dimension is added to `c`, if that holds the
        // sums as they are. Otherwise the tile kernel does it, element by
        // element.
        let end =
            if O::SCALAR.size() >= shape.accumulator.size() { part.to / shape.inner * shape.inner } else { part.to };
        let main = Part { to: end, ..inside };
        match shape.accumulator {
            Scalar::F16 => self.tiled::<T, O, half::f16>(commands, *shape, tiles, main, a, b, c)?,
            Scalar::F32 => self.tiled::<T, O, f32>(commands, *shape, tiles, main, a, b, c)?,
            other => return Err(Error::Invalid(format!("tiles with sums of {other:?}"))),
        }
        if end < part.to {
            self.accumulate().cover(commands, &[], Part { from: end, ..inside }, a, b, c)?;
        }
        // The edges: with smaller tiles, or with fewer of the only ones.
        let shapes = if smaller.is_empty() { shapes } else { smaller };
        if inside.columns < part.columns {
            let (column, columns) = (part.column + inside.columns, part.columns - inside.columns);
            self.cover(commands, shapes, Part { column, columns, ..part }, a, b, c)?;
        }
        if inside.rows < part.rows {
            let (row, rows) = (part.row + inside.rows, part.rows - inside.rows);
            self.cover(commands, shapes, Part { row, rows, columns: inside.columns, ..part }, a, b, c)?;
        }
        Ok(())
    }

    /// Whether tiles are stored to `c` themselves. Sums that it can hold as they
    /// are need no way through shared memory. The lanes of AMD's and NVIDIA's units
    /// hold columns, though: written from there, products took up to twice as long
    /// as with whole rows.
    fn stores_tiles(device: &Device, output: Scalar, shape: &TileShape) -> bool {
        output == shape.accumulator && matches!(device.info().backend, BackendKind::Metal | BackendKind::CPU)
    }

    fn arguments<T: Float, O: Float>(kernel: &mut Invocation, part: Part, a: &Buffer<T>, b: &Buffer<T>, c: &Buffer<O>) {
        kernel.data(&part);
        kernel.buffer(a, crate::ir::Access::Read);
        kernel.buffer(b, crate::ir::Access::Read);
        kernel.buffer(c, crate::ir::Access::ReadWrite);
    }

    fn general<T: Float, O: Float, S: Float>(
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

    /// The product on processors, which compute with `S` only and take several
    /// steps to make one from a `T`. The general kernel would do that each time
    /// it uses an element. Here it is done before, for as much at a time as
    /// stays in the caches.
    fn widened<T: Float, O: Float, S: Float>(
        &self,
        commands: &mut Commands,
        part: Part,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let device = commands.device().clone();
        let keeps = O::SCALAR.size() >= S::SCALAR.size();
        let (rows, inner) = (part.rows.min(Self::WIDENED), (part.to - part.from).min(Self::CACHED));
        let left = Length::scratch::<S>(&device, rows * inner)?;
        let right = Length::scratch::<S>(&device, inner * part.columns)?;
        let sums = if keeps { None } else { Some(Length::scratch::<S>(&device, rows * part.columns)?) };
        for row in (0..part.rows).step_by(Self::WIDENED as usize) {
            let rows = Self::WIDENED.min(part.rows - row);
            let first = (part.row + row) as usize * part.c_stride as usize + part.column as usize;
            let c = c.slice(first..);
            for from in (part.from..part.to).step_by(Self::CACHED as usize) {
                let inner = Self::CACHED.min(part.to - from);
                let start = |transposed: bool, row: u32, column: u32, stride: u32| {
                    let (line, place) = if transposed { (column, row) } else { (row, column) };
                    line as usize * stride as usize + place as usize
                };
                let [a_turned, b_turned] = self.transposed;
                let first = start(a_turned, part.row + row, from, part.a_stride);
                let size = if a_turned { [rows, inner] } else { [inner, rows] };
                commands.dispatch(Self::widen(&a.slice(first..), part.a_stride, size[0], &left), size)?;
                let a_stride = size[0];
                let first = start(b_turned, from, part.column, part.b_stride);
                let size = if b_turned { [inner, part.columns] } else { [part.columns, inner] };
                commands.dispatch(Self::widen(&b.slice(first..), part.b_stride, size[0], &right), size)?;
                let b_stride = size[0];
                let accumulate = (keeps && self.accumulate) || from > part.from;
                let part = Part {
                    a_stride,
                    b_stride,
                    c_stride: if keeps { part.c_stride } else { part.columns },
                    row: 0,
                    column: 0,
                    rows,
                    columns: part.columns,
                    from: 0,
                    to: inner,
                };
                let product = Self { accumulate, ..*self };
                match &sums {
                    None => product.general::<S, O, S>(commands, part, &left, &right, &c)?,
                    Some(sums) => product.general::<S, S, S>(commands, part, &left, &right, sums)?,
                }
            }
            if let Some(sums) = &sums {
                commands.dispatch(Self::narrow(self.accumulate, sums, &c, part.c_stride), [part.columns, rows])?;
            }
        }
        Ok(())
    }

    /// Copies rows that are `stride` elements apart to rows of `width`.
    #[kernel]
    fn widen<T: Float, S: Float>(from: &[T], stride: u32, width: u32, to: &mut [S]) {
        let id = Global::id();
        to[id.y * width + id.x] = from[id.y * stride + id.x].cast::<S>();
    }

    /// Writes sums without gaps between their rows to rows that are `stride`
    /// elements apart, or adds them.
    #[kernel]
    fn narrow<O: Float, S: Float>(#[constant] accumulate: bool, sums: &[S], to: &mut [O], stride: u32) {
        let id = Global::id();
        let sum = sums[id.y * Global::size().x + id.x];
        let place = id.y * stride + id.x;
        to[place] = if accumulate { to[place].cast::<S>() + sum } else { sum }.cast::<O>();
    }

    /// Where an element of a factor is, by its row and column in the product.
    fn place(transposed: bool, row: Expr<u32>, column: Expr<u32>, stride: Expr<u32>) -> Expr<u32> {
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

    fn tiled<T: Float, O: Float, S: Float>(
        &self,
        commands: &mut Commands,
        shape: TileShape,
        tiles: [u32; 2],
        part: Part,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let (accumulate, transposed) = (self.accumulate, self.transposed);
        let is_direct = Self::stores_tiles(commands.device(), O::SCALAR, &shape);
        let mut kernel = Invocation::new(Stage::Compute, "matmul_tiles", concat!(module_path!(), "::matmul_tiles"));
        kernel.workgroup(commands.device().info().subgroup_size);
        kernel.constant(&(shape, tiles, O::SCALAR, transposed, accumulate, is_direct));
        Self::arguments(&mut kernel, part, a, b, c);
        // SAFETY: the matrices are inside of the buffers.
        kernel.body(move || unsafe {
            Language::unchecked(|| {
                if is_direct {
                    Self::direct_kernel::<T, S>(shape, tiles, transposed, accumulate);
                } else {
                    Self::tile_kernel::<T, O, S>(shape, tiles, transposed, accumulate);
                }
            })
        });
        let groups = [part.columns / (shape.columns * tiles[1]), part.rows / (shape.rows * tiles[0]), 1];
        commands.dispatch(kernel, Dispatch::Groups(groups))?;
        Ok(())
    }

    /// Adds the products of whole tiles to `sums`, for the output from `row` and
    /// `column` on.
    fn add_tiles<T: Float, S: Float>(
        shape: TileShape,
        transposed: [bool; 2],
        [a, b]: [View<T>; 2],
        part: <Part as KernelType>::Value,
        [row, column]: [Expr<u32>; 2],
        sums: &[Vec<Tile<S>>],
    ) {
        /// # Safety
        ///
        /// As for [`Tile::load`].
        unsafe fn load<T: Number>(
            tile: Tile<T>,
            from: View<T>,
            transposed: bool,
            row: Expr<u32>,
            column: Expr<u32>,
            stride: Expr<u32>,
        ) {
            let start = MatMul::place(transposed, row, column, stride);
            // SAFETY: the caller vouches for it.
            unsafe {
                if transposed { tile.load_transposed(from, start, stride) } else { tile.load(from, start, stride) }
            }
        }
        let whole = part.to / shape.inner;
        Flow::for_each(Flow::range::<u32>(0, whole), |step: Expr<u32>| {
            let k = step * shape.inner;
            let left: Vec<_> = (0..sums.len()).map(|_| Tile::<T>::a(shape)).collect();
            let right: Vec<_> = (0..sums[0].len()).map(|_| Tile::<T>::b(shape)).collect();
            for (i, tile) in (0..).zip(&left) {
                // SAFETY: whole tiles lie inside of the matrices.
                unsafe { load(*tile, a, transposed[0], row + i * shape.rows, k, part.a_stride) };
            }
            for (i, tile) in (0..).zip(&right) {
                // SAFETY: as above.
                unsafe { load(*tile, b, transposed[1], k, column + i * shape.columns, part.b_stride) };
            }
            for (left, sums) in left.iter().zip(sums) {
                for (right, sum) in right.iter().zip(sums) {
                    sum.add_product(*left, *right);
                }
            }
        });
    }

    /// The tile kernel where `c` holds sums as the matrix units make them.
    fn direct_kernel<T: Float, S: Float>(shape: TileShape, tiles: [u32; 2], transposed: [bool; 2], accumulate: bool) {
        let part = Shader::argument::<Part>();
        let a = View::<T>::parameter(crate::ir::Access::Read);
        let b = View::<T>::parameter(crate::ir::Access::Read);
        let c = View::<S>::parameter(crate::ir::Access::ReadWrite);
        let group = Group::id();
        let row = part.row + group.y() * (shape.rows * tiles[0]);
        let column = part.column + group.x() * (shape.columns * tiles[1]);
        let place =
            |i: usize, j: usize| (row + i as u32 * shape.rows) * part.c_stride + column + j as u32 * shape.columns;
        let sums: Vec<Vec<_>> =
            (0..tiles[0]).map(|_| (0..tiles[1]).map(|_| Tile::<S>::accumulator(shape)).collect()).collect();
        let each = |act: &dyn Fn(Tile<S>, Expr<u32>)| {
            for (i, sums) in sums.iter().enumerate() {
                for (j, sum) in sums.iter().enumerate() {
                    act(*sum, place(i, j));
                }
            }
        };
        if accumulate {
            // SAFETY: whole tiles lie inside of the matrices.
            each(&|sum, place| unsafe { sum.load(c, place, part.c_stride) });
        }
        Self::add_tiles(shape, transposed, [a, b], part, [row, column], &sums);
        // SAFETY: as above.
        each(&|sum, place| unsafe { sum.store(c, place, part.c_stride) });
    }

    /// The tile kernel for other types of `c`.
    fn tile_kernel<T: Float, O: Float, S: Float>(
        shape: TileShape,
        tiles: [u32; 2],
        transposed: [bool; 2],
        accumulate: bool,
    ) {
        let part = Shader::argument::<Part>();
        let a = View::<T>::parameter(crate::ir::Access::Read);
        let b = View::<T>::parameter(crate::ir::Access::Read);
        let c = View::<O>::parameter(crate::ir::Access::ReadWrite);
        let (height, width) = (shape.rows * tiles[0], shape.columns * tiles[1]);
        let group = Group::id();
        let (row, column) = (part.row + group.y() * height, part.column + group.x() * width);
        let sums: Vec<Vec<_>> =
            (0..tiles[0]).map(|_| (0..tiles[1]).map(|_| Tile::<S>::accumulator(shape)).collect()).collect();
        Self::add_tiles(shape, transposed, [a, b], part, [row, column], &sums);
        let whole = part.to / shape.inner;
        let results = Group::shared::<S>(height * width);
        for (i, sums) in (0..).zip(&sums) {
            for (j, sum) in (0..).zip(sums) {
                // SAFETY: the array has room for all tiles.
                unsafe { sum.store(results, i * shape.rows * width + j * shape.columns, width) };
            }
        }
        Group::barrier();
        let [lanes, ..] = Local::size();
        let write_back = |i: Expr<u32>| {
            let element = Local::index() + i * lanes;
            let write = || {
                let (r, s) = (row + element / width, column + element % width);
                let mut sum = Flow::variable(results.at(element).get());
                // The rest of the inner dimension, less than a tile.
                Flow::for_each(Flow::range::<u32>(whole * shape.inner, part.to), |k: Expr<u32>| {
                    let product = a.at(Self::place(transposed[0], r, k, part.a_stride)).get().cast::<S>()
                        * b.at(Self::place(transposed[1], k, s, part.b_stride)).get().cast::<S>();
                    sum.set(sum.get() + product);
                });
                let place = c.at(r * part.c_stride + s);
                if accumulate {
                    sum = Flow::variable(place.get().cast::<S>() + sum.get());
                }
                place.set(sum.get().cast::<O>());
            };
            if (height * width).is_multiple_of(lanes) {
                write();
            } else {
                Flow::if_then(element.compare(CompareOp::Lt, height * width), write);
            }
        };
        let steps = (height * width).div_ceil(lanes);
        if Builder::with(|b| b.target().backend) == BackendKind::CPU {
            Flow::for_each(Flow::range::<u32>(0, steps), write_back);
        } else {
            // A GPU starts the next load before the one before is done, if it
            // sees both. (For a processor so much code takes a second to compile.)
            (0..steps).for_each(|i| write_back(i.constant()));
        }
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
