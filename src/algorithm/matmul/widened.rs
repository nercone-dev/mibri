//! Products of small types on processors, by way of larger ones.

use super::{MatMul, Matrices, Part};
use crate::buffer::Buffer;
use crate::commands::Commands;
use crate::error::Result;
use crate::kernel::{Float, Global};
use mibri_macros::kernel;

impl MatMul {
    /// Rows of `a` that are widened at a time, see [`widened`](Self::widened).
    const WIDENED: u32 = 512;

    /// The product on processors, which compute with `S` only and take several
    /// steps to make one from a `T`. The general kernel would do that each time
    /// it uses an element. Here it is done before, for as much at a time as
    /// stays in the caches.
    pub(super) fn widened<T: Float, O: Float, S: Float>(
        &self,
        commands: &mut Commands,
        part: Part,
        Matrices { a, b, c }: Matrices<'_, T, O>,
    ) -> Result<()> {
        let device = commands.device().clone();
        let keeps = O::SCALAR.size() >= S::SCALAR.size();
        let (rows, inner) = (part.rows.min(Self::WIDENED), (part.to - part.from).min(Self::CACHED));
        let left = Buffer::<S>::scratch(&device, rows * inner)?;
        let right = Buffer::<S>::scratch(&device, inner * part.columns)?;
        let sums = if keeps { None } else { Some(Buffer::<S>::scratch(&device, rows * part.columns)?) };
        for row in (0..part.rows).step_by(Self::WIDENED as usize) {
            let rows = Self::WIDENED.min(part.rows - row);
            let first = (part.row + row) as usize * part.c_stride as usize + part.column as usize;
            let c = c.slice(first..);
            for from in (part.from..part.to).step_by(Self::CACHED as usize) {
                let inner = Self::CACHED.min(part.to - from);
                let [a_turned, b_turned] = self.transposed;
                let (a_place, b_place) = ([part.row + row, from], [from, part.column]);
                let a_stride = Self::widen_block(commands, a, part.a_stride, a_turned, a_place, [rows, inner], &left)?;
                let size = [inner, part.columns];
                let b_stride = Self::widen_block(commands, b, part.b_stride, b_turned, b_place, size, &right)?;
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
                let (a, b) = (&left, &right);
                match &sums {
                    None => product.general::<S, O, S>(commands, part, Matrices { a, b, c: &c })?,
                    Some(c) => product.general::<S, S, S>(commands, part, Matrices { a, b, c })?,
                }
            }
            if let Some(sums) = &sums {
                commands.dispatch(Self::narrow(self.accumulate, sums, &c, part.c_stride), [part.columns, rows])?;
            }
        }
        Ok(())
    }

    /// Copies `rows` and `columns` of a factor from a place on to the start of `to`, without gaps. Gives
    /// the stride there.
    fn widen_block<T: Float, S: Float>(
        commands: &mut Commands,
        factor: &Buffer<T>,
        stride: u32,
        transposed: bool,
        [row, column]: [u32; 2],
        [rows, columns]: [u32; 2],
        to: &Buffer<S>,
    ) -> Result<u32> {
        let (line, place, size) =
            if transposed { (column, row, [rows, columns]) } else { (row, column, [columns, rows]) };
        let first = line as usize * stride as usize + place as usize;
        let [width, _] = size;
        commands.dispatch(Self::widen(&factor.slice(first..), stride, width, to), size)?;
        Ok(width)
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
}
