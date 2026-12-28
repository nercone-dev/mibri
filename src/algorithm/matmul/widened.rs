//! Products of small types on processors, by way of larger ones.

use super::{MatMul, Part};
use crate::algorithm::Length;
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
}
