//! Products of matrices.
//!
//! `cover` divides a product among kernels: as much as possible with whole tiles of matrix units
//! (`tiled`), and the rest without (`general`). `widened` is the way of processors for types that
//! they do not compute with.

mod cover;
mod general;
mod tiled;
mod widened;

use crate::buffer::Buffer;
use crate::commands::Commands;
use crate::error::{Error, Result};
use crate::invocation::Invocation;
use crate::ir::Access;
use crate::kernel::{Argument, Expr, Float, KernelType, View};

/// The matrix product `c = a * b`, with matrices stored row after row.
///
/// Uses the matrix units of the device where it has any ([`Tile`](crate::kernel::Tile)).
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

impl MatMul {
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
        commands.together(|commands| product.divide(commands, Matrices { a, b, c }))
    }
}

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

impl Part {
    /// Where an element of a factor is, by its row and column in the product.
    fn place(transposed: bool, row: Expr<u32>, column: Expr<u32>, stride: Expr<u32>) -> Expr<u32> {
        if transposed { column * stride + row } else { row * stride + column }
    }
}

/// The factors and the result of a product.
#[derive(Clone, Copy)]
struct Matrices<'a, T: Float, O: Float> {
    a: &'a Buffer<T>,
    b: &'a Buffer<T>,
    c: &'a Buffer<O>,
}

impl<T: Float, O: Float> Matrices<'_, T, O> {
    /// The arguments of a kernel, for the parameters in [`MatrixViews`].
    fn bind(self, kernel: &mut Invocation, part: Part) {
        kernel.data(&part);
        kernel.buffer(self.a, Access::Read);
        kernel.buffer(self.b, Access::Read);
        kernel.buffer(self.c, Access::ReadWrite);
    }
}

/// The same inside of a kernel.
struct MatrixViews<T: Float, O: Float> {
    part: <Part as KernelType>::Value,
    a: View<T>,
    b: View<T>,
    c: View<O>,
}

impl<T: Float, O: Float> MatrixViews<T, O> {
    fn parameters() -> Self {
        Self {
            part: Part::parameter(),
            a: View::parameter(Access::Read),
            b: View::parameter(Access::Read),
            c: View::parameter(Access::ReadWrite),
        }
    }
}
