use super::Check;
use crate::backend::{BufferArgument, MatrixProduct};
use crate::device::{BackendKind, Buffer};
use crate::error::{Error, Result};
use crate::kernel;
use crate::kernel::{Grid, KernelType, Number};

/// Matrices whose elements lie in buffers row after row: the element of row `i`
/// and column `j` of a matrix with `columns` columns is `[i * columns + j]`.
#[derive(Debug)]
pub struct Matrix;

impl Matrix {
    /// The bytes of the rows of the second factor that a processor goes through
    /// for all rows of the first before it takes the next ones, which keeps them
    /// near (in its cache).
    const SLAB: usize = 1 << 19;
    /// The rows of the second factor that a processor takes at once.
    const STEP: u32 = 4;
    /// The rows and the columns of a tile.
    const TILE: u32 = 4;

    /// Checks that a buffer holds a matrix of `rows` by `columns`.
    fn check<T: KernelType>(matrix: &Buffer<T>, [rows, columns]: [u32; 2]) -> Result<()> {
        match rows as u64 * columns as u64 == matrix.len() as u64 {
            true => matrix.count().map(drop),
            false => Err(Error::Invalid(format!("{} elements are no matrix of {rows} by {columns}", matrix.len()))),
        }
    }

    /// Adds the products with `STEP` rows of `b` at a time to each row of `c`, for
    /// `steps` times from the row `first` on: an invocation for each row, which
    /// goes along the rows of `b`.
    #[kernel]
    fn rows<T: Number, const STEP: u32>(
        a: &[T],
        b: &[T],
        c: &mut [T],
        inner: u32,
        columns: u32,
        first: u32,
        steps: u32,
    ) {
        let row = Grid::id().x;
        for step in 0..steps {
            let k = first + step * STEP;
            for column in 0..columns {
                let mut sum = c[row * columns + column];
                #[unroll]
                for next in 0..STEP {
                    sum += a[row * inner + k + next] * b[(k + next) * columns + column];
                }
                c[row * columns + column] = sum;
            }
        }
    }

    /// A tile of `c` of [`Matrix::TILE`] rows and columns in each invocation: what
    /// it loads serves several elements.
    #[kernel]
    fn tiles<T: Number>(a: &[T], b: &[T], c: &mut [T], rows: u32, inner: u32, columns: u32) {
        let (row, column) = (Grid::id().y * Self::TILE, Grid::id().x * Self::TILE);
        let mut sums = [T::from_f64(0.0); 16];
        for k in 0..inner {
            let mut factors = [T::from_f64(0.0); 4];
            #[unroll]
            for x in 0..Self::TILE {
                factors[x] = b[k * columns + column + x];
            }
            #[unroll]
            for y in 0..Self::TILE {
                let factor = a[(row + y) * inner + k];
                #[unroll]
                for x in 0..Self::TILE {
                    sums[y * Self::TILE + x] += factor * factors[x];
                }
            }
        }
        // A tile at the edge computes elements that do not exist.
        #[unroll]
        for y in 0..Self::TILE {
            #[unroll]
            for x in 0..Self::TILE {
                if row + y < rows && column + x < columns {
                    c[(row + y) * columns + column + x] = sums[y * Self::TILE + x];
                }
            }
        }
    }

    /// The matrix product `c = a · b` as fast as the device can: with matrix units
    /// where it has them, and products and sums in any order, some of them rounded
    /// once. So the last bits differ from device to device, and from
    /// [`Matrix::product`], which this is where a device has nothing faster.
    pub fn product_in_any_order(
        a: &Buffer<f32>,
        a_size: [u32; 2],
        b: &Buffer<f32>,
        b_size: [u32; 2],
        c: &Buffer<f32>,
    ) -> Result<()> {
        Self::check_product(a, a_size, b, b_size, c)?;
        let argument =
            |matrix: &Buffer<f32>| BufferArgument { memory: matrix.memory().clone(), offset: matrix.offset(), slot: 0 };
        let ([rows, inner], [_, columns]) = (a_size, b_size);
        let product = MatrixProduct { a: argument(a), b: argument(b), c: argument(c), rows, inner, columns };
        // SAFETY: the buffers are of this device, hold matrices of these sizes, and
        // `c` shares nothing with the others.
        match unsafe { c.device().backend().multiply(product) }? {
            true => Ok(()),
            false => Self::product(a, a_size, b, b_size, c),
        }
    }

    /// Checks everything that a product asks of its matrices.
    fn check_product<T: KernelType>(
        a: &Buffer<T>,
        a_size: [u32; 2],
        b: &Buffer<T>,
        b_size: [u32; 2],
        c: &Buffer<T>,
    ) -> Result<()> {
        if a_size[1] != b_size[0] {
            return Err(Error::Invalid(format!(
                "a matrix of {} columns is multiplied with one of {} rows",
                a_size[1], b_size[0]
            )));
        }
        Self::check(a, a_size)?;
        Self::check(b, b_size)?;
        Self::check(c, [a_size[0], b_size[1]])?;
        if ![a, b].iter().all(|factor| factor.device().is(c.device())) {
            return Err(Error::Invalid("the matrices are of different devices".to_owned()));
        }
        Check::apart(c, a)?;
        Check::apart(c, b)
    }

    /// The matrix product `c = a · b`. The sizes are `[rows, columns]`: `a` has as
    /// many columns as `b` has rows, and `c` gets the rows of `a` and the columns
    /// of `b`.
    ///
    /// Each element starts at zero and takes one product after the other, in the
    /// order of the columns of `a`. Products and sums are rounded one by one, so
    /// floats have the same bits on every device; integers wrap.
    ///
    /// ```
    /// use mibri::algorithm::Matrix;
    ///
    /// let device = mibri::Device::new()?;
    /// let a = device.buffer_from(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    /// let b = device.buffer_from(&[1.0f32, 0.0, 0.0, 1.0, 2.0, 2.0])?;
    /// let c = device.buffer::<f32>(4)?;
    /// Matrix::product(&a, [2, 3], &b, [3, 2], &c)?;
    /// assert_eq!(c.read()?, [7.0, 8.0, 16.0, 17.0]);
    /// # Ok::<(), mibri::Error>(())
    /// ```
    pub fn product<T: Number>(
        a: &Buffer<T>,
        a_size: [u32; 2],
        b: &Buffer<T>,
        b_size: [u32; 2],
        c: &Buffer<T>,
    ) -> Result<()> {
        Self::check_product(a, a_size, b, b_size, c)?;
        let ([rows, inner], [_, columns]) = (a_size, b_size);
        let device = c.device();
        if device.info().backend != BackendKind::CPU {
            let tiles = [columns.div_ceil(Self::TILE), rows.div_ceil(Self::TILE)];
            return device.run(Self::tiles(a, b, c, rows, inner, columns), tiles);
        }
        c.fill(T::from_f64(0.0))?;
        let slab = Self::SLAB / (columns as usize).saturating_mul(size_of::<T>()).max(1);
        // (At least one, also where a row is longer than a slab.)
        let steps = (slab as u32).div_ceil(Self::STEP).max(1);
        let whole = inner / Self::STEP;
        // (Once also for no steps: the kernels do not depend on the sizes.)
        for first in (0..whole.max(1)).step_by(steps as usize) {
            let steps = steps.min(whole - first);
            device.run(Self::rows::<T, { Self::STEP }>(a, b, c, inner, columns, first * Self::STEP, steps), rows)?;
        }
        let first = whole * Self::STEP;
        device.run(Self::rows::<T, 1>(a, b, c, inner, columns, first, inner - first), rows)?;
        Ok(())
    }
}
