use super::Sequence;
use crate::device::Constant;
use crate::error::Result;
use crate::ir::Digest;
use crate::kernel;
use crate::kernel::{Array, Expr, Grid, Number};
use crate::system::Blocking;

/// How two numbers become one.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Fold {
    /// Integers wrap.
    Sum,
    /// The lesser one. A NaN loses against a number.
    Min,
    /// The greater one. A NaN loses against a number.
    Max,
}

impl Fold {
    /// The number that changes nothing: what folding no numbers gives. For `Min`
    /// and `Max` it is the greatest and the least integer, and NaN for floats.
    pub fn identity<T: Number>(self) -> T {
        match self {
            Self::Sum => T::from_f64(-0.0),
            Self::Min | Self::Max if T::SCALAR.is_float() => T::from_f64(f64::NAN),
            Self::Min => T::from_f64(f64::INFINITY),
            Self::Max => T::from_f64(f64::NEG_INFINITY),
        }
    }

    /// Two numbers of a kernel as one.
    pub fn apply<T: Number>(self, a: Expr<T>, b: Expr<T>) -> Expr<T> {
        match self {
            Self::Sum => a + b,
            Self::Min => a.min(b),
            Self::Max => a.max(b),
        }
    }
}

impl Constant for Fold {
    fn digest(&self, digest: &mut Digest) {
        digest.write_u8(*self as u8);
    }
}

/// All numbers of a [`Sequence`] as one: their sum, the least or the greatest.
///
/// The numbers are divided into chunks of [`Reduce::CHUNK`]. In a chunk, each of
/// [`Reduce::LANES`] lanes folds every eighth number in the order of the indices,
/// from the [`Fold::identity`] on; then the lanes are folded from the first to the
/// last. The results of the chunks are reduced in the same way, until one is left.
/// So a sum of floats has the same bits on every device, and is not the sum from
/// the first number to the last.
///
/// ```
/// use mibri::algorithm::Reduce;
///
/// let device = mibri::Device::new()?;
/// let values = device.buffer_from(&[3.0f32, -1.5, 8.0, 0.5])?;
/// assert_eq!(Reduce::sum(&values)?, 10.0);
/// assert_eq!(Reduce::min(&values)?, Some(-1.5));
/// assert_eq!(Reduce::max(&values.slice(..0))?, None);
/// # Ok::<(), mibri::Error>(())
/// ```
#[derive(Debug)]
pub struct Reduce;

impl Reduce {
    /// The numbers that one invocation folds.
    pub const CHUNK: u32 = 128;
    /// The results that a chunk is folded into side by side, which lets a
    /// processor work on several numbers at once.
    pub const LANES: usize = 8;

    /// Folds each chunk of `length` numbers into an element of `partial`.
    #[kernel]
    fn chunks<S: Sequence>(source: &S, length: u32, partial: &mut [S::Item], #[constant] fold: Fold) {
        let lanes = Self::LANES as u32;
        let chunk = Grid::id().x;
        let first = chunk * Self::CHUNK;
        let count = (length - first).min(Self::CHUNK);
        let folded = Array::<S::Item, { Self::LANES }>::filled(fold.identity::<S::Item>());
        for group in 0..count / lanes {
            #[unroll]
            for lane in 0..lanes {
                folded[lane] = fold.apply(folded[lane], S::get(&source, first + group * lanes + lane));
            }
        }
        // The numbers that are left fill no group.
        let rest = count / lanes * lanes;
        #[unroll]
        for lane in 0..lanes {
            if rest + lane < count {
                folded[lane] = fold.apply(folded[lane], S::get(&source, first + rest + lane));
            }
        }
        #[unroll]
        for lane in 1..lanes {
            folded[0u32] = fold.apply(folded[0u32], folded[lane]);
        }
        partial[chunk] = folded[0u32];
    }

    /// The numbers folded into one, or the [`Fold::identity`] if there are none.
    pub fn fold<S: Sequence>(values: &S, fold: Fold) -> Result<S::Item> {
        Blocking::wait(Self::fold_async(values, fold))
    }

    /// As [`Reduce::fold`], for programs that cannot wait: see
    /// [`crate::Buffer::read_async`].
    pub async fn fold_async<S: Sequence>(values: &S, fold: Fold) -> Result<S::Item> {
        let device = values.device();
        let length = values.count()?;
        let mut count = length.div_ceil(Self::CHUNK);
        let mut partial = device.buffer::<S::Item>(count as usize)?;
        device.run(Self::chunks(values, length, &partial, fold), count)?;
        // Also where one result is left, which stays what it is: so the kernels of
        // a reduction do not depend on its length.
        loop {
            let chunks = count.div_ceil(Self::CHUNK);
            let next = device.buffer::<S::Item>(chunks as usize)?;
            device.run(Self::chunks(&partial, count, &next, fold), chunks)?;
            (partial, count) = (next, chunks);
            if count <= 1 {
                break;
            }
        }
        let mut result = [fold.identity()];
        if count == 1 {
            partial.read_into_async(&mut result).await?;
        }
        Ok(result[0])
    }

    /// The sum. Integers wrap, and no numbers give zero.
    pub fn sum<S: Sequence>(values: &S) -> Result<S::Item> {
        Self::fold(values, Fold::Sum)
    }

    /// The least number, or `None` if there are none. NaNs are passed over: the
    /// result is one only if there is nothing else. Of zeros of both signs, the one
    /// that the order of the reduction meets first comes out.
    pub fn min<S: Sequence>(values: &S) -> Result<Option<S::Item>> {
        (!values.is_empty()).then(|| Self::fold(values, Fold::Min)).transpose()
    }

    /// The greatest number, as [`Reduce::min`].
    pub fn max<S: Sequence>(values: &S) -> Result<Option<S::Item>> {
        (!values.is_empty()).then(|| Self::fold(values, Fold::Max)).transpose()
    }
}
