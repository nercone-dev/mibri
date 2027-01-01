use super::Check;
use crate::device::Buffer;
use crate::error::Result;
use crate::kernel;
use crate::kernel::{Array, Grid, Number};

/// Running sums: each element of the target is the sum of the elements of the
/// source up to its place.
///
/// The elements are divided into chunks of [`Scan::CHUNK`]. In a chunk a sum
/// starts at zero and takes element after element. The offset of a chunk is the
/// running sum of the whole sums of the chunks before it, which is computed in the
/// same way. What is written is the offset of the chunk plus the sum in it. For
/// integers, which wrap, that is the plain running sum. For floats it has the same
/// bits on every device; where a chunk begins, it can be less than the sum before by
/// a rounding error, also if no element is negative.
///
/// ```
/// use mibri::algorithm::Scan;
///
/// let device = mibri::Device::new()?;
/// let source = device.buffer_from(&[3u32, 1, 4, 1, 5])?;
/// let target = device.buffer::<u32>(5)?;
/// Scan::inclusive(&source, &target)?;
/// assert_eq!(target.read()?, [3, 4, 8, 9, 14]);
/// Scan::exclusive(&source, &target)?;
/// assert_eq!(target.read()?, [0, 3, 4, 8, 9]);
/// # Ok::<(), mibri::Error>(())
/// ```
#[derive(Debug)]
pub struct Scan;

impl Scan {
    /// The elements that one invocation goes through.
    pub const CHUNK: u32 = 32;
    /// The elements that an invocation reads, and then writes, at once. GPUs work on
    /// many chunks side by side, and lose much time where each of them asks for one
    /// element after the other.
    const GROUP: u32 = 16;

    /// The sum of each chunk.
    #[kernel]
    fn sums<T: Number>(source: &[T], sums: &mut [T]) {
        let chunk = Grid::id().x;
        let first = chunk * Self::CHUNK;
        let count = (source.len() - first).min(Self::CHUNK);
        let mut sum = T::from_f64(0.0);
        for group in 0..count / Self::GROUP {
            #[unroll]
            for i in 0..Self::GROUP {
                sum += source[first + group * Self::GROUP + i];
            }
        }
        for i in count / Self::GROUP * Self::GROUP..count {
            sum += source[first + i];
        }
        sums[chunk] = sum;
    }

    /// The running sums of each chunk, from its offset on.
    #[kernel]
    fn spread<T: Number>(source: &[T], offsets: &[T], target: &mut [T], #[constant] inclusive: bool) {
        let chunk = Grid::id().x;
        let first = chunk * Self::CHUNK;
        let count = (source.len() - first).min(Self::CHUNK);
        let offset = offsets[chunk];
        let mut sum = T::from_f64(0.0);
        for group in 0..count / Self::GROUP {
            let start = first + group * Self::GROUP;
            let results = Array::<T, { Self::GROUP as usize }>::filled(T::from_f64(0.0));
            #[unroll]
            for i in 0..Self::GROUP {
                let next = sum + source[start + i];
                results[i] = offset + if inclusive { next } else { sum };
                sum = next;
            }
            #[unroll]
            for i in 0..Self::GROUP {
                target[start + i] = results[i];
            }
        }
        for i in count / Self::GROUP * Self::GROUP..count {
            let next = sum + source[first + i];
            target[first + i] = offset + if inclusive { next } else { sum };
            sum = next;
        }
    }

    fn run<T: Number>(source: &Buffer<T>, target: &Buffer<T>, inclusive: bool) -> Result<()> {
        Check::same("the source and the target of a scan", source.len(), target.len())?;
        Check::apart(target, source)?;
        let device = source.device();
        let chunks = source.count()?.div_ceil(Self::CHUNK);
        // (New buffers hold zeros, which is the offset of the first chunk.)
        let offsets = device.buffer::<T>(chunks as usize)?;
        let sums = device.buffer::<T>(chunks as usize)?;
        if chunks > 1 {
            device.run(Self::sums(source, &sums), chunks)?;
            Self::run(&sums, &offsets, false)?;
        } else {
            // No invocations: this only makes the kernels, so that those of a scan do
            // not depend on its length.
            device.run(Self::sums(source, &sums), 0)?;
            device.run(Self::spread(&sums, &offsets, &sums, false), 0)?;
        }
        device.run(Self::spread(source, &offsets, target, inclusive), chunks)
    }

    /// Each element of `target` becomes the sum of the elements of `source` up to
    /// and with the one at its place.
    pub fn inclusive<T: Number>(source: &Buffer<T>, target: &Buffer<T>) -> Result<()> {
        Self::run(source, target, true)
    }

    /// Each element of `target` becomes the sum of the elements of `source` before
    /// its place: the first one is zero.
    pub fn exclusive<T: Number>(source: &Buffer<T>, target: &Buffer<T>) -> Result<()> {
        Self::run(source, target, false)
    }
}
