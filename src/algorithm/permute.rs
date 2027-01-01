use super::Check;
use crate::device::Buffer;
use crate::error::Result;
use crate::kernel;
use crate::kernel::{Grid, KernelType};

/// Moves elements to the places that a buffer of indices names.
///
/// ```
/// use mibri::algorithm::Permute;
///
/// let device = mibri::Device::new()?;
/// let source = device.buffer_from(&[10u16, 20, 30, 40])?;
/// let indices = device.buffer_from(&[3u32, 0, 2, 1])?;
/// let target = device.buffer::<u16>(4)?;
/// Permute::gather(&source, &indices, &target)?;
/// assert_eq!(target.read()?, [40, 10, 30, 20]);
/// Permute::scatter(&source, &indices, &target)?;
/// assert_eq!(target.read()?, [20, 40, 30, 10]);
/// # Ok::<(), mibri::Error>(())
/// ```
#[derive(Debug)]
pub struct Permute;

impl Permute {
    #[kernel]
    fn take<T: KernelType>(source: &[T], indices: &[u32], target: &mut [T]) {
        let i = Grid::id().x;
        target[i] = source[indices[i]];
    }

    #[kernel]
    fn put<T: KernelType>(source: &[T], indices: &[u32], target: &mut [T]) {
        let i = Grid::id().x;
        target[indices[i]] = source[i];
    }

    /// `target[i] = source[indices[i]]` for each index. An index outside of the
    /// source gives zero. The target has as many elements as there are indices.
    pub fn gather<T: KernelType>(source: &Buffer<T>, indices: &Buffer<u32>, target: &Buffer<T>) -> Result<()> {
        Check::same("the indices and the target of a gather", indices.len(), target.len())?;
        Check::apart(target, source)?;
        Check::apart(target, indices)?;
        target.device().run(Self::take(source, indices, target), target.count()?)
    }

    /// `target[indices[i]] = source[i]` for each index. An index outside of the
    /// target moves nothing, and an element that two indices name is not defined. The
    /// source has as many elements as there are indices.
    pub fn scatter<T: KernelType>(source: &Buffer<T>, indices: &Buffer<u32>, target: &Buffer<T>) -> Result<()> {
        Check::same("the indices and the source of a scatter", indices.len(), source.len())?;
        Check::apart(target, source)?;
        Check::apart(target, indices)?;
        target.device().run(Self::put(source, indices, target), source.count()?)
    }
}
