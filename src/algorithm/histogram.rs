use super::Sequence;
use crate::device::Buffer;
use crate::error::Result;
use crate::kernel;
use crate::kernel::{Grid, Integer, Number};

/// Counts how often each number occurs.
#[derive(Debug)]
pub struct Histogram;

impl Histogram {
    /// An invocation for each number.
    #[kernel]
    fn add<S: Sequence>(source: &S, bins: &mut [u32]) {
        let value = S::get(&source, Grid::id().x);
        // What a `u32` cannot hold is the index of no bin.
        let fits = value.ge(S::Item::from_f64(0.0)) & value.le(S::Item::from_f64(u32::MAX as f64));
        bins.atomic_add(fits.select(value.cast::<u32>(), u32::MAX), 1);
    }

    /// Adds to `bins[v]` how often `v` is among the numbers. Numbers that are the
    /// index of no bin are passed over, and the counts wrap.
    ///
    /// ```
    /// use mibri::algorithm::Histogram;
    ///
    /// let device = mibri::Device::new()?;
    /// let bytes = device.buffer_from(b"mississippi")?;
    /// let bins = device.buffer::<u32>(256)?;
    /// Histogram::count(&bytes, &bins)?;
    /// let counts = bins.read()?;
    /// assert_eq!([counts[b'i' as usize], counts[b'm' as usize], counts[b'z' as usize]], [4, 1, 0]);
    /// # Ok::<(), mibri::Error>(())
    /// ```
    pub fn count<S: Sequence>(values: &S, bins: &Buffer<u32>) -> Result<()>
    where
        S::Item: Integer,
    {
        values.device().run(Self::add(values, bins), values.count()?)
    }
}
