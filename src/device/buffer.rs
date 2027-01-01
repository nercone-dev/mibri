use super::Device;
use crate::backend::Memory;
use crate::error::{Error, Result};
use crate::kernel;
use crate::kernel::{Grid, KernelType, Layout};
use std::marker::PhantomData;
use std::ops::{Bound, RangeBounds};
use std::sync::Arc;

/// Elements in the memory of a device.
///
/// A buffer is a handle: clones and slices share the memory, which is freed when
/// the last one is gone and no work uses it any more.
pub struct Buffer<T> {
    device: Device,
    memory: Arc<dyn Memory>,
    /// Where the first element lies in the memory, in bytes.
    offset: u64,
    length: usize,
    marker: PhantomData<T>,
}

impl<T> Clone for Buffer<T> {
    fn clone(&self) -> Self {
        Self { device: self.device.clone(), memory: self.memory.clone(), offset: self.offset, length: self.length, marker: PhantomData }
    }
}

impl<T> std::fmt::Debug for Buffer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer").field("offset", &self.offset).field("length", &self.length).finish_non_exhaustive()
    }
}

impl<T: KernelType> Buffer<T> {
    /// A buffer of `length` elements that are zero.
    pub(crate) fn new(device: &Device, length: usize) -> Result<Self> {
        // Kernels read element 0 in the place of one outside, so there is one.
        let bytes = (length.max(1) as u64).checked_mul(size_of::<T>().max(1) as u64);
        let bytes = bytes.ok_or_else(|| Error::OutOfMemory("the buffer has more than 2^64 bytes".to_owned()))?;
        let memory = device.backend().allocate(bytes)?;
        Ok(Self { device: device.clone(), memory, offset: 0, length, marker: PhantomData })
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub(crate) fn memory(&self) -> &Arc<dyn Memory> {
        &self.memory
    }

    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }

    /// A part of the buffer, which shares its memory.
    ///
    /// # Panics
    ///
    /// If the range does not lie inside of the buffer.
    pub fn slice(&self, range: impl RangeBounds<usize>) -> Self {
        let start = match range.start_bound() {
            Bound::Included(start) => *start,
            Bound::Excluded(start) => start.checked_add(1).expect("a range starts inside of the buffer"),
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(end) => end.checked_add(1).expect("a range ends inside of the buffer"),
            Bound::Excluded(end) => *end,
            Bound::Unbounded => self.length,
        };
        assert!(start <= end && end <= self.length, "the range {start}..{end} is outside of a buffer of {}", self.length);
        let offset = self.offset + start as u64 * Layout::stride::<T>() as u64;
        Self { offset, length: end - start, ..self.clone() }
    }

    /// The number of elements as kernels count them, which is below 2^32.
    pub fn count(&self) -> Result<u32> {
        let count = u32::try_from(self.length);
        count.map_err(|_| Error::Invalid(format!("kernels count no {} elements: at most {}", self.length, u32::MAX)))
    }

    /// Whether the two buffers share elements. An empty one shares none.
    pub fn overlaps<U>(&self, other: &Buffer<U>) -> bool {
        let end = |buffer: u64, length: usize, size: usize| buffer + length as u64 * size as u64;
        let (ends, other_ends) = (end(self.offset, self.length, size_of::<T>()), end(other.offset, other.length, size_of::<U>()));
        let empty = self.length == 0 || other.length == 0;
        !empty && Arc::ptr_eq(&self.memory, &other.memory) && self.offset < other_ends && other.offset < ends
    }

    /// Sets every element to `value`, after the work that was started before.
    ///
    /// ```
    /// let device = mibri::Device::new()?;
    /// let buffer = device.buffer::<u16>(5)?;
    /// buffer.slice(1..4).fill(7)?;
    /// assert_eq!(buffer.read()?, [0, 7, 7, 7, 0]);
    /// # Ok::<(), mibri::Error>(())
    /// ```
    pub fn fill(&self, value: T) -> Result<()> {
        self.device.run(Elements::fill(self, value), self.count()?)
    }

    /// Copies the elements of a buffer of the same length and device, which shares
    /// no elements with this one.
    ///
    /// ```
    /// let device = mibri::Device::new()?;
    /// let buffer = device.buffer_from(&[1u8, 2, 3, 4, 5, 6])?;
    /// buffer.slice(..2).copy_from(&buffer.slice(4..))?;
    /// assert_eq!(buffer.read()?, [5, 6, 3, 4, 5, 6]);
    /// # Ok::<(), mibri::Error>(())
    /// ```
    pub fn copy_from(&self, source: &Self) -> Result<()> {
        if source.length != self.length {
            return Err(Error::Invalid(format!("{} elements are copied to {}", source.length, self.length)));
        }
        if self.overlaps(source) {
            return Err(Error::Invalid("a buffer is copied to elements of its own".to_owned()));
        }
        self.device.run(Elements::copy(source, self), self.count()?)
    }

    /// Copies the elements to the host, after the work that was started before.
    pub fn read(&self) -> Result<Vec<T>> {
        // SAFETY: zeros are a value of every `KernelType`.
        let mut elements = vec![unsafe { std::mem::zeroed::<T>() }; self.length];
        self.read_into(&mut elements)?;
        Ok(elements)
    }

    /// Copies the elements into a slice of the same length.
    ///
    /// # Panics
    ///
    /// If the lengths differ.
    pub fn read_into(&self, elements: &mut [T]) -> Result<()> {
        assert!(elements.len() == self.length, "{} elements are read into {}", self.length, elements.len());
        // SAFETY: a `KernelType` has no padding and takes every pattern of bits,
        // so its memory can be written as bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(elements.as_mut_ptr().cast::<u8>(), size_of_val(elements)) };
        self.memory.read(self.offset, bytes)
    }

    /// As [`Buffer::read`], for programs that cannot wait, as those in a browser: the
    /// future ends when the device has done what was started before it was asked for
    /// the first time.
    ///
    /// Only WebGPU works like this. With all other backends the thread is held up, as
    /// by [`Buffer::read`].
    pub async fn read_async(&self) -> Result<Vec<T>> {
        // SAFETY: zeros are a value of every `KernelType`.
        let mut elements = vec![unsafe { std::mem::zeroed::<T>() }; self.length];
        self.read_into_async(&mut elements).await?;
        Ok(elements)
    }

    /// As [`Buffer::read_into`], for programs that cannot wait.
    ///
    /// # Panics
    ///
    /// If the lengths differ.
    pub async fn read_into_async(&self, elements: &mut [T]) -> Result<()> {
        assert!(elements.len() == self.length, "{} elements are read into {}", self.length, elements.len());
        // SAFETY: as in `read_into`.
        let bytes = unsafe { std::slice::from_raw_parts_mut(elements.as_mut_ptr().cast::<u8>(), size_of_val(elements)) };
        self.memory.read_async(self.offset, bytes).await
    }

    /// Copies a slice of the same length into the buffer, after the work that was
    /// started before.
    ///
    /// # Panics
    ///
    /// If the lengths differ.
    pub fn write(&self, elements: &[T]) -> Result<()> {
        assert!(elements.len() == self.length, "{} elements are written to {}", elements.len(), self.length);
        // SAFETY: a `KernelType` has no padding, so all of its bytes are initialized.
        let bytes = unsafe { std::slice::from_raw_parts(elements.as_ptr().cast::<u8>(), size_of_val(elements)) };
        self.memory.write(self.offset, bytes)
    }
}

/// The kernels of [`Buffer::fill`] and [`Buffer::copy_from`]: an invocation for
/// each element.
struct Elements;

impl Elements {
    #[kernel]
    fn fill<T: KernelType>(target: &mut [T], value: T) {
        target[Grid::id().x] = value;
    }

    #[kernel]
    fn copy<T: KernelType>(source: &[T], target: &mut [T]) {
        let i = Grid::id().x;
        target[i] = source[i];
    }
}
