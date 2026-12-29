//! Memory of a device, seen as elements.

use crate::backend::Allocation;
use crate::commands::{Commands, Fence, Turn};
use crate::device::Device;
use crate::error::{Error, Result};
use crate::kernel::{Element, Pointer};
use crate::system::{HostMemory, Lock};
use std::fmt;
use std::marker::PhantomData;
use std::ops::{Bound, Range, RangeBounds};
use std::ptr::NonNull;
use std::sync::Arc;

/// Where a buffer's memory is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MemoryLocation {
    /// Fastest for the device. The host reaches it by copies, which
    /// [`Buffer::read`] and [`Buffer::write`] do.
    #[default]
    Device,
    /// In the host's memory, reachable by the device: for data the host writes
    /// and the device reads once.
    HostWrite,
    /// In the device's own memory where the host can write to that, which is
    /// slow to read; elsewhere as [`MemoryLocation::HostWrite`]. For data on its
    /// way to [`MemoryLocation::Device`]: the device need not fetch it from the
    /// host. There may be little such memory.
    DeviceWrite,
    /// In the host's memory, fast for the host to read: for results.
    HostRead,
}

/// Elements in memory a device can reach. Clones and slices share the memory;
/// it is freed when the last of them is dropped and no submitted work uses it.
pub struct Buffer<T> {
    pub(crate) device: Device,
    pub(crate) memory: Arc<dyn Allocation>,
    /// In bytes.
    pub(crate) offset: u64,
    pub(crate) length: usize,
    of: PhantomData<fn() -> T>,
}

impl<T> Clone for Buffer<T> {
    fn clone(&self) -> Self {
        Self { device: self.device.clone(), memory: self.memory.clone(), ..*self }
    }
}

impl<T> fmt::Debug for Buffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Buffer").field("offset", &self.offset).field("length", &self.length).finish_non_exhaustive()
    }
}

impl<T: Element> Buffer<T> {
    /// Bytes that are copied at a time where the host cannot reach the memory.
    /// Much data needs only some pieces of the host's memory on its way then,
    /// instead of as much again.
    pub(crate) const PIECE: u64 = 4 << 20;

    /// Elements in a piece.
    const PIECE_LENGTH: usize = match Self::PIECE as usize / size_of::<T>() {
        0 => 1,
        length => length,
    };

    pub(crate) fn new(device: &Device, length: usize, location: MemoryLocation) -> Result<Self> {
        if length == 0 || size_of::<T>() == 0 {
            return Err(Error::Invalid("a buffer has at least one element, which takes memory".to_owned()));
        }
        let bytes = length.checked_mul(size_of::<T>()).ok_or(Error::OutOfMemory { bytes: u64::MAX })? as u64;
        let memory = device.allocate(bytes, location)?;
        Ok(Self { device: device.clone(), memory, offset: 0, length, of: PhantomData })
    }

    /// Memory of the device that is given back when the work that uses it is done.
    pub(crate) fn scratch(device: &Device, length: u32) -> Result<Self> {
        let memory = device.scratch(length as u64 * size_of::<T>() as u64)?;
        Ok(Self::from_memory(device, memory, length as usize))
    }

    pub(crate) fn from_memory(device: &Device, memory: Arc<dyn Allocation>, length: usize) -> Self {
        Self { device: device.clone(), memory, offset: 0, length, of: PhantomData }
    }

    /// The device that the memory belongs to.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.length
    }

    /// Never: a buffer has at least one element.
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Its size in bytes.
    pub fn size(&self) -> u64 {
        (self.length * size_of::<T>()) as u64
    }

    /// A part of the buffer, which shares its memory.
    ///
    /// # Panics
    ///
    /// If the range is empty or goes beyond the buffer, as for slices.
    #[track_caller]
    pub fn slice(&self, range: impl RangeBounds<usize>) -> Self {
        let start = match range.start_bound() {
            Bound::Included(start) => *start,
            Bound::Excluded(start) => start.saturating_add(1),
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(end) => end.saturating_add(1),
            Bound::Excluded(end) => *end,
            Bound::Unbounded => self.length,
        };
        assert!(start < end && end <= self.length, "range {start}..{end} of a buffer of {} elements", self.length);
        let offset = self.offset + (start * size_of::<T>()) as u64;
        Self { offset, length: end - start, ..self.clone() }
    }

    /// The same memory as elements of another type.
    pub fn cast<U: Element>(&self) -> Result<Buffer<U>> {
        let bytes = self.size() as usize;
        let address = self.memory.address() + self.offset;
        if size_of::<U>() == 0 || !bytes.is_multiple_of(size_of::<U>()) || !address.is_multiple_of(U::ALIGN as u64) {
            return Err(Error::Invalid("the buffer is not a whole number of aligned elements of that type".to_owned()));
        }
        Ok(Buffer {
            device: self.device.clone(),
            memory: self.memory.clone(),
            offset: self.offset,
            length: bytes / size_of::<U>(),
            of: PhantomData,
        })
    }

    /// The address of the first element on the device.
    pub fn pointer(&self) -> Pointer<T> {
        Pointer::from_address(self.memory.address() + self.offset)
    }

    /// Whether the two have memory in common.
    pub(crate) fn overlaps<U: Element>(&self, other: &Buffer<U>) -> bool {
        let (own, others) = (self.pointer().address(), other.pointer().address());
        own < others + other.size() && others < own + self.size()
    }

    /// Where the host sees the first element, if it does. It has the alignment
    /// that the device needs, which is less than the host's where a structure
    /// asks for more (`repr(align)`): such elements may have to be read with
    /// [`read_unaligned`](NonNull::read_unaligned). Synchronizing with
    /// the device is up to the caller; [`write`](Self::write) and
    /// [`read`](Self::read) do it by themselves.
    pub fn mapped(&self) -> Option<NonNull<T>> {
        let base = self.memory.mapped()?;
        // SAFETY: `offset` lies inside of the allocation.
        Some(unsafe { base.add(self.offset as usize) }.cast())
    }

    /// Copies `data` to the start of the buffer, in order with everything
    /// submitted to the device's own queue.
    ///
    /// If the device runs out of memory on the way, a part of a large buffer
    /// may have been written.
    pub fn write(&self, data: &[T]) -> Result<()> {
        if data.is_empty() || self.write_directly(data) {
            return Ok(());
        }
        if data.len() > Self::PIECE_LENGTH && data.len() <= self.length {
            return self.write_in_pieces(data);
        }
        let mut commands = self.device.commands();
        commands.write(self, data)?;
        commands.submit_upload()
    }

    /// Lets the host write by itself, if it can and the device is idle.
    fn write_directly(&self, data: &[T]) -> bool {
        let Some(mapped) = self.mapped().filter(|_| data.len() <= self.length) else { return false };
        // SAFETY: the elements lie in the allocation, and while the device
        // is idle nothing else uses them. (Bytes: see `mapped`.)
        let copy = || unsafe { HostMemory::copy(data.as_ptr().cast(), mapped.as_ptr().cast(), size_of_val(data)) };
        let activity = self.device.activity();
        let end = self.end(data.len());
        let is_written = activity.while_idle(&self.memory, self.offset..end, true, copy).is_some();
        if is_written {
            activity.written(&self.memory, self.offset, end);
        }
        is_written
    }

    fn write_in_pieces(&self, data: &[T]) -> Result<()> {
        // In one turn: nothing else is done between the pieces.
        let turn = self.device.own_queue().turn();
        let mut last = None;
        let result = data.chunks(Self::PIECE_LENGTH).enumerate().try_for_each(|(number, piece)| {
            let mut commands = self.device.commands();
            commands.write(&self.slice(number * Self::PIECE_LENGTH..), piece)?;
            last = Some(commands.submit_in(&turn)?);
            Ok(())
        });
        // Only now: other queues can submit between the pieces, and need not wait
        // for a write that has not returned.
        if last.is_some() {
            *Lock::get(self.device.last_upload()) = last;
        }
        result
    }

    /// Waits for everything submitted to the device's own queue, then copies
    /// the elements. A buffer that another queue works on needs that queue's
    /// fence to be waited for first.
    ///
    /// Gives the error of the last work that should have written them, if it
    /// failed. Reading them once more gives whatever is there.
    pub fn read(&self) -> Result<Vec<T>> {
        let mut out: Vec<T> = Vec::new();
        out.try_reserve_exact(self.length).map_err(|_| Error::OutOfMemory { bytes: self.size() })?;
        HostMemory::expect(out.as_mut_ptr().cast(), self.length * size_of::<T>());
        // SAFETY: the vector has room for all elements, and all are there once
        // this succeeds.
        unsafe {
            self.copy_out(out.as_mut_ptr(), self.length)?;
            out.set_len(self.length);
        }
        Ok(out)
    }

    /// Like [`read`](Self::read), into existing memory: as many elements as
    /// `out` has.
    pub fn read_into(&self, out: &mut [T]) -> Result<()> {
        if out.len() > self.length {
            return Err(Error::Invalid(format!("reading {} of {} elements", out.len(), self.length)));
        }
        if out.is_empty() {
            return Ok(());
        }
        // SAFETY: the slice has room for as many elements as it has.
        unsafe { self.copy_out(out.as_mut_ptr(), out.len()) }
    }

    /// Copies the first elements, of which there are `length`.
    ///
    /// # Safety
    ///
    /// `out` must have room for them, which nothing else uses meanwhile.
    unsafe fn copy_out(&self, out: *mut T, length: usize) -> Result<()> {
        // SAFETY: both hold as many elements from there on, and nothing writes
        // to them meanwhile.
        let copy = |from: NonNull<T>, start: usize, length: usize| unsafe {
            HostMemory::copy(from.as_ptr().cast(), out.add(start).cast(), length * size_of::<T>());
        };
        let mapped = self.mapped().filter(|_| !self.memory.is_slow_to_read());
        if mapped.is_none() && length <= Self::PIECE_LENGTH {
            return self.read_at_once(length, |from| copy(from, 0, length));
        }
        // Failures are for those who read what was to be written, or ask the
        // device or the fence.
        let _ = self.device.own_queue().settle();
        let activity = self.device.activity();
        let end = self.end(length);
        activity.check(&self.memory, self.offset, end)?;
        if let Some(mapped) = mapped
            && activity.while_idle(&self.memory, self.offset..end, false, || copy(mapped, 0, length)).is_some()
        {
            return Ok(());
        }
        // Slow for the host to read, or another queue is busy.
        self.read_in_pieces(length, copy)
    }

    /// The byte behind so many elements.
    fn end(&self, length: usize) -> u64 {
        self.offset + (length * size_of::<T>()) as u64
    }

    /// Records a copy of elements to memory that the host reads fast.
    fn fetch(&self, range: Range<usize>) -> Result<(Commands, Self)> {
        let memory = self.device.results((range.len() * size_of::<T>()) as u64)?;
        let piece = Self::from_memory(&self.device, memory, range.len());
        let mut commands = self.device.commands();
        commands.copy(&self.slice(range), &piece)?;
        Ok((commands, piece))
    }

    /// Where the host finds a piece that was fetched.
    fn fetched(piece: &Self) -> Result<NonNull<T>> {
        piece.mapped().ok_or_else(|| Error::Invalid("host memory is not mapped".to_owned()))
    }

    /// The device copies the elements after all other work of its queue, so that there is
    /// one thing to wait for.
    fn read_at_once(&self, length: usize, copy: impl FnOnce(NonNull<T>)) -> Result<()> {
        let (commands, piece) = self.fetch(0..length)?;
        let copied = commands.submit()?.wait();
        let activity = self.device.activity();
        let lost = activity.check(&self.memory, self.offset, self.end(length));
        // What was lost here was lost there, and nobody else reads this.
        activity.written(&piece.memory, 0, piece.size());
        lost.and(copied)?;
        copy(Self::fetched(&piece)?);
        Ok(())
    }

    /// The device copies a piece while the host copies the one before. `copy` gets each
    /// piece with its start and length.
    fn read_in_pieces(&self, length: usize, copy: impl Fn(NonNull<T>, usize, usize)) -> Result<()> {
        let queue = self.device.own_queue();
        let finish = |(fence, piece, start): (Fence, Self, usize)| {
            fence.wait()?;
            copy(Self::fetched(&piece)?, start, piece.length);
            // The next piece takes this memory again.
            queue.release_finished();
            Ok(())
        };
        let turn = self.quiet_turn(length);
        let mut before = None;
        for start in (0..length).step_by(Self::PIECE_LENGTH) {
            let (commands, piece) = self.fetch(start..length.min(start + Self::PIECE_LENGTH))?;
            let fence = commands.submit_in(&turn)?;
            before.replace((fence, piece, start)).map_or(Ok(()), finish)?;
        }
        drop(turn);
        before.map_or(Ok(()), finish)
    }

    /// Others cannot submit during a turn. So that they need not wait for more than the
    /// copies of a large buffer, it should begin when nothing runs. If they never stop, this
    /// does not wait for ever, either.
    fn quiet_turn(&self, length: usize) -> Turn<'_> {
        const TRIES: usize = 16;
        let queue = self.device.own_queue();
        let mut turn = queue.turn();
        for _ in 0..TRIES {
            if length <= Self::PIECE_LENGTH || queue.is_idle() {
                break;
            }
            drop(turn);
            let _ = queue.settle();
            turn = queue.turn();
        }
        turn
    }
}
