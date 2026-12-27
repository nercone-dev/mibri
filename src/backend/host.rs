//! Memory of the host as that of a device.

use super::Allocation;
use crate::buffer::MemoryLocation;
use crate::error::{Error, Result};
use std::alloc::Layout;
use std::any::Any;
use std::ptr::NonNull;

/// What the host does with memory by itself.
pub struct HostMemory;

impl HostMemory {
    /// From this many bytes on, memory is written past the caches, and taken from
    /// the system in large pages, where that is of use.
    #[cfg(any(target_arch = "x86_64", target_os = "linux", target_os = "android", test))]
    const LARGE: usize = 8 << 20;

    /// Copies bytes, wherever they begin.
    ///
    /// Processors have an instruction for this, which most C libraries use for
    /// much memory. AMD's Zen 3 takes four times as long with it if the target
    /// begins a little further into its page than the source does, which is
    /// where allocators mostly put it.
    ///
    /// # Safety
    ///
    /// As for [`std::ptr::copy_nonoverlapping`].
    pub unsafe fn copy(from: *const u8, to: *mut u8, size: usize) {
        #[cfg(target_arch = "x86_64")]
        if size >= Self::LARGE {
            // SAFETY: passed on to the caller.
            return unsafe { Self::stream(from, to, size) };
        }
        // SAFETY: passed on to the caller.
        unsafe { std::ptr::copy_nonoverlapping(from, to, size) };
    }

    /// # Safety
    ///
    /// As for [`copy`](Self::copy).
    #[cfg(target_arch = "x86_64")]
    unsafe fn stream(from: *const u8, to: *mut u8, size: usize) {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_loadu_si128, _mm_prefetch, _mm_sfence, _mm_stream_si128};
        /// A line of the cache, and how far ahead it is asked for.
        const LINE: usize = 64;
        const AHEAD: usize = 8 * LINE;
        let start = (to.addr().next_multiple_of(LINE) - to.addr()).min(size);
        let end = start + (size - start) / LINE * LINE;
        // SAFETY: the parts are the whole range, which the caller vouches for.
        // The targets of whole lines are aligned, and what is asked for ahead
        // need not exist.
        unsafe {
            std::ptr::copy_nonoverlapping(from, to, start);
            for line in (start..end).step_by(LINE) {
                let (from, to) = (from.add(line), to.add(line));
                _mm_prefetch::<_MM_HINT_T0>(from.wrapping_add(AHEAD).cast());
                for part in (0..LINE).step_by(16) {
                    _mm_stream_si128(to.add(part).cast(), _mm_loadu_si128(from.add(part).cast()));
                }
            }
            // Other threads see these before what is written from here on.
            _mm_sfence();
            std::ptr::copy_nonoverlapping(from.add(end), to.add(end), size - end);
        }
    }

    /// Says that all of this new memory is about to be written once. Linux can give it
    /// in large pages then: a program waits for each page when it is first used,
    /// and for 64 MiB of small ones that takes longer than to fill them.
    pub fn expect(pointer: *mut u8, size: usize) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if size >= Self::LARGE {
            use std::ffi::{c_int, c_void};
            unsafe extern "C" {
                fn madvise(start: *mut c_void, size: usize, advice: c_int) -> c_int;
            }
            const HUGE_PAGES: c_int = 14;
            /// A multiple of the size of pages, whatever that is.
            const PAGE: usize = 64 << 10;
            let before = pointer.addr().next_multiple_of(PAGE) - pointer.addr();
            let whole = (size - before) / PAGE * PAGE;
            // SAFETY: the range lies in the memory. This is a hint, and changes
            // nothing that is in it; if the system refuses, nothing is lost.
            let _ = unsafe { madvise(pointer.wrapping_add(before).cast(), whole, HUGE_PAGES) };
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let _ = (pointer, size);
    }
}

/// Zeroed memory of the host, aligned for vectors and caches.
pub struct AlignedMemory {
    pointer: NonNull<u8>,
    size: usize,
    /// What the allocator gave, which `pointer` is inside of.
    start: NonNull<u8>,
    layout: Layout,
}

impl AlignedMemory {
    pub const ALIGN: usize = 128;
    /// What every allocator aligns to by itself. Asked for more, Rust's writes
    /// the zeros itself, so that all of the memory is taken from the system at
    /// once; otherwise a page is taken when it is first used.
    const NATURAL: usize = 8;

    pub fn new(size: usize) -> Result<Self> {
        let failed = Error::OutOfMemory { bytes: size as u64 };
        let layout = size.checked_add(Self::ALIGN).map(|bytes| Layout::from_size_align(bytes, Self::NATURAL));
        let Some(Ok(layout)) = layout else { return Err(failed) };
        // SAFETY: the layout has a size.
        let start = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) }).ok_or(failed)?;
        let before = start.addr().get().next_multiple_of(Self::ALIGN) - start.addr().get();
        // SAFETY: less than `ALIGN` bytes on, `size` bytes are left.
        let pointer = unsafe { start.add(before) };
        Ok(Self { pointer, size, start, layout })
    }

    pub fn pointer(&self) -> NonNull<u8> {
        self.pointer
    }

    pub fn size(&self) -> usize {
        self.size
    }
}

impl Drop for AlignedMemory {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout, and nothing else frees it.
        unsafe { std::alloc::dealloc(self.start.as_ptr(), self.layout) };
    }
}

pub struct HostAllocation {
    pointer: NonNull<u8>,
    size: u64,
    location: MemoryLocation,
    /// `None` for memory that belongs to someone else.
    _memory: Option<AlignedMemory>,
}

// SAFETY: plain memory; who may touch it when is up to the frontend.
unsafe impl Send for HostAllocation {}
// SAFETY: as above.
unsafe impl Sync for HostAllocation {}

impl HostAllocation {
    pub fn new(size: u64, location: MemoryLocation) -> Result<Self> {
        let bytes = usize::try_from(size).ok().and_then(|size| size.checked_next_multiple_of(16));
        let memory = AlignedMemory::new(bytes.ok_or(Error::OutOfMemory { bytes: size })?)?;
        Ok(Self { pointer: memory.pointer(), size, location, _memory: Some(memory) })
    }

    /// # Safety
    ///
    /// The memory must stay valid until the allocation is dropped.
    pub unsafe fn import(pointer: NonNull<u8>, size: u64) -> Self {
        Self { pointer, size, location: MemoryLocation::HostRead, _memory: None }
    }
}

impl Allocation for HostAllocation {
    fn address(&self) -> u64 {
        self.pointer.as_ptr().expose_provenance() as u64
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn mapped(&self) -> Option<NonNull<u8>> {
        Some(self.pointer)
    }

    fn location(&self) -> MemoryLocation {
        self.location
    }

    fn is_slow_to_read(&self) -> bool {
        false
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::HostMemory;

    #[test]
    fn copies_are_whole_wherever_they_begin() {
        let size = HostMemory::LARGE + 1000;
        let source: Vec<u8> = (0..size).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        for (from, to, length) in [(0, 0, size), (1, 3, size - 7), (16, 80, size - 200), (63, 1, 900), (5, 5, 0)] {
            let mut target = vec![0xA5u8; size + 200];
            // SAFETY: both ranges lie in their vectors.
            unsafe { HostMemory::copy(source.as_ptr().add(from), target.as_mut_ptr().add(to), length) };
            assert!(target[to..to + length] == source[from..from + length], "{from} to {to}");
            assert!(target[..to].iter().chain(&target[to + length..]).all(|byte| *byte == 0xA5), "{from} to {to}");
        }
    }
}
