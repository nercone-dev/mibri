use crate::error::{Error, Result};
use std::ptr::NonNull;

/// Memory that holds machine code, which the processor can run.
///
/// No thread can ever write to it and run it at the same time. Where the system
/// does not let a program make code (iOS, or a hardened program without the right
/// to), [`Memory::new`] fails with [`Error::Unavailable`].
#[derive(Debug)]
pub struct Memory {
    address: NonNull<u8>,
    bytes: usize,
}

// SAFETY: nothing writes to the memory after `new`, and reading and running it
// can be done from every thread.
unsafe impl Send for Memory {}
// SAFETY: as above.
unsafe impl Sync for Memory {}

#[cfg(all(
    target_pointer_width = "64",
    any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    )
))]
unsafe extern "C" {
    fn mmap(address: *mut u8, bytes: usize, access: i32, flags: i32, file: i32, offset: i64) -> *mut u8;
    fn munmap(address: *mut u8, bytes: usize) -> i32;
}

#[cfg(all(
    target_pointer_width = "64",
    any(
        target_os = "linux",
        target_os = "android",
        all(target_os = "macos", not(target_arch = "aarch64")),
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    )
))]
unsafe extern "C" {
    fn mprotect(address: *mut u8, bytes: usize, access: i32) -> i32;
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
unsafe extern "C" {
    fn pthread_jit_write_protect_np(protect: i32);
    fn sys_icache_invalidate(start: *mut u8, bytes: usize);
}

#[cfg(all(
    target_arch = "aarch64",
    target_pointer_width = "64",
    any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    )
))]
impl Memory {
    /// Tells every processor that the code at some addresses is new: what its
    /// caches hold of them is written back, and read again before it runs.
    ///
    /// # Safety
    ///
    /// The addresses are mapped.
    unsafe fn renew(address: *mut u8, bytes: usize) {
        let caches: u64;
        // SAFETY: programs may read the register that says how long the lines of
        // the caches are, and may name lines of their own memory to the caches.
        unsafe {
            std::arch::asm!("mrs {caches}, ctr_el0", caches = out(reg) caches, options(nomem, nostack, preserves_flags));
            // (Lengths are powers of two, in words of four bytes.)
            let (data, code) = (4usize << (caches >> 16 & 15), 4usize << (caches & 15));
            let (start, end) = (address.addr(), address.addr() + bytes);
            for line in (start & !(data - 1)..end).step_by(data) {
                std::arch::asm!("dc cvau, {line}", line = in(reg) line, options(nostack, preserves_flags));
            }
            std::arch::asm!("dsb ish", options(nostack, preserves_flags));
            for line in (start & !(code - 1)..end).step_by(code) {
                std::arch::asm!("ic ivau, {line}", line = in(reg) line, options(nostack, preserves_flags));
            }
            std::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
        }
    }
}

#[cfg(windows)]
unsafe extern "system" {
    fn VirtualAlloc(address: *mut u8, bytes: usize, kind: u32, access: u32) -> *mut u8;
    fn VirtualProtect(address: *mut u8, bytes: usize, access: u32, old: *mut u32) -> i32;
    fn VirtualFree(address: *mut u8, bytes: usize, kind: u32) -> i32;
    fn FlushInstructionCache(process: *mut u8, address: *const u8, bytes: usize) -> i32;
    fn GetCurrentProcess() -> *mut u8;
}

impl Memory {
    /// Memory with a copy of `code`, ready to run.
    pub fn new(code: &[u8]) -> Result<Self> {
        if code.is_empty() {
            return Err(Error::Invalid("there is no code to run".to_owned()));
        }
        let memory = Self::map(code.len())?;
        memory.fill(code)?;
        Ok(memory)
    }

    /// Where the code starts.
    pub fn address(&self) -> *const u8 {
        self.address.as_ptr()
    }

    /// The length of the code in bytes.
    pub fn len(&self) -> usize {
        self.bytes
    }

    /// Never: memory holds code.
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    fn refused(what: &str) -> Error {
        Error::Unavailable(format!("the system does not let this program make machine code: {what}"))
    }
}

#[cfg(all(
    target_pointer_width = "64",
    any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    )
))]
impl Memory {
    const READ: i32 = 1;
    const WRITE: i32 = 2;
    const RUN: i32 = 4;
    const PRIVATE: i32 = 2;

    #[cfg(all(any(target_os = "linux", target_os = "android"), not(target_arch = "mips64")))]
    const ANONYMOUS: i32 = 0x20;
    #[cfg(all(any(target_os = "linux", target_os = "android"), target_arch = "mips64"))]
    const ANONYMOUS: i32 = 0x800;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const ANONYMOUS: i32 = 0x1000;

    /// Tells macOS that the memory is for code that the program makes (`MAP_JIT`):
    /// a hardened program gets none without it.
    #[cfg(target_os = "macos")]
    const MADE: i32 = 0x800;
    #[cfg(not(target_os = "macos"))]
    const MADE: i32 = 0;

    /// On Apple's processors memory for made code is mapped to be written and run,
    /// and each thread has one of the two at a time: this one writes during `fill`
    /// only. Everywhere else the memory is written first and made runnable then.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    const MAPPED: i32 = Self::READ | Self::WRITE | Self::RUN;
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    const MAPPED: i32 = Self::READ | Self::WRITE;

    fn map(bytes: usize) -> Result<Self> {
        let flags = Self::PRIVATE | Self::ANONYMOUS | Self::MADE;
        // SAFETY: asks for new memory, which touches nothing that exists.
        let address = unsafe { mmap(std::ptr::null_mut(), bytes, Self::MAPPED, flags, -1, 0) };
        // (`MAP_FAILED` is the address -1.)
        match NonNull::new(address).filter(|address| address.as_ptr() as usize != usize::MAX) {
            Some(address) => Ok(Self { address, bytes }),
            None => Err(Self::refused(&format!("mmap failed, {}", std::io::Error::last_os_error()))),
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn fill(&self, code: &[u8]) -> Result<()> {
        let address = self.address.as_ptr();
        // SAFETY: the memory is mapped with at least `code.len()` bytes and nothing
        // else knows it yet. Between the two switches this thread can write to made
        // code and cannot run any, and it runs none here.
        unsafe {
            pthread_jit_write_protect_np(0);
            std::ptr::copy_nonoverlapping(code.as_ptr(), address, code.len());
            pthread_jit_write_protect_np(1);
            sys_icache_invalidate(address, code.len());
        }
        Ok(())
    }

    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    fn fill(&self, code: &[u8]) -> Result<()> {
        let address = self.address.as_ptr();
        // SAFETY: the memory is mapped writable with at least `code.len()` bytes,
        // and nothing else knows it yet.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), address, code.len()) };
        // SAFETY: the range is the whole mapping.
        if unsafe { mprotect(address, self.bytes, Self::READ | Self::RUN) } != 0 {
            return Err(Self::refused(&format!("mprotect failed, {}", std::io::Error::last_os_error())));
        }
        // SAFETY: the range is the code that was just written. A processor may
        // still hold what was at these addresses before.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self::renew(address, code.len());
        }
        Ok(())
    }

    fn unmap(&mut self) {
        let address = self.address.as_ptr();
        // Rosetta, which runs the code of Intel's processors on Apple's, keeps
        // its translation of code that is unmapped, and other threads then run it
        // in the place of code that comes to the same address later. It drops
        // the translation of code that is written over.
        // SAFETY: the range is the whole mapping, which nothing runs any more:
        // whoever runs the code borrows the memory.
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        unsafe {
            if mprotect(address, self.bytes, Self::READ | Self::WRITE) == 0 {
                std::ptr::write_bytes(address, 0, self.bytes);
            }
        }
        // SAFETY: as above.
        unsafe { munmap(address, self.bytes) };
    }
}

#[cfg(windows)]
impl Memory {
    /// `MEM_COMMIT | MEM_RESERVE`.
    const COMMITTED: u32 = 0x3000;
    /// `MEM_RELEASE`.
    const RELEASED: u32 = 0x8000;
    /// `PAGE_READWRITE`.
    const WRITTEN: u32 = 0x04;
    /// `PAGE_EXECUTE_READ`.
    const RUN: u32 = 0x20;

    fn map(bytes: usize) -> Result<Self> {
        // SAFETY: asks for new memory, which touches nothing that exists.
        let address = unsafe { VirtualAlloc(std::ptr::null_mut(), bytes, Self::COMMITTED, Self::WRITTEN) };
        match NonNull::new(address) {
            Some(address) => Ok(Self { address, bytes }),
            None => Err(Self::refused(&format!("VirtualAlloc failed, {}", std::io::Error::last_os_error()))),
        }
    }

    fn fill(&self, code: &[u8]) -> Result<()> {
        let address = self.address.as_ptr();
        let mut old = 0u32;
        // SAFETY: the memory is committed writable with at least `code.len()`
        // bytes, and nothing else knows it yet.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), address, code.len()) };
        // SAFETY: the range is the whole allocation, and `old` can be written.
        if unsafe { VirtualProtect(address, self.bytes, Self::RUN, &mut old) } == 0 {
            return Err(Self::refused(&format!("VirtualProtect failed, {}", std::io::Error::last_os_error())));
        }
        // SAFETY: the range is the code that was just written.
        if unsafe { FlushInstructionCache(GetCurrentProcess(), address, code.len()) } == 0 {
            return Err(Self::refused(&format!("FlushInstructionCache failed, {}", std::io::Error::last_os_error())));
        }
        Ok(())
    }

    fn unmap(&mut self) {
        // SAFETY: the address is that of the allocation, which nothing runs any
        // more: whoever runs the code borrows the memory.
        unsafe { VirtualFree(self.address.as_ptr(), 0, Self::RELEASED) };
    }
}

#[cfg(not(any(
    windows,
    all(
        target_pointer_width = "64",
        any(
            target_os = "linux",
            target_os = "android",
            target_os = "macos",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly"
        )
    )
)))]
impl Memory {
    fn map(_bytes: usize) -> Result<Self> {
        Err(Self::refused("no way to do so is known here"))
    }

    fn fill(&self, _code: &[u8]) -> Result<()> {
        Ok(())
    }

    fn unmap(&mut self) {}
}

impl Drop for Memory {
    fn drop(&mut self) {
        self.unmap();
    }
}
