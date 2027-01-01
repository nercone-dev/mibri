use super::Memory;
use crate::error::Result;
use std::ptr::NonNull;

/// What the library of the system takes for a distance in a file (`off_t`).
#[cfg(all(
    target_pointer_width = "32",
    any(target_os = "linux", target_os = "android"),
    not(any(target_env = "musl", target_env = "ohos", target_arch = "riscv32"))
))]
type Distance = i32;
#[cfg(not(all(
    target_pointer_width = "32",
    any(target_os = "linux", target_os = "android"),
    not(any(target_env = "musl", target_env = "ohos", target_arch = "riscv32"))
)))]
type Distance = i64;

unsafe extern "C" {
    fn mmap(address: *mut u8, bytes: usize, access: i32, flags: i32, file: i32, offset: Distance) -> *mut u8;
    fn munmap(address: *mut u8, bytes: usize) -> i32;
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    fn mprotect(address: *mut u8, bytes: usize, access: i32) -> i32;
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
unsafe extern "C" {
    fn pthread_jit_write_protect_np(protect: i32);
    fn sys_icache_invalidate(start: *mut u8, bytes: usize);
}

#[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
impl Memory {
    /// Tells every processor that the code at some addresses is new: what its
    /// caches hold of them is written back, and read again before it runs. `false` if
    /// the system refuses.
    ///
    /// # Safety
    ///
    /// The addresses are mapped.
    unsafe fn renew(address: *mut u8, bytes: usize) -> bool {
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
        true
    }
}

/// The processors whose programs ask the system to do this: of ARM with 32 bits, and
/// of RISC-V, where a program only reaches the cache of the processor that it is on.
#[cfg(any(target_arch = "arm", target_arch = "riscv32", target_arch = "riscv64"))]
impl Memory {
    /// The number of `cacheflush`, or of `riscv_flush_icache`. Both take the first
    /// address, the last one, and a zero.
    const RENEW: std::ffi::c_long = if cfg!(target_arch = "arm") { 0x0f_0002 } else { 259 };

    /// As on the other processors.
    ///
    /// # Safety
    ///
    /// The addresses are mapped.
    unsafe fn renew(address: *mut u8, bytes: usize) -> bool {
        unsafe extern "C" {
            fn syscall(number: std::ffi::c_long, ...) -> std::ffi::c_long;
        }
        // SAFETY: the call changes nothing but what caches hold.
        unsafe { syscall(Self::RENEW, address, address.add(bytes), 0 as std::ffi::c_long) == 0 }
    }
}

/// Any other processor, for which no machine writes code.
#[cfg(not(any(target_arch = "aarch64", target_arch = "arm", target_arch = "riscv32", target_arch = "riscv64", target_arch = "x86", target_arch = "x86_64")))]
impl Memory {
    unsafe fn renew(_address: *mut u8, _bytes: usize) -> bool {
        true
    }
}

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

    pub(super) fn map(bytes: usize) -> Result<Self> {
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
    pub(super) fn fill(&self, code: &[u8]) -> Result<()> {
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
    pub(super) fn fill(&self, code: &[u8]) -> Result<()> {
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
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        if unsafe { !Self::renew(address, code.len()) } {
            return Err(Self::refused(&format!("the caches are not renewed, {}", std::io::Error::last_os_error())));
        }
        Ok(())
    }

    pub(super) fn unmap(&mut self) {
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
