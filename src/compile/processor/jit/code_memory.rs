//! Memory for machine code.

use crate::system::System;
use cranelift_jit::{BranchProtection, JITMemoryKind, JITMemoryProvider};
use cranelift_module::ModuleResult;
use std::ffi::{c_int, c_void};
use std::io;
use std::ptr::NonNull;
use std::sync::OnceLock;

unsafe extern "C" {
    fn mmap(
        address: *mut c_void,
        size: usize,
        protection: c_int,
        flags: c_int,
        file: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(address: *mut c_void, size: usize) -> c_int;
    #[cfg(target_arch = "aarch64")]
    fn pthread_jit_write_protect_np(enabled: c_int);
    fn sys_icache_invalidate(start: *mut c_void, size: usize);
}

/// Memory for code as macOS wants it: made for that from the start, and for
/// each thread either to write to or to run.
///
/// A program with the hardened runtime gets such memory if it has the
/// entitlement `com.apple.security.cs.allow-jit`, and an error otherwise. With
/// memory that becomes executable later there is no error: the system ends the
/// program when it runs the code.
#[derive(Default)]
pub(super) struct CodeMemory {
    parts: Vec<(NonNull<c_void>, usize)>,
    /// Whether this thread can write to memory for code, and not run any.
    is_writing: bool,
}

impl CodeMemory {
    /// `MAP_PRIVATE | MAP_ANON`
    const NEW: c_int = 0x0002 | 0x1000;

    /// Whether Rosetta translates the program. It may go on running its translation of code that
    /// is gone, if other code comes to the same address.
    fn is_translated() -> bool {
        static IS_TRANSLATED: OnceLock<bool> = OnceLock::new();
        *IS_TRANSLATED.get_or_init(|| System::number(c"sysctl.proc_translated") == Some(1))
    }

    /// Gives memory back to the system.
    ///
    /// # Safety
    ///
    /// It was mapped with this size, and nothing uses it.
    unsafe fn unmap(start: *mut c_void, size: usize) {
        /// `MAP_FIXED`: in place of what is there.
        const FIXED: c_int = 0x0010;
        const NO_ACCESS: c_int = 0;
        if Self::is_translated() {
            // Only the address stays, so that no code gets it again. (If that fails, so does the memory.)
            // SAFETY: the caller vouches for the memory.
            unsafe { mmap(start, size, NO_ACCESS, Self::NEW | FIXED, -1, 0) };
        } else {
            // SAFETY: as above.
            unsafe { munmap(start, size) };
        }
    }

    /// Lets the thread write, or run code again. That is only allowed if there
    /// is memory for code: otherwise the system ends the program.
    fn set_writing(&mut self, is_writing: bool) {
        if self.is_writing != is_writing {
            self.is_writing = is_writing;
            // (Processors of Intel have no such protection, and macOS before 11 no such function.)
            // SAFETY: the declaration follows `pthread.h`. Kernels are compiled by
            // one thread, which runs no code between the two calls.
            #[cfg(target_arch = "aarch64")]
            unsafe {
                pthread_jit_write_protect_np(!is_writing as c_int)
            };
        }
    }
}

// SAFETY: the memory belongs to this alone, and any thread can give it back.
unsafe impl Send for CodeMemory {}

impl JITMemoryProvider for CodeMemory {
    fn allocate(&mut self, size: usize, _align: u64, kind: JITMemoryKind) -> io::Result<*mut u8> {
        const READ_WRITE_EXECUTE: c_int = 1 | 2 | 4;
        /// `MAP_JIT`
        const FOR_CODE: c_int = 0x0800;
        if !matches!(kind, JITMemoryKind::Executable) {
            return Err(io::Error::other("kernels have no data of their own"));
        }
        let size = size.max(1);
        // SAFETY: the declaration follows `sys/mman.h`, and new memory touches
        // nothing else. It starts with a page, which is aligned enough.
        let memory = unsafe { mmap(std::ptr::null_mut(), size, READ_WRITE_EXECUTE, Self::NEW | FOR_CODE, -1, 0) };
        match NonNull::new(memory) {
            // (A failure is -1.)
            Some(start) if memory.addr() != usize::MAX => {
                self.parts.push((start, size));
                self.set_writing(true);
                Ok(start.as_ptr().cast())
            }
            _ => Err(io::Error::last_os_error()),
        }
    }

    unsafe fn free_memory(&mut self) {
        // (If compiling failed on the way.)
        self.set_writing(false);
        for (start, size) in self.parts.drain(..) {
            // SAFETY: it was mapped with this size, and the caller says that
            // nothing uses it.
            unsafe { Self::unmap(start.as_ptr(), size) };
        }
    }

    fn finalize(&mut self, _branch_protection: BranchProtection) -> ModuleResult<()> {
        self.set_writing(false);
        for (start, size) in &self.parts {
            // SAFETY: the declaration follows `libkern/OSCacheControl.h`, and the
            // memory is mapped.
            unsafe { sys_icache_invalidate(start.as_ptr(), *size) };
        }
        Ok(())
    }
}
