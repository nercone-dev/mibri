// (Only Linux is known to renew the caches of every processor of ARM with 32 bits and
// of RISC-V.)
#[cfg(all(
    any(target_pointer_width = "64", target_arch = "arm", target_arch = "riscv32", target_arch = "x86"),
    any(
        target_os = "linux",
        target_os = "android",
        all(
            not(any(target_arch = "arm", target_arch = "riscv32", target_arch = "riscv64")),
            any(target_os = "macos", target_os = "freebsd", target_os = "netbsd", target_os = "openbsd", target_os = "dragonfly")
        )
    )
))]
mod unix;
#[cfg(windows)]
mod windows;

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

#[cfg(not(any(
    windows,
    all(
        any(target_pointer_width = "64", target_arch = "arm", target_arch = "riscv32", target_arch = "x86"),
        any(
            target_os = "linux",
            target_os = "android",
            all(
                not(any(target_arch = "arm", target_arch = "riscv32", target_arch = "riscv64")),
                any(target_os = "macos", target_os = "freebsd", target_os = "netbsd", target_os = "openbsd", target_os = "dragonfly")
            )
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
