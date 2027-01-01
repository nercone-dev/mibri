use super::Memory;
use crate::error::Result;
use std::ptr::NonNull;

unsafe extern "system" {
    fn VirtualAlloc(address: *mut u8, bytes: usize, kind: u32, access: u32) -> *mut u8;
    fn VirtualProtect(address: *mut u8, bytes: usize, access: u32, old: *mut u32) -> i32;
    fn VirtualFree(address: *mut u8, bytes: usize, kind: u32) -> i32;
    fn FlushInstructionCache(process: *mut u8, address: *const u8, bytes: usize) -> i32;
    fn GetCurrentProcess() -> *mut u8;
}

impl Memory {
    /// `MEM_COMMIT | MEM_RESERVE`.
    const COMMITTED: u32 = 0x3000;
    /// `MEM_RELEASE`.
    const RELEASED: u32 = 0x8000;
    /// `PAGE_READWRITE`.
    const WRITTEN: u32 = 0x04;
    /// `PAGE_EXECUTE_READ`.
    const RUN: u32 = 0x20;

    pub(super) fn map(bytes: usize) -> Result<Self> {
        // SAFETY: asks for new memory, which touches nothing that exists.
        let address = unsafe { VirtualAlloc(std::ptr::null_mut(), bytes, Self::COMMITTED, Self::WRITTEN) };
        match NonNull::new(address) {
            Some(address) => Ok(Self { address, bytes }),
            None => Err(Self::refused(&format!("VirtualAlloc failed, {}", std::io::Error::last_os_error()))),
        }
    }

    pub(super) fn fill(&self, code: &[u8]) -> Result<()> {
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

    pub(super) fn unmap(&mut self) {
        // SAFETY: the address is that of the allocation, which nothing runs any
        // more: whoever runs the code borrows the memory.
        unsafe { VirtualFree(self.address.as_ptr(), 0, Self::RELEASED) };
    }
}
