//! What HIP says about devices.

use crate::backend::stream::StreamDriver;
use crate::error::{Error, Result};
use std::ffi::c_int;

/// What the driver says about a device, in the layout it has had since HIP 6.
#[repr(C, align(8))]
pub(super) struct Properties([u8; 4096]);

impl Properties {
    // Where each of them is, in bytes.
    const SHARED_MEMORY: usize = 296;
    const MAX_INVOCATIONS: usize = 320;
    const MAX_WORKGROUP: usize = 324;
    const MAX_GROUPS: usize = 336;
    const INTEGRATED: usize = 396;
    const ARCHITECTURE: usize = 1160;

    pub(super) fn new(driver: &StreamDriver, index: usize) -> Result<Box<Self>> {
        let mut properties = Box::new(Self([0; 4096]));
        // SAFETY: the function exists since HIP 6 and writes 1472 bytes.
        unsafe {
            let function: unsafe extern "C" fn(*mut Self, c_int) -> c_int = driver
                .library
                .get(c"hipGetDevicePropertiesR0600")
                .map_err(|e| Error::Unavailable(format!("the HIP driver is older than 6: {e}")))?;
            driver.check(function(&mut *properties, index as c_int))?;
        }
        Ok(properties)
    }

    pub(super) fn shared_memory(&self) -> u32 {
        self.number(Self::SHARED_MEMORY)
    }

    pub(super) fn max_invocations(&self) -> u32 {
        self.number(Self::MAX_INVOCATIONS)
    }

    pub(super) fn max_workgroup(&self) -> [u32; 3] {
        self.numbers(Self::MAX_WORKGROUP)
    }

    pub(super) fn max_groups(&self) -> [u32; 3] {
        self.numbers(Self::MAX_GROUPS)
    }

    pub(super) fn is_integrated(&self) -> bool {
        self.number(Self::INTEGRATED) != 0
    }

    /// As HIP's compiler calls it, such as `gfx1200`.
    pub(super) fn architecture(&self) -> String {
        let name = self.0[Self::ARCHITECTURE..Self::ARCHITECTURE + 256].iter().take_while(|byte| **byte != 0);
        name.map(|byte| char::from(*byte)).collect()
    }

    fn number(&self, offset: usize) -> u32 {
        u32::from_ne_bytes(std::array::from_fn(|i| self.0[offset + i]))
    }

    fn numbers(&self, offset: usize) -> [u32; 3] {
        std::array::from_fn(|i| self.number(offset + i * 4))
    }
}
