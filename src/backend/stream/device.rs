//! A device, its functions, and whether it is lost.

use super::driver::{StreamDriver, StreamFunctions, VendorFunctions};
use super::reclaimer::DroppedMemory;
use crate::device::BackendKind;
use crate::error::{Error, Result};
use std::ffi::{c_int, c_void};
use std::sync::PoisonError;

/// One device of a driver.
#[derive(Clone, Copy)]
pub(super) struct StreamDevice {
    pub(super) driver: &'static StreamDriver,
    pub(super) index: c_int,
    /// CUDA's context; HIP has one for each device by itself.
    pub(super) context: *mut c_void,
}

// SAFETY: contexts can be used from any thread.
unsafe impl Send for StreamDevice {}
// SAFETY: as above.
unsafe impl Sync for StreamDevice {}

impl StreamDevice {
    /// Makes this device the one the calling thread works with, and gives the
    /// functions to do so.
    pub(super) fn functions(&self) -> Result<&'static StreamFunctions> {
        self.expect_working()?;
        // SAFETY: the context and the device exist.
        let code = unsafe {
            match &self.driver.vendor {
                VendorFunctions::CUDA { set_context, .. } => set_context(self.context),
                VendorFunctions::HIP { set_device, .. } => set_device(self.index),
            }
        };
        // With a device that exists this only fails in HIP once it refuses everything. It says
        // so with many codes, which mean something else at other times.
        let is_hip = self.driver.kind == BackendKind::HIP;
        self.check(code).map_err(|error| if is_hip { self.lose(error) } else { error })?;
        Ok(&self.driver.functions)
    }

    /// The error of a code. If it means that the device is lost, everyone who asks gets to
    /// know from then on.
    pub(super) fn check(&self, code: c_int) -> Result<()> {
        match self.driver.check(code) {
            Err(error @ Error::DeviceLost { .. }) => Err(self.lose(error)),
            result => result,
        }
    }

    /// An error if the device is known to be lost.
    fn expect_working(&self) -> Result<()> {
        let lost = self.driver.lost.read().unwrap_or_else(PoisonError::into_inner);
        lost.iter().find(|(index, _)| *index == self.index).map_or(Ok(()), |(_, error)| Err(error.clone()))
    }

    /// Notes that the device is lost, and gives the error that says so. What waits for work
    /// has to hear the same from every event: were some of them still taken for unfinished,
    /// nobody would learn that their results are missing.
    pub(super) fn lose(&self, error: Error) -> Error {
        let error = match error {
            lost @ Error::DeviceLost { .. } => lost,
            other => Error::DeviceLost { backend: self.driver.kind, message: other.to_string() },
        };
        let mut lost = self.driver.lost.write().unwrap_or_else(PoisonError::into_inner);
        match lost.iter().find(|(index, _)| *index == self.index) {
            Some((_, first)) => first.clone(),
            None => {
                lost.push((self.index, error.clone()));
                error
            }
        }
    }

    /// Lets a stream copy so many bytes.
    ///
    /// # Safety
    ///
    /// Both ranges must exist until the stream has done the copy.
    pub(super) unsafe fn copy(&self, to: u64, from: u64, size: u64, stream: *mut c_void) -> Result<()> {
        const DEFAULT: c_int = 4;
        // SAFETY: up to the caller.
        self.check(unsafe {
            match &self.driver.vendor {
                VendorFunctions::CUDA { copy, .. } => copy(to, from, size as usize, stream),
                VendorFunctions::HIP { copy, .. } => copy(to, from, size as usize, DEFAULT, stream),
            }
        })
    }

    /// Gives memory back to the driver. What cannot be freed is lost, but nothing breaks.
    pub(super) fn free(&self, memory: DroppedMemory) {
        let Ok(functions) = self.functions() else { return };
        // SAFETY: this was the only owner, and the frontend dropped it after
        // all work that uses it.
        unsafe {
            if memory.host.is_null() { (functions.free)(memory.address) } else { (functions.free_host)(memory.host) }
        };
    }
}
