//! A device that computes nothing: what a build script rehearses a program on.

use super::{Arguments, Backend, Memory, Program};
use crate::device::{DeviceInfo, Engine};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use std::any::Any;
use std::sync::{Arc, Mutex, PoisonError};

/// A device that looks like another one, and collects the kernels that it is
/// asked for instead of running them.
///
/// Copies from and to the host work, so that a program reads what it wrote.
/// Whatever kernels should have written stays zero.
pub struct IdleBackend {
    info: DeviceInfo,
    target: Target,
    kernels: Arc<Mutex<Vec<Kernel>>>,
}

impl IdleBackend {
    /// A device with the looks of `info` and `target`. Each kernel that it is asked
    /// to compile is added to `kernels`.
    pub fn new(info: DeviceInfo, target: Target, kernels: Arc<Mutex<Vec<Kernel>>>) -> Self {
        Self { info, target, kernels }
    }
}

impl Backend for IdleBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn allocate(&self, bytes: u64) -> Result<Arc<dyn Memory>> {
        let size = usize::try_from(bytes).map_err(|_| Error::OutOfMemory(format!("the host has no {bytes} bytes")))?;
        Ok(Arc::new(IdleMemory(Mutex::new(vec![0; size]))))
    }

    fn compile(&self, kernel: Kernel) -> Result<Arc<dyn Program>> {
        self.kernels.lock().unwrap_or_else(PoisonError::into_inner).push(kernel);
        Ok(Arc::new(IdleProgram))
    }

    unsafe fn run(&self, _: &Arc<dyn Program>, _: Arguments, _: [u32; 3]) -> Result<()> {
        Ok(())
    }

    fn wait(&self) -> Result<()> {
        Ok(())
    }
}

struct IdleMemory(Mutex<Vec<u8>>);

impl IdleMemory {
    /// Runs `copy` with the bytes of a range.
    fn part(&self, offset: u64, count: usize, copy: impl FnOnce(&mut [u8])) -> Result<()> {
        let mut bytes = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let start = usize::try_from(offset).ok();
        let range = start.and_then(|start| Some(start..start.checked_add(count)?));
        let part = range.and_then(|range| bytes.get_mut(range));
        let part =
            part.ok_or_else(|| Error::Invalid(format!("{count} bytes at {offset} are outside of the memory")))?;
        copy(part);
        Ok(())
    }
}

impl Memory for IdleMemory {
    fn bytes(&self) -> u64 {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).len() as u64
    }

    fn read(&self, offset: u64, data: &mut [u8]) -> Result<()> {
        self.part(offset, data.len(), |part| data.copy_from_slice(part))
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        self.part(offset, data.len(), |part| part.copy_from_slice(data))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct IdleProgram;

impl Program for IdleProgram {
    fn engine(&self) -> Engine {
        Engine::Precompiled
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
