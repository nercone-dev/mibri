//! A device that does nothing, but looks like another one: programs can go
//! through their work on it, for what they ask of a device to be seen.

use super::host::HostAllocation;
use super::{Allocation, Backend, Command, Program, QueueObject, SamplerObject, TextureObject};
use crate::atomic::AtomicU64;
use crate::buffer::MemoryLocation;
use crate::commands::Fence;
use crate::device::{DeviceInfo, QueueKind};
use crate::error::Result;
use crate::ir::{Kernel, Target};
use crate::memory::MemoryStatus;
use crate::precompile::Profile;
use crate::render::PipelineState;
use crate::texture::{SamplerDescriptor, TextureDescriptor};
use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

pub struct IdleBackend {
    profile: Profile,
}

impl IdleBackend {
    pub fn new(profile: Profile) -> Self {
        Self { profile }
    }
}

struct IdleProgram;

impl Program for IdleProgram {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A texture or sampler.
struct IdleObject;

impl TextureObject for IdleObject {
    fn handle(&self, _storage: bool) -> Option<u64> {
        Some(0)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl SamplerObject for IdleObject {
    fn handle(&self) -> u64 {
        0
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Everything is done as soon as it is submitted.
struct IdleQueue(AtomicU64);

impl QueueObject for IdleQueue {
    unsafe fn submit(&self, _commands: Arc<Vec<Command>>, _waits: &[Fence]) -> Result<u64> {
        Ok(self.0.fetch_add(1, Ordering::Relaxed) + 1)
    }

    fn is_done(&self, _submission: u64) -> Result<bool> {
        Ok(true)
    }

    fn wait(&self, _submission: u64, _timeout: Option<Duration>) -> Result<()> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Backend for IdleBackend {
    fn info(&self) -> &DeviceInfo {
        &self.profile.info
    }

    fn target(&self) -> &Target {
        &self.profile.target
    }

    fn profile(&self) -> Option<Profile> {
        Some(self.profile.clone())
    }

    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>> {
        Ok(Arc::new(HostAllocation::new(size, location)?))
    }

    fn memory(&self) -> Result<MemoryStatus> {
        let total = self.profile.info.memory;
        Ok(MemoryStatus { total, available: total })
    }

    unsafe fn import(&self, pointer: NonNull<u8>, size: u64) -> Result<Arc<dyn Allocation>> {
        // SAFETY: passed on to the caller.
        Ok(Arc::new(unsafe { HostAllocation::import(pointer, size) }))
    }

    fn compile(&self, _kernel: &Kernel) -> Result<Arc<dyn Program>> {
        Ok(Arc::new(IdleProgram))
    }

    fn queue(&self, _kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        Ok(Arc::new(IdleQueue(AtomicU64::new(0))))
    }

    fn texture(&self, _descriptor: &TextureDescriptor) -> Result<Arc<dyn TextureObject>> {
        Ok(Arc::new(IdleObject))
    }

    fn sampler(&self, _descriptor: &SamplerDescriptor) -> Result<Arc<dyn SamplerObject>> {
        Ok(Arc::new(IdleObject))
    }

    fn pipeline(&self, _vertex: &Kernel, _fragment: &Kernel, _state: &PipelineState) -> Result<Arc<dyn Program>> {
        Ok(Arc::new(IdleProgram))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
