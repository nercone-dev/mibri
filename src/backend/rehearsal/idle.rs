//! A device that runs no kernels, but looks like another one: programs can go
//! through their work on it, for what they ask of a device to be seen.

use crate::backend::{
    Allocation, Backend, Command, HostAllocation, PipelineState, Program, QueueObject, SamplerObject, TextureObject,
};
use crate::buffer::MemoryLocation;
use crate::commands::Fence;
use crate::device::{DeviceInfo, QueueKind};
use crate::error::Result;
use crate::ir::{Kernel, Target};
use crate::precompile::Profile;
use crate::system::{AtomicU64, Lock, MemoryStatus};
use crate::texture::{SamplerDescriptor, TextureDescriptor};
use std::any::Any;
use std::ptr::NonNull;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Looks like the device of a [`Profile`]. Copies and fills are done, and nothing else.
pub struct IdleBackend {
    profile: Profile,
    /// Held by the queue that copies: others may do so at the same time, and nothing
    /// else keeps them apart.
    turn: Arc<Mutex<()>>,
}

impl IdleBackend {
    pub fn new(profile: Profile) -> Self {
        Self { profile, turn: Arc::default() }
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

    unsafe fn import(&self, pointer: NonNull<u8>, size: u64) -> Result<Arc<dyn Allocation>> {
        // SAFETY: passed on to the caller.
        Ok(Arc::new(unsafe { HostAllocation::import(pointer, size) }))
    }

    fn memory(&self) -> Result<MemoryStatus> {
        let total = self.profile.info.memory;
        Ok(MemoryStatus { total, available: total })
    }

    fn compile(&self, _kernel: &Kernel) -> Result<Arc<dyn Program>> {
        Ok(Arc::new(IdleProgram))
    }

    fn queue(&self, _kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        Ok(Arc::new(IdleQueue { last: AtomicU64::new(0), turn: self.turn.clone() }))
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
struct IdleQueue {
    last: AtomicU64,
    turn: Arc<Mutex<()>>,
}

impl IdleQueue {
    /// Where the host finds these bytes. (All memory here is the host's.)
    fn place((memory, offset): &(Arc<dyn Allocation>, u64)) -> Option<*mut u8> {
        memory.mapped().map(|start| start.as_ptr().wrapping_add(*offset as usize))
    }

    /// Does what needs no kernel, so that programs read what they wrote.
    ///
    /// # Safety
    ///
    /// The ranges of the command lie in their memory, which nobody else uses.
    unsafe fn run(command: &Command) {
        match command {
            Command::Copy { from, to, size } => {
                if let (Some(from), Some(to)) = (Self::place(from), Self::place(to)) {
                    // SAFETY: passed on to the caller. (They may be parts of the same memory.)
                    unsafe { std::ptr::copy(from, to, *size as usize) };
                }
            }
            Command::Fill { memory, offset, size, value } => {
                if let Some(start) = Self::place(&(memory.clone(), *offset)) {
                    for word in 0..*size as usize / 4 {
                        // SAFETY: as above.
                        unsafe { start.cast::<u32>().add(word).write_unaligned(*value) };
                    }
                }
            }
            // There are no texels, and the memory may hold what was read before.
            Command::CopyFromTexture { texture, region, to } => {
                if let Some(to) = Self::place(to) {
                    // SAFETY: as above.
                    unsafe { to.write_bytes(0, texture.descriptor.region_size(region) as usize) };
                }
            }
            Command::Dispatch { .. } | Command::CopyToTexture { .. } | Command::Render(_) | Command::Barrier => {}
        }
    }
}

impl QueueObject for IdleQueue {
    unsafe fn submit(&self, commands: Arc<Vec<Command>>, _waits: &[Fence]) -> Result<u64> {
        let _alone = Lock::get(&self.turn);
        // SAFETY: the ranges are right, as the caller promises, and only one queue runs.
        commands.iter().for_each(|command| unsafe { Self::run(command) });
        Ok(self.last.fetch_add(1, Ordering::Relaxed) + 1)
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
