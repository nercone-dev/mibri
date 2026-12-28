//! Recording is transactional. Dependencies are resolved only once the list
//! is complete, before it reaches a queue.

mod access;
mod dispatch;
mod losses;
mod plan;
mod queue;
mod schedule;
mod transfer;

pub use dispatch::Dispatch;
pub use plan::Plan;
pub use queue::Fence;
pub(crate) use queue::{Activity, Queue, Turn};

use crate::backend::{Allocation, Command};
use crate::device::{Device, Lock, QueueKind};
use crate::error::{Error, Result};
use crate::render::{Pass, Targets};
use schedule::Recording;
use std::sync::Arc;

/// Memory that small pieces are taken from, one after the other.
#[derive(Default)]
struct Room(Option<(Arc<dyn Allocation>, u64)>);

impl Room {
    /// `size` bytes and their offset, a multiple of 256. `make` gives new memory
    /// when there is too little left, of the size it is asked for: twice as
    /// much each time, so that a list with little to take gets little.
    fn take(
        &mut self,
        size: u64,
        make: impl FnOnce(u64) -> Result<Arc<dyn Allocation>>,
    ) -> Result<(Arc<dyn Allocation>, u64)> {
        const LARGE: u64 = 1 << 20;
        let (memory, offset) = match self.0.take() {
            Some((memory, used)) if memory.size() - used >= size => (memory, used),
            Some((memory, _)) => (make(size.max(LARGE.min(memory.size().saturating_mul(2))))?, 0),
            None => (make(size)?, 0),
        };
        let used = (offset + size).next_multiple_of(256).min(memory.size());
        self.0 = Some((memory.clone(), used));
        Ok((memory, offset))
    }
}

/// A list of work for a queue. Commands take effect as if they ran one after
/// the other; those that do not touch the same memory may run at the same
/// time.
pub struct Commands {
    device: Device,
    queue: Arc<Queue>,
    recording: Recording,
    waits: Vec<Fence>,
    staging: Room,
    /// For the sizes of indirect dispatches.
    counts: Room,
}

impl std::fmt::Debug for Commands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Commands")
            .field("device", &self.device)
            .field("length", &self.recording.len())
            .finish_non_exhaustive()
    }
}

impl Commands {
    pub(crate) fn new(device: &Device, queue: Arc<Queue>) -> Self {
        Self {
            device: device.clone(),
            queue,
            recording: Recording::default(),
            waits: Vec::new(),
            staging: Room::default(),
            counts: Room::default(),
        }
    }

    /// The device that the commands are for.
    pub fn device(&self) -> &Device {
        &self.device
    }

    pub(crate) fn push(&mut self, command: Command) {
        self.recording.push(command);
    }

    /// Algorithms and software rendering lower to several commands. Until
    /// all of them succeed the previous list must remain usable.
    pub(crate) fn together<R>(&mut self, record: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        let length = self.recording.len();
        let result = record(self);
        if result.is_err() {
            self.recording.truncate(length);
        }
        result
    }

    /// Starts this list only after the work of another queue is done.
    ///
    /// The fence can be one of another device. If neither driver can wait for the other,
    /// as with two different backends, [`submit`](Self::submit) waits.
    pub fn wait_for(&mut self, fence: &Fence) -> &mut Self {
        self.queue.follow(&mut self.waits, fence);
        self
    }

    pub(crate) fn check_device(&self, device: &Device) -> Result<()> {
        if device.is(&self.device) { Ok(()) } else { Err(Error::Invalid("a resource of another device".to_owned())) }
    }

    /// Draws to textures: `draw` gets the pass and gives it what to draw.
    pub fn render(
        &mut self,
        targets: &Targets<'_>,
        draw: impl FnOnce(&mut Pass<'_>) -> Result<()>,
    ) -> Result<&mut Self> {
        if self.queue.kind != QueueKind::General {
            return Err(Error::Invalid("render passes need a general queue".to_owned()));
        }
        for texture in targets.textures() {
            self.check_device(&texture.device)?;
        }
        let device = self.device.clone();
        let mut pass = Pass::new(&device, targets)?;
        draw(&mut pass)?;
        self.together(|commands| pass.finish(commands))?;
        Ok(self)
    }

    /// Whether nothing was recorded.
    pub fn is_empty(&self) -> bool {
        self.recording.len() == 0
    }

    /// Schedules independent commands together and keeps the result for
    /// repeated submission on this queue. See [`Plan`] for what stays fixed.
    pub fn finish(self) -> Plan {
        let (commands, batches) = self.recording.parallel();
        Plan::new(self.device, self.queue, commands, batches, self.waits)
    }

    /// Hands the work to the queue, which starts it at once.
    ///
    /// It sees everything that was written with [`crate::Buffer::write`],
    /// [`crate::Texture::write`] or while creating a resource, on any queue.
    pub fn submit(self) -> Result<Fence> {
        self.queue.submit(&self.device, Arc::new(self.recording.in_order()), self.waits)
    }

    /// Submits something that other queues have to see without being told.
    pub(crate) fn submit_upload(self) -> Result<()> {
        let (device, queue) = (self.device.clone(), self.queue.clone());
        // The turn keeps the order of uploads. The lock is only held to note this
        // one: other queues need it to submit anything.
        let turn = queue.turn();
        let fence = self.submit_in(&turn)?;
        *Lock::get(device.last_upload()) = Some(fence);
        Ok(())
    }

    /// Submits to the queue that the turn is for, which has to be the list's.
    pub(crate) fn submit_in(self, turn: &Turn<'_>) -> Result<Fence> {
        debug_assert!(std::ptr::eq(&*self.queue, turn.queue), "a turn of another queue");
        turn.submit(Arc::new(self.recording.in_order()), self.waits)
    }
}
