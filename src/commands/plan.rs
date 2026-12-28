//! A reusable schedule. Every submission still gets its own place on the queue.

use super::{Fence, Queue};
use crate::backend::Command;
use crate::device::Device;
use crate::error::Result;
use std::fmt;
use std::sync::Arc;

/// Commands scheduled once for repeated execution on their original queue.
///
/// [`Commands::finish`](crate::Commands::finish) fixes the programs, arguments,
/// buffers, textures, and any data recorded with [`Commands::write`](crate::Commands::write).
/// Buffer and texture contents, including indirect counts, are read at execution
/// time. Update them between submissions to process another input.
///
/// Clones share the schedule and its resources, including scratch space.
/// Submissions are ordered even when made by different threads. A fence covers
/// one submission. Dropping the plan leaves submitted work intact.
#[derive(Clone)]
pub struct Plan {
    device: Device,
    queue: Arc<Queue>,
    commands: Arc<Vec<Command>>,
    batches: usize,
    waits: Arc<[Fence]>,
}

impl fmt::Debug for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Plan")
            .field("device", &self.device)
            .field("queue", &self.queue.kind)
            .field("batches", &self.batches)
            .finish_non_exhaustive()
    }
}

impl Plan {
    pub(super) fn new(
        device: Device,
        queue: Arc<Queue>,
        commands: Vec<Command>,
        batches: usize,
        waits: Vec<Fence>,
    ) -> Self {
        Self { device, queue, commands: Arc::new(commands), batches, waits: waits.into() }
    }

    /// The device that owns the queue and resources.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Number of successive batches, zero for an empty plan. Commands within a
    /// batch may run concurrently. The backend decides how many actually do.
    pub fn batches(&self) -> usize {
        self.batches
    }

    /// Starts another execution, observing host uploads and any fences recorded
    /// with [`Commands::wait_for`](crate::Commands::wait_for).
    pub fn submit(&self) -> Result<Fence> {
        self.submit_after(&[])
    }

    /// Also waits for these fences for this execution only. As with
    /// [`Commands::submit`](crate::Commands::submit), a fence that the backend
    /// cannot follow directly is waited for on the calling thread.
    pub fn submit_after(&self, fences: &[Fence]) -> Result<Fence> {
        let mut waits = self.waits.to_vec();
        for fence in fences {
            self.queue.follow(&mut waits, fence);
        }
        self.queue.submit(&self.device, self.commands.clone(), waits)
    }
}
