use super::framework::{MTLCommandBuffer, MTLCommandQueue, MTLComputeCommandEncoder, MTLDevice};
use crate::error::{Error, Result};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// A command buffer that still takes runs.
#[derive(Debug)]
struct Batch {
    buffer: MTLCommandBuffer,
    encoder: MTLComputeCommandEncoder,
    runs: usize,
    /// The invocations of its runs, added up.
    invocations: u64,
}

#[derive(Default, Debug)]
struct State {
    /// The number of the batch that was begun last. Batches are counted from one.
    last: u64,
    /// The batch with that number, if it was not given to the GPU yet.
    open: Option<Batch>,
    /// The batches that the GPU has and that nobody waited for, the oldest first.
    committed: VecDeque<(u64, MTLCommandBuffer)>,
    /// The first failure. What was computed after it can build on what is missing, so
    /// everybody who waits is told.
    failure: Option<Error>,
}

impl State {
    /// Gives the open batch to the GPU.
    fn commit(&mut self) {
        if let Some(batch) = self.open.take() {
            batch.encoder.end_encoding();
            batch.buffer.commit();
            self.committed.push_back((self.last, batch.buffer));
        }
    }

    /// Lets go of the oldest batches: those up to `number` after waiting for them,
    /// and the ones after them that are over already.
    fn settle(&mut self, number: u64) {
        while let Some((batch, buffer)) = self.committed.front() {
            if *batch <= number {
                buffer.wait_until_completed();
            } else if !buffer.is_over() {
                break;
            }
            if let Some(error) = buffer.failure() {
                self.failure.get_or_insert(error);
            }
            self.committed.pop_front();
        }
    }
}

/// The work of a device in its order.
///
/// Runs are collected in batches, which are command buffers. The GPU runs the
/// batches one after the other, and the runs of each in their order.
///
/// A command buffer costs as much time as tens of thousands of invocations, so
/// small runs share one. A batch goes to the GPU when the GPU has nothing else to
/// do, when the batch is large, and when something waits for it. So small runs
/// that come while the GPU is busy start later than they could: with the next run
/// or wait after the GPU is free.
#[derive(Debug)]
pub struct Queue {
    queue: MTLCommandQueue,
    state: Mutex<State>,
}

impl Queue {
    /// A batch with as many invocations is worth a command buffer of its own.
    const INVOCATIONS: u64 = 1 << 16;

    /// The most runs of a batch, which bounds the memory that it takes.
    const RUNS: usize = 256;

    pub fn new(device: &MTLDevice) -> Result<Self> {
        let queue = device.new_command_queue();
        let queue = queue.ok_or_else(|| Error::Unavailable("Metal gives no queue for the device".to_owned()))?;
        Ok(Self { queue, state: Mutex::default() })
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Adds a run of `invocations`: `encode` writes it with the encoder, and is
    /// told the number of its batch.
    pub fn run(
        &self,
        invocations: u64,
        encode: impl FnOnce(&MTLComputeCommandEncoder, u64) -> Result<()>,
    ) -> Result<()> {
        let mut state = self.state();
        state.settle(0);
        if state.open.is_none() {
            let failed = || Error::Unavailable("Metal gives no command buffer".to_owned());
            let buffer = self.queue.command_buffer().ok_or_else(failed)?;
            let encoder = buffer.compute_command_encoder().ok_or_else(failed)?;
            state.last += 1;
            state.open = Some(Batch { buffer, encoder, runs: 0, invocations: 0 });
        }
        let number = state.last;
        let batch = state.open.as_mut().expect("opened above");
        let encoded = encode(&batch.encoder, number);
        batch.runs += 1;
        batch.invocations = batch.invocations.saturating_add(invocations);
        if batch.invocations >= Self::INVOCATIONS || batch.runs >= Self::RUNS || state.committed.is_empty() {
            state.commit();
        }
        encoded
    }

    /// Gives the GPU a command buffer of its own, which `encode` writes, after all
    /// runs that were added before, and is told its number.
    pub fn submit(&self, encode: impl FnOnce(&MTLCommandBuffer, u64)) -> Result<()> {
        let mut state = self.state();
        state.commit();
        state.settle(0);
        let buffer = self.queue.command_buffer();
        let buffer = buffer.ok_or_else(|| Error::Unavailable("Metal gives no command buffer".to_owned()))?;
        state.last += 1;
        let number = state.last;
        encode(&buffer, number);
        buffer.commit();
        state.committed.push_back((number, buffer));
        Ok(())
    }

    /// Waits for the batches up to the one whose number `used` holds, and then
    /// runs `then` before any other work of the device goes on.
    pub fn after<R>(&self, used: &AtomicU64, then: impl FnOnce() -> R) -> Result<R> {
        let mut state = self.state();
        let number = used.load(Ordering::Relaxed);
        if number >= state.last {
            state.commit();
        }
        state.settle(number);
        match &state.failure {
            Some(error) => Err(error.clone()),
            None => Ok(then()),
        }
    }
}

impl Drop for Queue {
    /// Ends the open batch, as Metal asks before an encoder is let go of. Nobody
    /// can see what its runs would do: whatever could holds the queue, too.
    fn drop(&mut self) {
        if let Some(batch) = self.state().open.take() {
            batch.encoder.end_encoding();
        }
    }
}
