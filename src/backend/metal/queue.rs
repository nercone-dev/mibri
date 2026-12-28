//! Queues, and the way of work through them.

use super::Object;
use super::context::Context;
use super::encoder::Encoder;
use crate::backend::{Command, Failures, QueueObject};
use crate::commands::Fence;
use crate::device::{BackendKind, Lock};
use crate::error::{Error, Result};
use block2::RcBlock;
use objc2::rc::autoreleasepool;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::any::Any;
use std::collections::VecDeque;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Default)]
pub(super) struct QueueState {
    last: u64,
    /// Without gaps between the numbers.
    running: VecDeque<(u64, Object<dyn MTLCommandBuffer>)>,
    failures: Failures,
}

/// Work that waits for other queues, and is given to the device when all of them
/// are there.
///
/// Metal can let the device itself wait for an event. But macOS ends work that has
/// waited for five seconds, as if it had failed.
struct Held {
    buffer: Object<dyn MTLCommandBuffer>,
    /// Events that are still to come.
    left: AtomicUsize,
}

// SAFETY: nothing is encoded any more, and one thread commits.
unsafe impl Send for Held {}
// SAFETY: as above.
unsafe impl Sync for Held {}

impl Held {
    fn arrive(&self) {
        if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.buffer.commit();
        }
    }
}

pub(super) struct MetalQueue {
    context: Arc<Context>,
    pub(super) queue: Object<dyn MTLCommandQueue>,
    event: Object<dyn MTLSharedEvent>,
    state: Mutex<QueueState>,
}

// SAFETY: command queues, shared events and committed command buffers can be
// used from any thread.
unsafe impl Send for MetalQueue {}
// SAFETY: as above.
unsafe impl Sync for MetalQueue {}

impl MetalQueue {
    /// How long a thread stays awake for the result of work that is over.
    const SETTLING: Duration = Duration::from_micros(200);

    pub(super) fn new(context: &Arc<Context>) -> Result<Self> {
        // Submitting waits when there are as many. Metal's own limit is 64. Each takes some
        // 100 KB of the host's memory, which Metal keeps.
        const SUBMISSIONS: usize = 256;
        autoreleasepool(|_| {
            let queue = context.device.newCommandQueueWithMaxCommandBufferCount(SUBMISSIONS);
            let (Some(queue), Some(event)) = (queue, context.device.newSharedEvent()) else {
                return Err(Context::failed("no queue could be made"));
            };
            let (context, state) = (context.clone(), Mutex::default());
            Ok(Self { context, queue, event, state })
        })
    }

    /// The result of a command buffer that is done.
    fn outcome(buffer: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<()> {
        let Some(error) = buffer.error() else { return Ok(()) };
        let message = Context::message(&error);
        Err(match MTLCommandBufferError(error.code() as usize) {
            MTLCommandBufferError::OutOfMemory => Error::OutOfMemory { bytes: 0 },
            // The system lets the process use the device no more, or the device is gone.
            MTLCommandBufferError::AccessRevoked | MTLCommandBufferError::DeviceRemoved => {
                Error::DeviceLost { backend: BackendKind::Metal, message }
            }
            _ => Context::failed(message),
        })
    }

    fn is_finished(buffer: &ProtocolObject<dyn MTLCommandBuffer>) -> bool {
        matches!(buffer.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
    }

    /// The command buffer of a submission, unless it is known to be done.
    fn find(&self, submission: u64) -> Result<Option<Object<dyn MTLCommandBuffer>>> {
        let state = Lock::get(&self.state);
        state.failures.check(submission)?;
        let first = state.running.front().map_or(u64::MAX, |(number, _)| *number);
        let place = submission.checked_sub(first).and_then(|place| usize::try_from(place).ok());
        Ok(place.and_then(|place| state.running.get(place)).map(|(_, buffer)| buffer.clone()))
    }

    /// Gives a command buffer to the device once these events have these values.
    /// Its place in the queue is taken now.
    fn commit(&self, buffer: &Object<dyn MTLCommandBuffer>, events: Vec<(Object<dyn MTLSharedEvent>, u64)>) {
        if events.is_empty() {
            return buffer.commit();
        }
        buffer.enqueue();
        let held = Arc::new(Held { buffer: buffer.clone(), left: AtomicUsize::new(events.len()) });
        for (event, value) in events {
            let held = held.clone();
            // (Once each: values only grow, but one call is for one value.)
            let arrived = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLSharedEvent>>, _: u64| held.arrive());
            // SAFETY: the block takes what the listener gives, and Metal keeps it.
            unsafe { event.notifyListener_atValue_block(&self.context.listener, value, RcBlock::as_ptr(&arrived)) };
        }
    }
}

impl QueueObject for MetalQueue {
    unsafe fn submit(&self, commands: Arc<Vec<Command>>, waits: &[Fence]) -> Result<u64> {
        autoreleasepool(|_| {
            let buffer =
                self.queue.commandBuffer().ok_or_else(|| Context::failed("no command buffer could be made"))?;
            let mut events = Vec::new();
            for fence in waits {
                match fence.queue.as_any().downcast_ref::<Self>() {
                    Some(queue) if queue.event.signaledValue() >= fence.submission => {}
                    Some(queue) => events.push((queue.event.clone(), fence.submission)),
                    // (If it failed, those who read what it wrote get to know.)
                    None => drop(fence.wait()),
                }
            }
            let mut encoder = Encoder::new(&self.context, &buffer);
            let encoded = Command::encode(&commands, |command| encoder.encode(command));
            encoder.end();
            encoded?;
            let mut state = Lock::get(&self.state);
            state.last += 1;
            let submission = state.last;
            buffer.encodeSignalEvent_value(self.event.as_ref(), submission);
            let event = self.event.clone();
            // Work that failed signals nothing; other queues must not wait for
            // it forever.
            let done = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                if event.signaledValue() < submission {
                    event.setSignaledValue(submission);
                }
            });
            // SAFETY: the block takes what the handler gives, and the command
            // buffer keeps it.
            unsafe { buffer.addCompletedHandler(RcBlock::as_ptr(&done)) };
            self.commit(&buffer, events);
            while let Some((number, buffer)) = state.running.front()
                && Self::is_finished(buffer)
            {
                let (number, result) = (*number, Self::outcome(buffer));
                if let Err(error) = result {
                    state.failures.add(number, error);
                }
                state.running.pop_front();
            }
            state.running.push_back((submission, buffer));
            Ok(submission)
        })
    }

    fn is_done(&self, submission: u64) -> Result<bool> {
        match self.find(submission)? {
            None => Ok(true),
            Some(buffer) if Self::is_finished(&buffer) => Self::outcome(&buffer).map(|()| true),
            Some(_) => Ok(false),
        }
    }

    fn wait(&self, submission: u64, timeout: Option<Duration>) -> Result<()> {
        let Some(buffer) = self.find(submission)? else { return Ok(()) };
        // The event wakes a thread in less than half the time that
        // `waitUntilCompleted` takes.
        // Rounded up: less than a millisecond is not no time at all.
        // (Metal takes some very large numbers for no time.)
        const YEAR: u128 = 365 * 24 * 3600 * 1000;
        let limit = timeout.map_or(YEAR, |timeout| timeout.as_nanos().div_ceil(1_000_000).min(YEAR)) as u64;
        if !self.event.waitUntilSignaledValue_timeoutMS(submission, limit) && timeout.is_some() {
            return Err(Error::Timeout);
        }
        // Whether the work failed is known some microseconds later.
        let signaled = Instant::now();
        while !Self::is_finished(&buffer) {
            if signaled.elapsed() > Self::SETTLING {
                buffer.waitUntilCompleted();
            }
            std::thread::yield_now();
        }
        Self::outcome(&buffer)
    }

    fn can_follow(&self, other: &dyn QueueObject) -> bool {
        other.as_any().is::<Self>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
