//! How far a queue has come with its work.
//!
//! A semaphore counts the submissions that are done. It is not trusted alone, see [`Timeline::proof`].

use super::context::Context;
use super::memory::VulkanAllocation;
use crate::backend::Allocation;
use crate::buffer::MemoryLocation;
use crate::error::{Error, Result};
use crate::system::AtomicU64;
use ash::vk;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

/// Counts the submissions of a queue that are done.
pub(super) struct Timeline {
    context: Arc<Context>,
    semaphore: vk::Semaphore,
    /// The number of the last submission that came to its end, which the device
    /// writes itself. When a device is reset, its semaphores are signalled as if the
    /// work were done, and drivers may say nothing until something is submitted.
    pub(super) proof: VulkanAllocation,
    /// The last submission that is known to be done.
    confirmed: AtomicU64,
    /// The last one that was given to the driver, or is about to be.
    pub(super) submitted: AtomicU64,
}

impl Timeline {
    pub(super) fn new(context: &Arc<Context>) -> Result<Self> {
        let proof = VulkanAllocation::new(context, size_of::<u32>() as u64, MemoryLocation::HostRead)?;
        let mapped = proof.mapped().ok_or_else(|| Context::failed("host memory is not mapped"))?;
        // SAFETY: the memory is new, and has room for the number.
        unsafe { mapped.cast::<u32>().write(0) };
        let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut ty);
        // SAFETY: the structures live until after the call.
        let semaphore = unsafe { context.device.create_semaphore(&info, None) }.map_err(Context::error)?;
        let (confirmed, submitted) = (AtomicU64::new(0), AtomicU64::new(0));
        Ok(Self { context: context.clone(), semaphore, proof, confirmed, submitted })
    }

    /// The point where a submission is done, to be waited for or signalled.
    pub(super) fn reaches(&self, submission: u64) -> vk::SemaphoreSubmitInfo<'static> {
        vk::SemaphoreSubmitInfo::default()
            .semaphore(self.semaphore)
            .value(submission)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
    }

    /// Takes note of what the semaphore says is done, if it is true.
    fn confirm(&self, done: u64) -> Result<()> {
        if self.confirmed.load(Ordering::Acquire) >= done {
            return Ok(());
        }
        // Some drivers count to the end of all numbers when the device is gone.
        if done > self.submitted.load(Ordering::Acquire) {
            return Err(self.context.lose());
        }
        let Some(proof) = self.proof.mapped() else { return Err(self.context.lose()) };
        // SAFETY: the memory lives as long as this, and is only written by the
        // device, a whole number at a time.
        let proof = unsafe { AtomicU32::from_ptr(proof.cast().as_ptr()) }.load(Ordering::Acquire);
        // (The lower half of a number that only grows.)
        if (proof.wrapping_sub(done as u32) as i32) < 0 {
            return Err(self.context.lose());
        }
        self.confirmed.fetch_max(done, Ordering::AcqRel);
        Ok(())
    }

    /// Whether work is over. Only a lost device ends it with an error; others
    /// say that the driver could not answer.
    pub(super) fn is_over(&self, submission: u64) -> Result<bool> {
        if self.confirmed.load(Ordering::Acquire) >= submission {
            return Ok(true);
        }
        // SAFETY: the semaphore is a timeline.
        match unsafe { self.context.device.get_semaphore_counter_value(self.semaphore) } {
            // (What was done before the device was lost has its proof.)
            Ok(done) if done >= submission => self.confirm(done).or_else(|_| self.confirm(submission)).map(|()| true),
            Err(vk::Result::ERROR_DEVICE_LOST) => Err(self.context.lose()),
            // Another queue may have found out, and this one's driver call need not say so.
            _ if self.context.is_lost() => Err(self.context.lose()),
            _ => Ok(false),
        }
    }

    pub(super) fn wait(&self, submission: u64, timeout: Option<Duration>) -> Result<()> {
        let deadline = timeout.and_then(|timeout| Instant::now().checked_add(timeout));
        let (semaphores, values) = ([self.semaphore], [submission]);
        let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
        while self.confirmed.load(Ordering::Acquire) < submission {
            let left = deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()));
            let timeout = left.map_or(u64::MAX, |left| left.as_nanos().try_into().unwrap_or(u64::MAX));
            // SAFETY: the structures live until after the call.
            match unsafe { self.context.device.wait_semaphores(&info, timeout) } {
                Ok(()) => self.confirm(submission)?,
                Err(vk::Result::ERROR_DEVICE_LOST) => return Err(self.context.lose()),
                Err(_) if self.context.is_lost() => return Err(self.context.lose()),
                Err(_) if left.is_some_and(|left| left.is_zero()) => return Err(Error::Timeout),
                Err(vk::Result::TIMEOUT) => {}
                // The driver had no memory to wait with, but the work goes on.
                Err(_) => std::thread::sleep(Duration::from_millis(1)),
            }
        }
        Ok(())
    }
}

impl Drop for Timeline {
    fn drop(&mut self) {
        // SAFETY: running work keeps the timelines it waits for or signals.
        unsafe { self.context.device.destroy_semaphore(self.semaphore, None) };
    }
}

/// Work that uses the image of a window.
pub(super) struct FrameUse {
    pub(super) timeline: Arc<Timeline>,
    pub(super) submission: u64,
}

impl FrameUse {
    pub(super) fn is_over(&self) -> bool {
        // If the device is lost the work is over, too.
        self.timeline.is_over(self.submission).unwrap_or(true)
    }

    /// Whether it is work of the queue with this timeline.
    pub(super) fn is_of(&self, timeline: &Arc<Timeline>) -> bool {
        Arc::ptr_eq(&self.timeline, timeline)
    }

    #[cfg(feature = "surface")]
    pub(super) fn wait(&self) {
        // (As above.)
        let _ = self.timeline.wait(self.submission, None);
    }
}
