//! Queues, and the way of work through them.
//!
//! `VulkanQueue::run` is the only way: it finds out what a submission has to wait for, records it and gives it to the driver.

mod frames;

use super::context::Context;
use super::encoder::{Encoder, ImageUse, Recorder, Transition};
use super::texture::{TextureRemains, VulkanTexture};
use super::timeline::Timeline;
use crate::backend::{Allocation, Command, QueueObject, Resource};
use crate::commands::Fence;
use crate::device::QueueKind;
use crate::error::Result;
use crate::system::{AtomicU64, Lock};
use crate::texture::{TextureMemory, TextureStorage};
use ash::vk;
use frames::{Frames, LockedFrames};
use std::any::Any;
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub(super) struct VulkanQueue {
    context: Arc<Context>,
    queue: Arc<Mutex<vk::Queue>>,
    family: u32,
    timeline: Arc<Timeline>,
    /// The number of the last submission.
    last: AtomicU64,
    /// The queue that gives textures their first layout, which every other one
    /// waits for.
    initializer: Option<Arc<VulkanQueue>>,
    state: Mutex<QueueState>,
}

#[derive(Default)]
struct QueueState {
    running: VecDeque<(u64, Recorder)>,
    idle: Vec<Recorder>,
    /// Textures that go when a submission is done.
    leaving: Vec<(u64, TextureRemains)>,
}

/// What a submission waits for.
#[derive(Default)]
struct Waits {
    infos: Vec<vk::SemaphoreSubmitInfo<'static>>,
    /// The same timelines, which have to live as long as the work.
    timelines: Vec<Arc<Timeline>>,
}

impl Waits {
    fn add(&mut self, timeline: &Arc<Timeline>, submission: u64) {
        self.infos.push(timeline.reaches(submission));
        self.timelines.push(timeline.clone());
    }
}

impl VulkanQueue {
    /// Recorders kept for later submissions.
    const KEPT: usize = 8;

    pub(super) fn new(context: Arc<Context>, kind: QueueKind, initializer: Option<Arc<Self>>) -> Result<Self> {
        let (queue, family) = (context.families.queue(kind), context.families.index(kind));
        let timeline = Arc::new(Timeline::new(&context)?);
        let last = AtomicU64::new(0);
        Ok(Self { context, queue, family, timeline, last, initializer, state: Mutex::default() })
    }

    #[cfg(feature = "surface")]
    pub(super) fn context(&self) -> &Arc<Context> {
        &self.context
    }

    #[cfg(feature = "surface")]
    pub(super) fn queue(&self) -> &Arc<Mutex<vk::Queue>> {
        &self.queue
    }

    fn is_over(&self, submission: u64) -> Result<bool> {
        self.timeline.is_over(submission)
    }

    /// Gives an image that nobody used yet the layout it has between uses, and
    /// the submission that does it. It is one of its own, so that queues can
    /// use different parts of a texture in any order.
    pub(super) fn initialize(&self, texture: &VulkanTexture) -> Result<u64> {
        let from = ImageUse::any(vk::ImageLayout::UNDEFINED);
        let fill = Transition { texture, range: texture.range(), from, to: ImageUse::COPY_TO };
        self.run(&[], 0, Frames::Open(&[]), |encoder| {
            encoder.transition([fill]);
            encoder.clear(texture);
            encoder.transition([Transition { from: fill.to, to: ImageUse::between(texture), ..fill }]);
            Ok(())
        })
    }

    /// Makes the image of a window ready to be shown after all that was submitted here so far.
    /// Mostly it is. Only an image that nobody drew to has no layout yet, and one that other
    /// queues still use needs a submission that comes after them.
    #[cfg(feature = "surface")]
    pub(super) fn finish_frame(&self, frame: &VulkanTexture) -> Result<()> {
        let is_ready = {
            let uses = Lock::get(&frame.uses);
            !uses.is_empty() && uses.iter().all(|usage| usage.is_of(&self.timeline) || usage.is_over())
        };
        if is_ready { Ok(()) } else { self.run(&[], 0, Frames::Closed(frame), |_| Ok(())).map(|_| ()) }
    }

    /// Signals a semaphore after everything that was submitted here. The device has nothing to
    /// run for that.
    #[cfg(feature = "surface")]
    pub(super) fn signal(&self, semaphore: vk::Semaphore) -> Result<()> {
        let signals =
            [vk::SemaphoreSubmitInfo::default().semaphore(semaphore).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let info = vk::SubmitInfo2::default().signal_semaphore_infos(&signals);
        // SAFETY: the structures live until after the call, and the caller keeps the semaphore
        // until the image was shown.
        unsafe { self.give(&info) }
    }

    /// Calls `note` with each texture of a command.
    fn textures<'a>(command: &'a Command, mut note: impl FnMut(&'a VulkanTexture)) {
        let mut each = |texture: &'a TextureMemory| {
            if let TextureStorage::Object(object) = &texture.storage
                && let Some(texture) = object.as_any().downcast_ref::<VulkanTexture>()
            {
                note(texture);
            }
        };
        let resources = match command {
            Command::CopyToTexture { texture, .. } | Command::CopyFromTexture { texture, .. } => return each(texture),
            Command::Dispatch { resources, .. } => resources,
            Command::Render(pass) => &pass.resources[..],
            _ => return,
        };
        for (resource, _) in resources {
            if let Resource::Texture(texture) = resource {
                each(texture);
            }
        }
    }

    /// Takes what is left of a texture that this submission may still work on.
    pub(super) fn leave(&self, submission: u64, remains: TextureRemains) {
        Lock::get(&self.state).leaving.push((submission, remains));
        self.release_left();
    }

    /// Destroys the textures that were left here, as far as work on them is over.
    pub(super) fn release_left(&self) {
        let mut state = Lock::get(&self.state);
        // If the device is lost the work is over, too.
        let is_over = |entry: &(u64, TextureRemains)| self.is_over(entry.0).unwrap_or(true);
        let (gone, left): (Vec<_>, Vec<_>) = std::mem::take(&mut state.leaving).into_iter().partition(is_over);
        state.leaving = left;
        drop(state);
        // Destroyed here, without the lock.
        drop(gone);
    }

    /// Lets go of what finished work used.
    fn reclaim(&self, state: &mut QueueState) -> Result<()> {
        while let Some((submission, _)) = state.running.front()
            && self.is_over(*submission)?
        {
            let Some((_, mut recorder)) = state.running.pop_front() else { break };
            recorder.release();
            if state.idle.len() < Self::KEPT {
                state.idle.push(recorder);
            }
        }
        Ok(())
    }

    /// A recorder without commands.
    fn recorder(&self, state: &mut QueueState) -> Result<Recorder> {
        self.reclaim(state)?;
        match state.idle.pop() {
            Some(mut recorder) => recorder.reset().map(|()| recorder),
            None => Recorder::new(&self.context, self.family),
        }
    }

    /// Records with `encode` and submits. `initialized` is the last submission that
    /// gave a texture in use its first layout, and `frames` are the images of windows
    /// that it uses.
    fn run(
        &self,
        fences: &[Fence],
        initialized: u64,
        frames: Frames<'_>,
        encode: impl FnOnce(&mut Encoder<'_>) -> Result<()>,
    ) -> Result<u64> {
        if self.context.is_lost() {
            return Err(self.context.lose());
        }
        self.release_left();
        let mut waits = self.waits(fences, initialized)?;
        let mut frames = LockedFrames::new(&self.context, frames)?;
        for usage in frames.uses() {
            if !usage.is_of(&self.timeline) && !usage.is_over() {
                waits.add(&usage.timeline, usage.submission);
            }
        }
        let mut state = Lock::get(&self.state);
        let mut recorder = self.recorder(&mut state)?;
        recorder.waits = waits.timelines;
        let submission = self.last.load(Ordering::Acquire) + 1;
        let recorded = self.record(&mut recorder, submission, &frames, encode);
        if let Err(error) = recorded.and_then(|()| self.submit_recorded(&recorder, submission, &waits.infos)) {
            recorder.waits.clear();
            state.idle.push(recorder);
            return Err(error);
        }
        self.last.store(submission, Ordering::Release);
        frames.note(&self.timeline, submission);
        state.running.push_back((submission, recorder));
        Ok(submission)
    }

    /// What has to be done before the work after these fences, with textures that were initialized by then.
    fn waits(&self, fences: &[Fence], initialized: u64) -> Result<Waits> {
        let mut waits = Waits::default();
        for fence in fences {
            match fence.queue.as_any().downcast_ref::<Self>() {
                Some(queue) if Arc::ptr_eq(&queue.context, &self.context) => {
                    waits.add(&queue.timeline, fence.submission);
                }
                // (If it failed, those who read what it wrote get to know.)
                _ => drop(fence.wait()),
            }
        }
        // Not for the last texture that was made: that may have to wait for
        // work this has nothing to do with.
        if let Some(initializer) = &self.initializer
            && !initializer.is_over(initialized)?
        {
            waits.add(&initializer.timeline, initialized);
        }
        Ok(waits)
    }

    /// Records a submission: what `encode` does, between what every one starts and ends with.
    fn record(
        &self,
        recorder: &mut Recorder,
        submission: u64,
        frames: &LockedFrames<'_>,
        encode: impl FnOnce(&mut Encoder<'_>) -> Result<()>,
    ) -> Result<()> {
        let (device, buffer) = (&self.context.device, recorder.buffer);
        let info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the command buffer was reset and belongs to this thread.
        unsafe { device.begin_command_buffer(buffer, &info) }.map_err(Context::error)?;
        let mut encoder = Encoder::new(&self.context, self.family, recorder);
        encoder.barrier();
        if !frames.is_empty() {
            encoder.transition(frames.arrivals());
        }
        encode(&mut encoder)?;
        if !frames.is_empty() {
            encoder.transition(frames.departures());
        }
        // The proof comes after all of the work.
        encoder.barrier();
        let proof = &self.timeline.proof;
        // SAFETY: the command buffer is being recorded, and the memory has room for the number.
        unsafe { device.cmd_fill_buffer(buffer, proof.buffer, 0, proof.size(), submission as u32) };
        encoder.barrier_for_host();
        // SAFETY: as above.
        unsafe { device.end_command_buffer(buffer) }.map_err(Context::error)
    }

    /// Submits what was recorded.
    fn submit_recorded(
        &self,
        recorder: &Recorder,
        submission: u64,
        waits: &[vk::SemaphoreSubmitInfo<'_>],
    ) -> Result<()> {
        let buffers = [vk::CommandBufferSubmitInfo::default().command_buffer(recorder.buffer)];
        let signals = [self.timeline.reaches(submission)];
        let info = vk::SubmitInfo2::default()
            .command_buffer_infos(&buffers)
            .wait_semaphore_infos(waits)
            .signal_semaphore_infos(&signals);
        // Before the driver has it: it may be done before that returns.
        self.timeline.submitted.store(submission, Ordering::Release);
        // SAFETY: the structures live until after the call. The recorder keeps what the work uses.
        unsafe { self.give(&info) }
    }

    /// Gives work to the driver.
    ///
    /// # Safety
    ///
    /// What the structure points to is valid, and what it names stays until the work is done.
    unsafe fn give(&self, info: &vk::SubmitInfo2<'_>) -> Result<()> {
        let queue = Lock::get(&self.queue);
        // SAFETY: the queue is locked, and the caller vouches for the rest.
        let result = unsafe { self.context.device.queue_submit2(*queue, &[*info], vk::Fence::null()) };
        result.map_err(|error| match error {
            vk::Result::ERROR_DEVICE_LOST => self.context.lose(),
            error => Context::error(error),
        })
    }
}

impl QueueObject for VulkanQueue {
    unsafe fn submit(&self, commands: Arc<Vec<Command>>, waits: &[Fence]) -> Result<u64> {
        let (mut initialized, mut frames) = (0, Vec::<&VulkanTexture>::new());
        for command in commands.iter() {
            Self::textures(command, |texture| {
                initialized = initialized.max(texture.initialized());
                if !texture.owned && !frames.iter().any(|frame| std::ptr::eq::<VulkanTexture>(*frame, texture)) {
                    frames.push(texture);
                }
            });
        }
        self.run(waits, initialized, Frames::Open(&frames), |encoder| {
            Command::for_each_merged(&commands, |command| encoder.encode(command))
        })
    }

    fn is_done(&self, submission: u64) -> Result<bool> {
        self.is_over(submission)
    }

    fn wait(&self, submission: u64, timeout: Option<Duration>) -> Result<()> {
        self.timeline.wait(submission, timeout)
    }

    fn can_follow(&self, other: &dyn QueueObject) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| Arc::ptr_eq(&other.context, &self.context))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for VulkanQueue {
    fn drop(&mut self) {
        // If the device is lost its work is done, too.
        let _ = self.wait(self.last.load(Ordering::Acquire), None);
    }
}
