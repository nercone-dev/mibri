//! Queues, and the way of work through them.

use super::context::Context;
use super::encoder::{Encoder, ImageUse, Recorder};
use super::texture::{TextureRemains, VulkanTexture};
use super::timeline::{FrameUse, Timeline};
use crate::backend::{Allocation, Command, QueueObject, Resource};
use crate::commands::Fence;
use crate::device::Lock;
use crate::error::Result;
use crate::system::AtomicU64;
use crate::texture::{TextureMemory, TextureStorage};
use ash::vk;
use std::any::Any;
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

/// The images of windows that a submission uses, each of them once.
#[derive(Clone, Copy)]
pub(super) enum Frames<'a> {
    /// Those that a program draws to or reads. If one was shown or replaced, the submission is
    /// refused.
    Open(&'a [&'a VulkanTexture]),
    /// One that nobody else gets any more, but whose image is still there: it is about to be shown.
    #[cfg_attr(not(feature = "surface"), allow(dead_code))]
    Closed(&'a VulkanTexture),
}

#[derive(Default)]
struct QueueState {
    running: VecDeque<(u64, Recorder)>,
    idle: Vec<Recorder>,
    /// Textures that go when a submission is done.
    leaving: Vec<(u64, TextureRemains)>,
}

pub(super) struct VulkanQueue {
    context: Arc<Context>,
    queue: Arc<Mutex<vk::Queue>>,
    family: u32,
    timeline: Arc<Timeline>,
    last: AtomicU64,
    /// The queue that gives textures their first layout, which every other one
    /// waits for.
    beginner: Option<Arc<VulkanQueue>>,
    state: Mutex<QueueState>,
}

impl VulkanQueue {
    /// Recorders kept for later submissions.
    const KEPT: usize = 8;
    /// Pages of arguments that each of them keeps.
    const PAGES: usize = 16;

    pub(super) fn new(context: Arc<Context>, kind: crate::QueueKind, beginner: Option<Arc<Self>>) -> Result<Self> {
        let (queue, family) = context.queue(kind);
        let timeline = Arc::new(Timeline::new(&context)?);
        let last = AtomicU64::new(0);
        Ok(Self { context, queue, family, timeline, last, beginner, state: Mutex::default() })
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
    pub(super) fn begin(&self, texture: &VulkanTexture) -> Result<u64> {
        self.run(&[], 0, Frames::Open(&[]), |encoder| {
            let (from, home) = (ImageUse::any(vk::ImageLayout::UNDEFINED), Encoder::home(texture));
            encoder.transition(&[(texture, texture.range(), from, ImageUse::COPY_TO)]);
            encoder.clear(texture);
            encoder.transition(&[(texture, texture.range(), ImageUse::COPY_TO, home)]);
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
            let is_before = |usage: &FrameUse| Arc::ptr_eq(&usage.timeline, &self.timeline) || usage.is_over();
            !uses.is_empty() && uses.iter().all(is_before)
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
        let queue = Lock::get(&self.queue);
        // SAFETY: the queue is locked, the structures live until after the call, and the
        // caller keeps the semaphore until the image was shown.
        unsafe { self.context.device.queue_submit2(*queue, &[info], vk::Fence::null()) }.map_err(|error| match error {
            vk::Result::ERROR_DEVICE_LOST => self.context.lose(),
            error => Context::error(error),
        })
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
            recorder.waits.clear();
            // One large submission must not keep its memory for good.
            recorder.pages.truncate(Self::PAGES);
            if state.idle.len() < Self::KEPT {
                state.idle.push(recorder);
            }
        }
        Ok(())
    }

    fn recorder(&self, state: &mut QueueState) -> Result<Recorder> {
        self.reclaim(state)?;
        match state.idle.pop() {
            Some(mut recorder) => recorder.reset().map(|()| recorder),
            None => Recorder::new(&self.context, self.family),
        }
    }

    /// Records with `record` and submits. `begun` is the last submission that
    /// gave a texture in use its first layout, and `frames` are the images of windows
    /// that it uses, each of them once.
    ///
    /// These come from the window in no layout, and go back to it after any submission, as
    /// nobody knows which one is the last. So the first one takes them over, and each leaves
    /// them ready to be shown: with submissions of their own for that, a picture took three.
    fn run(
        &self,
        waits: &[Fence],
        begun: u64,
        frames: Frames<'_>,
        record: impl FnOnce(&mut Encoder<'_>) -> Result<()>,
    ) -> Result<u64> {
        if self.context.is_lost() {
            return Err(self.context.lose());
        }
        self.release_left();
        let mut wait_infos = Vec::new();
        let mut timelines = Vec::new();
        let mut follow = |timeline: &Arc<Timeline>, submission: u64| {
            wait_infos.push(timeline.reaches(submission));
            timelines.push(timeline.clone());
        };
        for fence in waits {
            match fence.queue.as_any().downcast_ref::<Self>() {
                Some(queue) if Arc::ptr_eq(&queue.context, &self.context) => {
                    follow(&queue.timeline, fence.submission);
                }
                // (If it failed, those who read what it wrote get to know.)
                _ => drop(fence.wait()),
            }
        }
        // Not for the last texture that was made: that may have to wait for
        // work this has nothing to do with.
        if let Some(beginner) = &self.beginner
            && !beginner.is_over(begun)?
        {
            follow(&beginner.timeline, begun);
        }
        // The images of windows stay while commands with them are submitted. One submission
        // at a time changes their layout, after all others that did. (In one order for all,
        // so that nobody waits for a lock of somebody who waits for theirs.)
        let _images = self.context.images.read().unwrap_or_else(PoisonError::into_inner);
        let mut frames = match frames {
            Frames::Open(frames) => {
                // Their images may be destroyed already.
                frames.iter().try_for_each(|frame| frame.check())?;
                frames.to_vec()
            }
            Frames::Closed(frame) => vec![frame],
        };
        frames.sort_by_key(|frame| std::ptr::from_ref::<VulkanTexture>(frame).addr());
        let mut uses: Vec<_> = frames.iter().map(|frame| Lock::get(&frame.uses)).collect();
        for usage in uses.iter().flat_map(|uses| uses.iter()) {
            if !Arc::ptr_eq(&usage.timeline, &self.timeline) && !usage.is_over() {
                follow(&usage.timeline, usage.submission);
            }
        }
        let taken: Vec<_> = frames
            .iter()
            .zip(&uses)
            .map(|(frame, uses)| {
                let from = if uses.is_empty() { ImageUse::any(vk::ImageLayout::UNDEFINED) } else { ImageUse::SHOWN };
                (*frame, frame.range(), from, Encoder::home(frame))
            })
            .collect();
        let given: Vec<_> =
            frames.iter().map(|frame| (*frame, frame.range(), Encoder::home(frame), ImageUse::SHOWN)).collect();
        let mut state = Lock::get(&self.state);
        let mut recorder = self.recorder(&mut state)?;
        recorder.waits = timelines;
        let device = &self.context.device;
        let submission = self.last.load(Ordering::Acquire) + 1;
        let result = (|| {
            // SAFETY: the command buffer was reset and belongs to this thread;
            // the structures live until after each call.
            unsafe {
                let info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                device.begin_command_buffer(recorder.buffer, &info).map_err(Context::error)?;
                let mut encoder = Encoder::new(&self.context, self.family, &mut recorder);
                encoder.barrier(vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_READ);
                if !taken.is_empty() {
                    encoder.transition(&taken);
                }
                record(&mut encoder)?;
                if !given.is_empty() {
                    encoder.transition(&given);
                }
                // The proof comes after all of the work.
                encoder.barrier(vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_READ);
                let proof = &self.timeline.proof;
                device.cmd_fill_buffer(encoder.recorder.buffer, proof.buffer, 0, proof.size(), submission as u32);
                encoder.barrier(vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ);
                device.end_command_buffer(recorder.buffer).map_err(Context::error)?;
                let buffers = [vk::CommandBufferSubmitInfo::default().command_buffer(recorder.buffer)];
                let signal_infos = [self.timeline.reaches(submission)];
                let info = vk::SubmitInfo2::default()
                    .command_buffer_infos(&buffers)
                    .wait_semaphore_infos(&wait_infos)
                    .signal_semaphore_infos(&signal_infos);
                // Before the driver has it: it may be done before that returns.
                self.timeline.given.store(submission, Ordering::Release);
                let queue = Lock::get(&self.queue);
                device.queue_submit2(*queue, &[info], vk::Fence::null()).map_err(|error| match error {
                    vk::Result::ERROR_DEVICE_LOST => self.context.lose(),
                    error => Context::error(error),
                })
            }
        })();
        if let Err(error) = result {
            recorder.waits.clear();
            state.idle.push(recorder);
            return Err(error);
        }
        self.last.store(submission, Ordering::Release);
        for uses in &mut uses {
            // (The last one of a queue is over after all others.)
            match uses.iter_mut().find(|usage| Arc::ptr_eq(&usage.timeline, &self.timeline)) {
                Some(usage) => usage.submission = submission,
                None => uses.push(FrameUse { timeline: self.timeline.clone(), submission }),
            }
        }
        state.running.push_back((submission, recorder));
        Ok(submission)
    }
}

impl QueueObject for VulkanQueue {
    unsafe fn submit(&self, commands: Arc<Vec<Command>>, waits: &[Fence]) -> Result<u64> {
        let (mut begun, mut frames) = (0, Vec::<&VulkanTexture>::new());
        for command in commands.iter() {
            Self::textures(command, |texture| {
                begun = begun.max(texture.begun());
                if !texture.owned && !frames.iter().any(|frame| std::ptr::eq::<VulkanTexture>(*frame, texture)) {
                    frames.push(texture);
                }
            });
        }
        self.run(waits, begun, Frames::Open(&frames), |encoder| {
            Command::encode(&commands, |command| encoder.encode(command))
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
