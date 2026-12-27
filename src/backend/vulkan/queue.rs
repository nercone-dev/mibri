use super::context::Context;
use super::{TextureRemains, VulkanAllocation, VulkanProgram, VulkanTexture};
use crate::atomic::AtomicU64;
use crate::backend::{Allocation, Command, GroupCount, QueueObject, Resource};
use crate::buffer::MemoryLocation;
use crate::commands::Fence;
use crate::device::Lock;
use crate::error::{Error, Result};
use crate::render::{DrawArguments, IndexedDrawArguments, Load, RenderPass, Store, Vertices};
use crate::texture::{TextureKind, TextureMemory, TextureRegion, TextureStorage};
use ash::vk;
use std::any::Any;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Counts the submissions of a queue that are done.
struct Timeline {
    context: Arc<Context>,
    semaphore: vk::Semaphore,
    /// The number of the last submission that came to its end, which the device
    /// writes itself. When a device is reset, its semaphores are signalled as if the
    /// work were done, and drivers may say nothing until something is submitted.
    proof: VulkanAllocation,
    /// The last submission that is known to be done.
    known: AtomicU64,
    /// The last one that was given to the driver, or is about to be.
    given: AtomicU64,
}

impl Timeline {
    fn new(context: &Arc<Context>) -> Result<Self> {
        let proof = VulkanAllocation::new(context, size_of::<u32>() as u64, MemoryLocation::HostRead)?;
        let mapped = proof.mapped().ok_or_else(|| Context::failed("host memory is not mapped"))?;
        // SAFETY: the memory is new, and has room for the number.
        unsafe { mapped.cast::<u32>().write(0) };
        let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut ty);
        // SAFETY: the structures live until after the call.
        let semaphore = unsafe { context.device.create_semaphore(&info, None) }.map_err(Context::error)?;
        let (known, given) = (AtomicU64::new(0), AtomicU64::new(0));
        Ok(Self { context: context.clone(), semaphore, proof, known, given })
    }

    /// The point where a submission is done, to be waited for or signalled.
    fn reaches(&self, submission: u64) -> vk::SemaphoreSubmitInfo<'static> {
        vk::SemaphoreSubmitInfo::default()
            .semaphore(self.semaphore)
            .value(submission)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
    }

    /// Takes note of what the semaphore says is done, if it is true.
    fn confirm(&self, done: u64) -> Result<()> {
        if self.known.load(Ordering::Acquire) >= done {
            return Ok(());
        }
        // Some drivers count to the end of all numbers when the device is gone.
        if done > self.given.load(Ordering::Acquire) {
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
        self.known.fetch_max(done, Ordering::AcqRel);
        Ok(())
    }

    /// Whether work is over. Only a lost device ends it with an error; others
    /// say that the driver could not answer.
    fn is_over(&self, submission: u64) -> Result<bool> {
        if self.known.load(Ordering::Acquire) >= submission {
            return Ok(true);
        }
        // SAFETY: the semaphore is a timeline.
        match unsafe { self.context.device.get_semaphore_counter_value(self.semaphore) } {
            Ok(done) => self.confirm(done).map(|()| done >= submission),
            Err(vk::Result::ERROR_DEVICE_LOST) => Err(self.context.lose()),
            Err(_) => Ok(false),
        }
    }

    fn wait(&self, submission: u64, timeout: Option<Duration>) -> Result<()> {
        let deadline = timeout.and_then(|timeout| Instant::now().checked_add(timeout));
        let (semaphores, values) = ([self.semaphore], [submission]);
        let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
        while self.known.load(Ordering::Acquire) < submission {
            let left = deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()));
            let timeout = left.map_or(u64::MAX, |left| left.as_nanos().try_into().unwrap_or(u64::MAX));
            // SAFETY: the structures live until after the call.
            match unsafe { self.context.device.wait_semaphores(&info, timeout) } {
                Ok(()) => self.confirm(submission)?,
                Err(vk::Result::ERROR_DEVICE_LOST) => return Err(self.context.lose()),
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
pub struct FrameUse {
    timeline: Arc<Timeline>,
    submission: u64,
}

impl FrameUse {
    pub fn is_over(&self) -> bool {
        // If the device is lost the work is over, too.
        self.timeline.is_over(self.submission).unwrap_or(true)
    }

    #[cfg(feature = "surface")]
    pub fn wait(&self) {
        // (As above.)
        let _ = self.timeline.wait(self.submission, None);
    }
}

/// The images of windows that a submission uses, each of them once.
#[derive(Clone, Copy)]
pub enum Frames<'a> {
    /// Those that a program draws to or reads. If one was shown or replaced, the submission is
    /// refused.
    Open(&'a [&'a VulkanTexture]),
    /// One that nobody else gets any more, but whose image is still there: it is about to be shown.
    #[cfg_attr(not(feature = "surface"), allow(dead_code))]
    Closed(&'a VulkanTexture),
}

/// A command buffer, and memory for arguments that are too long for it.
struct Recorder {
    context: Arc<Context>,
    pool: vk::CommandPool,
    buffer: vk::CommandBuffer,
    pages: Vec<VulkanAllocation>,
    page: usize,
    used: u64,
    waits: Vec<Arc<Timeline>>,
}

impl Drop for Recorder {
    fn drop(&mut self) {
        // SAFETY: the queue drops recorders only when their work is done.
        unsafe { self.context.device.destroy_command_pool(self.pool, None) };
    }
}

#[derive(Default)]
struct QueueState {
    running: VecDeque<(u64, Recorder)>,
    idle: Vec<Recorder>,
    /// Textures that go when a submission is done.
    leaving: Vec<(u64, TextureRemains)>,
}

pub struct VulkanQueue {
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

    pub fn new(context: Arc<Context>, kind: crate::QueueKind, beginner: Option<Arc<Self>>) -> Result<Self> {
        let (queue, family) = context.queue(kind);
        let timeline = Arc::new(Timeline::new(&context)?);
        let last = AtomicU64::new(0);
        Ok(Self { context, queue, family, timeline, last, beginner, state: Mutex::default() })
    }

    #[cfg(feature = "surface")]
    pub fn context(&self) -> &Arc<Context> {
        &self.context
    }

    #[cfg(feature = "surface")]
    pub fn queue(&self) -> &Arc<Mutex<vk::Queue>> {
        &self.queue
    }

    fn is_over(&self, submission: u64) -> Result<bool> {
        self.timeline.is_over(submission)
    }

    /// Gives an image that nobody used yet the layout it has between uses, and
    /// the submission that does it. It is one of its own, so that queues can
    /// use different parts of a texture in any order.
    pub fn begin(&self, texture: &VulkanTexture) -> Result<u64> {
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
    pub fn finish_frame(&self, frame: &VulkanTexture) -> Result<()> {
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
    pub fn signal(&self, semaphore: vk::Semaphore) -> Result<()> {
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
    pub fn leave(&self, submission: u64, remains: TextureRemains) {
        Lock::get(&self.state).leaving.push((submission, remains));
        self.release_left();
    }

    /// Destroys the textures that were left here, as far as work on them is over.
    pub fn release_left(&self) {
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
        let device = &self.context.device;
        // SAFETY: the pool's commands are done, and it is used by one thread.
        unsafe {
            if let Some(mut recorder) = state.idle.pop() {
                device.reset_command_pool(recorder.pool, vk::CommandPoolResetFlags::empty()).map_err(Context::error)?;
                (recorder.page, recorder.used) = (0, 0);
                return Ok(recorder);
            }
            let info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                .queue_family_index(self.family);
            let pool = device.create_command_pool(&info, None).map_err(Context::error)?;
            let mut recorder = Recorder {
                context: self.context.clone(),
                pool,
                buffer: vk::CommandBuffer::null(),
                pages: Vec::new(),
                page: 0,
                used: 0,
                waits: Vec::new(),
            };
            let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
            let buffers = device.allocate_command_buffers(&info).map_err(Context::error)?;
            recorder.buffer = buffers.first().copied().ok_or_else(|| Context::failed("no command buffer"))?;
            Ok(recorder)
        }
    }

    /// Records with `record` and submits. `begun` is the last submission that
    /// gave a texture in use its first layout, and `frames` are the images of windows
    /// that it uses, each of them once.
    ///
    /// These come from the window in no layout, and go back to it after any submission, as
    /// nobody knows which one is the last. So the first one takes them over, and each leaves
    /// them ready to be shown: with submissions of their own for that, a picture took three.
    pub fn run(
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
        let shown = ImageUse { access: vk::AccessFlags2::NONE, ..ImageUse::any(vk::ImageLayout::PRESENT_SRC_KHR) };
        let taken: Vec<_> = frames
            .iter()
            .zip(&uses)
            .map(|(frame, uses)| {
                let from = if uses.is_empty() { ImageUse::any(vk::ImageLayout::UNDEFINED) } else { shown };
                (*frame, frame.range(), from, Encoder::home(frame))
            })
            .collect();
        let given: Vec<_> = frames.iter().map(|frame| (*frame, frame.range(), Encoder::home(frame), shown)).collect();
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
                let mut encoder = Encoder {
                    context: &self.context,
                    family: self.family,
                    recorder: &mut recorder,
                    bound: None,
                    pipeline: vk::Pipeline::null(),
                };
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
            commands.iter().try_for_each(|command| encoder.encode(command))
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

/// Turns commands into those of a command buffer.
pub struct Encoder<'a> {
    context: &'a Context,
    family: u32,
    recorder: &'a mut Recorder,
    /// Where the descriptors are bound.
    bound: Option<vk::PipelineBindPoint>,
    /// The kernel that runs next, unless another one is asked for: a large dispatch is
    /// many small ones.
    pipeline: vk::Pipeline,
}

/// A use of an image: its layout, and where in the pipeline it is.
#[derive(Clone, Copy)]
struct ImageUse {
    layout: vk::ImageLayout,
    stages: vk::PipelineStageFlags2,
    access: vk::AccessFlags2,
}

impl ImageUse {
    const COLOR: Self = Self {
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        stages: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        access: vk::AccessFlags2::from_raw(
            vk::AccessFlags2::COLOR_ATTACHMENT_READ.as_raw() | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw(),
        ),
    };
    const DEPTH: Self = Self {
        layout: vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
        stages: vk::PipelineStageFlags2::from_raw(
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw(),
        ),
        access: vk::AccessFlags2::from_raw(
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw(),
        ),
    };
    const COPY_FROM: Self = Self {
        layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        stages: vk::PipelineStageFlags2::ALL_TRANSFER,
        access: vk::AccessFlags2::TRANSFER_READ,
    };
    const COPY_TO: Self = Self {
        layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        stages: vk::PipelineStageFlags2::ALL_TRANSFER,
        access: vk::AccessFlags2::TRANSFER_WRITE,
    };

    /// The same use of a texture whose layout may fit everything.
    fn of(self, texture: &VulkanTexture) -> Self {
        let layout = if texture.home == vk::ImageLayout::GENERAL { texture.home } else { self.layout };
        Self { layout, ..self }
    }

    /// Anything, in this layout.
    const fn any(layout: vk::ImageLayout) -> Self {
        Self {
            layout,
            stages: vk::PipelineStageFlags2::ALL_COMMANDS,
            access: vk::AccessFlags2::from_raw(
                vk::AccessFlags2::MEMORY_READ.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
            ),
        }
    }
}

impl Encoder<'_> {
    fn device(&self) -> &ash::Device {
        &self.context.device
    }

    fn barrier(&mut self, stages: vk::PipelineStageFlags2, access: vk::AccessFlags2) {
        let access =
            if stages == vk::PipelineStageFlags2::HOST { access } else { access | vk::AccessFlags2::MEMORY_WRITE };
        let barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(stages)
            .dst_access_mask(access)];
        let info = vk::DependencyInfo::default().memory_barriers(&barriers);
        // SAFETY: the command buffer is being recorded, outside of a pass.
        unsafe { self.device().cmd_pipeline_barrier2(self.recorder.buffer, &info) };
    }

    pub fn texture(texture: &TextureMemory) -> Result<&VulkanTexture> {
        let object = match &texture.storage {
            TextureStorage::Object(object) => object.as_any().downcast_ref::<VulkanTexture>(),
            TextureStorage::Memory { .. } => None,
        };
        let object = object.ok_or_else(|| Context::failed("a texture of another backend"))?;
        object.check()?;
        Ok(object)
    }

    fn memory(memory: &Arc<dyn Allocation>) -> Result<vk::Buffer> {
        let memory = memory.as_any().downcast_ref::<VulkanAllocation>();
        memory.map(|m| m.buffer).ok_or_else(|| Context::failed("memory of another backend"))
    }

    /// What an image is between uses.
    fn home(texture: &VulkanTexture) -> ImageUse {
        ImageUse::any(texture.home)
    }

    /// Fills an image that is there to be copied to with zeros.
    fn clear(&mut self, texture: &VulkanTexture) {
        let (buffer, layout, ranges) = (self.recorder.buffer, ImageUse::COPY_TO.layout, [texture.range()]);
        // SAFETY: the command buffer is being recorded, by a queue that can
        // draw, and the image has this layout.
        unsafe {
            if texture.aspect == vk::ImageAspectFlags::DEPTH {
                let zero = vk::ClearDepthStencilValue::default();
                self.device().cmd_clear_depth_stencil_image(buffer, texture.image, layout, &zero, &ranges);
            } else {
                let zero = vk::ClearColorValue::default();
                self.device().cmd_clear_color_image(buffer, texture.image, layout, &zero, &ranges);
            }
        }
    }

    /// Changes the use of parts of images, from one to another.
    fn transition(&mut self, parts: &[(&VulkanTexture, vk::ImageSubresourceRange, ImageUse, ImageUse)]) {
        let barriers = parts.iter().map(|(texture, range, from, to)| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(from.stages)
                .src_access_mask(from.access)
                .dst_stage_mask(to.stages)
                .dst_access_mask(to.access)
                .old_layout(from.layout)
                .new_layout(to.layout)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(texture.image)
                .subresource_range(*range)
        });
        let barriers: Vec<_> = barriers.collect();
        let info = vk::DependencyInfo::default().image_memory_barriers(&barriers);
        // SAFETY: the command buffer is being recorded, outside of a pass.
        unsafe { self.device().cmd_pipeline_barrier2(self.recorder.buffer, &info) };
    }

    fn encode(&mut self, command: &Command) -> Result<()> {
        let buffer = self.recorder.buffer;
        match command {
            Command::Barrier => {
                self.barrier(vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_READ);
                Ok(())
            }
            Command::Dispatch { program, arguments, groups, .. } => {
                let Some(program) = program.as_any().downcast_ref::<VulkanProgram>() else {
                    return Err(Context::failed("a program of another backend"));
                };
                self.dispatch(program, arguments, groups)
            }
            Command::Copy { from, to, size } => {
                let regions = [vk::BufferCopy { src_offset: from.1, dst_offset: to.1, size: *size }];
                let (from, to) = (Self::memory(&from.0)?, Self::memory(&to.0)?);
                if *size > 0 {
                    // SAFETY: the frontend checked both ranges.
                    unsafe { self.device().cmd_copy_buffer(buffer, from, to, &regions) };
                }
                Ok(())
            }
            Command::Fill { memory, offset, size, value } => {
                let memory = Self::memory(memory)?;
                if *size > 0 {
                    // SAFETY: the frontend checked the range and that it is
                    // made of whole words.
                    unsafe { self.device().cmd_fill_buffer(buffer, memory, *offset, *size, *value) };
                }
                Ok(())
            }
            Command::CopyToTexture { from, texture, region } => {
                let region = self.region(texture, region, from.1)?;
                let (memory, texture) = (Self::memory(&from.0)?, Self::texture(texture)?);
                let range = Self::part(&region.image_subresource);
                let to = self.start_copy(texture, range, ImageUse::COPY_TO);
                // SAFETY: the frontend checked the size of the buffer.
                unsafe {
                    self.device().cmd_copy_buffer_to_image(buffer, memory, texture.image, to.layout, &[region]);
                }
                self.end_copy(texture, range, to);
                Ok(())
            }
            Command::CopyFromTexture { texture, region, to } => {
                let region = self.region(texture, region, to.1)?;
                let (memory, texture) = (Self::memory(&to.0)?, Self::texture(texture)?);
                let range = Self::part(&region.image_subresource);
                let from = self.start_copy(texture, range, ImageUse::COPY_FROM);
                // SAFETY: the frontend checked the size of the buffer.
                unsafe {
                    self.device().cmd_copy_image_to_buffer(buffer, texture.image, from.layout, memory, &[region]);
                }
                self.end_copy(texture, range, from);
                Ok(())
            }
            Command::Render(pass) => self.render(pass),
        }
    }

    /// What a copy of a region, packed at an offset, is.
    fn region(&self, texture: &TextureMemory, region: &TextureRegion, offset: u64) -> Result<vk::BufferImageCopy> {
        let descriptor = &texture.descriptor;
        if descriptor.format.is_depth() && !self.context.is_general(self.family) {
            return Err(Error::Invalid("depth textures are copied on general queues only".to_owned()));
        }
        // Some queues that only copy know nothing but whole levels, or blocks.
        if *region != descriptor.level(region.level) && !self.context.copies_texels(self.family) {
            return Err(Error::Invalid("parts of a texture are not copied by this copy queue".to_owned()));
        }
        let ([x, y, z], [width, height, depth]) = (region.origin.map(|place| place as i32), region.size);
        let (layer, layers, z, depth) =
            if descriptor.kind == TextureKind::D3 { (0, 1, z, depth) } else { (region.origin[2], depth, 0, 1) };
        Ok(vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: Self::texture(texture)?.aspect,
                mip_level: region.level,
                base_array_layer: layer,
                layer_count: layers,
            })
            .image_offset(vk::Offset3D { x, y, z })
            .image_extent(vk::Extent3D { width, height, depth }))
    }

    /// What of an image a copy touches. Another queue may use its other levels
    /// and layers.
    fn part(layers: &vk::ImageSubresourceLayers) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            aspect_mask: layers.aspect_mask,
            base_mip_level: layers.mip_level,
            level_count: 1,
            base_array_layer: layers.base_array_layer,
            layer_count: layers.layer_count,
        }
    }

    /// Prepares a part of an image for a copy. Textures whose layout fits
    /// everything stay as they are.
    fn start_copy(&mut self, texture: &VulkanTexture, range: vk::ImageSubresourceRange, copy: ImageUse) -> ImageUse {
        let copy = copy.of(texture);
        if copy.layout != texture.home {
            self.transition(&[(texture, range, Self::home(texture), copy)]);
        }
        copy
    }

    fn end_copy(&mut self, texture: &VulkanTexture, range: vk::ImageSubresourceRange, copy: ImageUse) {
        if copy.layout != texture.home {
            self.transition(&[(texture, range, copy, Self::home(texture))]);
        }
    }

    fn bind(&mut self, point: vk::PipelineBindPoint) {
        if self.bound != Some(point) {
            self.bound = Some(point);
            let (buffer, layout) = (self.recorder.buffer, self.context.layout);
            // SAFETY: set and layout live as long as the context.
            unsafe { self.device().cmd_bind_descriptor_sets(buffer, point, layout, 0, &[self.context.set], &[]) };
        }
    }

    fn push(&mut self, offset: u32, bytes: &[u8]) {
        let (buffer, layout) = (self.recorder.buffer, self.context.layout);
        // SAFETY: callers push no more than the layout has room for.
        unsafe { self.device().cmd_push_constants(buffer, layout, Context::STAGES, offset, bytes) };
    }

    /// Copies arguments to memory that lives as long as the work, and gives
    /// their address.
    fn long_arguments(&mut self, bytes: &[u8]) -> Result<u64> {
        const PAGE: u64 = 1 << 16;
        let size = bytes.len() as u64;
        let recorder = &mut *self.recorder;
        while recorder.pages.get(recorder.page).is_some_and(|page| recorder.used + size > page.size()) {
            (recorder.page, recorder.used) = (recorder.page + 1, 0);
        }
        if recorder.page == recorder.pages.len() {
            let page = VulkanAllocation::new(&recorder.context, size.max(PAGE), MemoryLocation::DeviceWrite)?;
            recorder.pages.push(page);
        }
        let page = &recorder.pages[recorder.page];
        let mapped = page.mapped().ok_or_else(|| Context::failed("host memory is not mapped"))?;
        // SAFETY: the bytes fit, and no running work uses this part.
        unsafe {
            let to = mapped.add(recorder.used as usize).as_ptr();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), to, bytes.len());
        }
        let address = page.address() + recorder.used;
        recorder.used += size.next_multiple_of(64);
        Ok(address)
    }

    fn dispatch(&mut self, program: &VulkanProgram, arguments: &[u8], groups: &GroupCount) -> Result<()> {
        if !self.context.computes(self.family) {
            return Err(Error::Invalid("copy queues cannot run kernels".to_owned()));
        }
        self.bind(vk::PipelineBindPoint::COMPUTE);
        let buffer = self.recorder.buffer;
        if arguments.len() <= self.context.abilities.options.push_constants as usize {
            self.push(0, arguments);
        } else {
            let address = self.long_arguments(arguments)?;
            self.push(0, &address.to_ne_bytes());
        }
        if std::mem::replace(&mut self.pipeline, program.pipeline) != program.pipeline {
            // SAFETY: the pipeline is alive: the commands keep it.
            unsafe { self.device().cmd_bind_pipeline(buffer, vk::PipelineBindPoint::COMPUTE, program.pipeline) };
        }
        match *groups {
            // SAFETY: the frontend splits what is more than the device allows.
            GroupCount::Direct([x, y, z]) => unsafe { self.device().cmd_dispatch(buffer, x, y, z) },
            GroupCount::Indirect(ref memory, offset) => {
                // SAFETY: the frontend checked that three numbers fit.
                unsafe { self.device().cmd_dispatch_indirect(buffer, Self::memory(memory)?, offset) };
            }
        }
        Ok(())
    }

    fn store(store: Store) -> vk::AttachmentStoreOp {
        match store {
            Store::Keep => vk::AttachmentStoreOp::STORE,
            Store::Discard => vk::AttachmentStoreOp::DONT_CARE,
        }
    }

    fn render(&mut self, pass: &RenderPass) -> Result<()> {
        if !self.context.is_general(self.family) {
            return Err(Error::Invalid("only general queues can draw".to_owned()));
        }
        let mut used: Vec<(&VulkanTexture, vk::ImageSubresourceRange, ImageUse)> = Vec::new();
        let mut colors = Vec::with_capacity(pass.colors.len());
        for color in &pass.colors {
            let texture = Self::texture(&color.texture)?;
            let level = |level, layer| vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: level,
                level_count: 1,
                base_array_layer: layer,
                layer_count: 1,
            };
            let usage = ImageUse::COLOR.of(texture);
            used.push((texture, level(color.level, color.layer), usage));
            let mut info = vk::RenderingAttachmentInfo::default()
                .image_view(texture.target(color.level, color.layer)?)
                .image_layout(usage.layout)
                .store_op(Self::store(color.store));
            info = match color.load {
                Load::Clear(float32) => info
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32 } }),
                Load::Keep => info.load_op(vk::AttachmentLoadOp::LOAD),
            };
            if let Some(resolve) = &color.resolve {
                let resolve = Self::texture(resolve)?;
                let usage = ImageUse::COLOR.of(resolve);
                used.push((resolve, level(0, 0), usage));
                info = info
                    .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                    .resolve_image_view(resolve.target(0, 0)?)
                    .resolve_image_layout(usage.layout);
            }
            colors.push(info);
        }
        let mut depth = None;
        if let Some((texture, load)) = &pass.depth {
            let texture = Self::texture(texture)?;
            let range = vk::ImageSubresourceRange { level_count: 1, layer_count: 1, ..texture.range() };
            let usage = ImageUse::DEPTH.of(texture);
            used.push((texture, range, usage));
            let info = vk::RenderingAttachmentInfo::default()
                .image_view(texture.target(0, 0)?)
                .image_layout(usage.layout)
                .store_op(Self::store(pass.depth_store));
            depth = Some(match load {
                Load::Clear(depth) => info.load_op(vk::AttachmentLoadOp::CLEAR).clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue { depth: *depth, stencil: 0 },
                }),
                Load::Keep => info.load_op(vk::AttachmentLoadOp::LOAD),
            });
        }
        let before: Vec<_> = used.iter().map(|(t, range, usage)| (*t, *range, Self::home(t), *usage)).collect();
        let after: Vec<_> = used.iter().map(|(t, range, usage)| (*t, *range, *usage, Self::home(t))).collect();
        self.transition(&before);
        let [width, height] = pass.size;
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width, height } };
        let mut info = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&colors);
        if let Some(depth) = &depth {
            info = info.depth_attachment(depth);
        }
        // Clip space has y up, as everywhere in Mibri.
        let viewport = vk::Viewport {
            x: 0.0,
            y: height as f32,
            width: width as f32,
            height: -(height as f32),
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let buffer = self.recorder.buffer;
        // SAFETY: the attachments are in their layouts, and alive: the
        // commands keep them.
        let result = unsafe {
            self.device().cmd_begin_rendering(buffer, &info);
            self.device().cmd_set_viewport(buffer, 0, &[viewport]);
            let result = self.draws(pass);
            self.device().cmd_end_rendering(buffer);
            result
        };
        self.transition(&after);
        result
    }

    /// Calls `draw` with the offset and the number of as many indirect draws as
    /// one command does, until all are done.
    fn at_once(&self, offset: u64, stride: u32, draws: u32, draw: impl Fn(u64, u32)) {
        let most = self.recorder.context.abilities.draws_at_once;
        for first in (0..draws).step_by(most as usize) {
            draw(offset + first as u64 * stride as u64, most.min(draws - first));
        }
    }

    fn draws(&mut self, pass: &RenderPass) -> Result<()> {
        self.bind(vk::PipelineBindPoint::GRAPHICS);
        let buffer = self.recorder.buffer;
        let (mut bound, mut area) = (vk::Pipeline::null(), None);
        for draw in &pass.draws {
            let Some(program) = draw.program.as_any().downcast_ref::<VulkanProgram>() else {
                return Err(Context::failed("a program of another backend"));
            };
            let vertex = self.long_arguments(&draw.vertex_arguments)?;
            let fragment = self.long_arguments(&draw.fragment_arguments)?;
            self.push(0, bytemuck::cast_slice(&[vertex, fragment]));
            let [x, y, width, height] = draw.scissor;
            let scissor = vk::Rect2D {
                offset: vk::Offset2D { x: x as i32, y: y as i32 },
                extent: vk::Extent2D { width, height },
            };
            let (first, instances) = (draw.instances.start, draw.instances.len() as u32);
            // SAFETY: vertices are fetched by the shader, which checks its
            // indices; the index buffer has `count` numbers.
            unsafe {
                if bound != program.pipeline {
                    bound = program.pipeline;
                    self.device().cmd_bind_pipeline(buffer, vk::PipelineBindPoint::GRAPHICS, bound);
                }
                if area.replace(draw.scissor) != Some(draw.scissor) {
                    self.device().cmd_set_scissor(buffer, 0, &[scissor]);
                }
                match &draw.vertices {
                    Vertices::Range(range) => {
                        self.device().cmd_draw(buffer, range.len() as u32, instances, range.start, first);
                    }
                    Vertices::Indexed { memory, offset, count } => {
                        let indices = Self::memory(memory)?;
                        self.device().cmd_bind_index_buffer(buffer, indices, *offset, vk::IndexType::UINT32);
                        self.device().cmd_draw_indexed(buffer, *count, instances, 0, 0, first);
                    }
                    Vertices::Indirect { memory, offset, draws } => {
                        let (memory, stride) = (Self::memory(memory)?, size_of::<DrawArguments>() as u32);
                        self.at_once(*offset, stride, *draws, |offset, count| {
                            self.device().cmd_draw_indirect(buffer, memory, offset, count, stride);
                        });
                    }
                    Vertices::IndexedIndirect { indices, memory, offset, draws } => {
                        let (memory, stride) = (Self::memory(memory)?, size_of::<IndexedDrawArguments>() as u32);
                        let numbers = Self::memory(&indices.0)?;
                        self.device().cmd_bind_index_buffer(buffer, numbers, indices.1, vk::IndexType::UINT32);
                        self.at_once(*offset, stride, *draws, |offset, count| {
                            self.device().cmd_draw_indexed_indirect(buffer, memory, offset, count, stride);
                        });
                    }
                }
            }
        }
        Ok(())
    }
}
