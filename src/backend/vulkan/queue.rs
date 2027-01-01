use super::api::{self, Code, Constant, StructureType};
use super::context::Context;
use super::memory::{Allocation, Allocator};
use crate::backend::{Arguments, Program};
use crate::compile::spirv::Module;
use crate::error::{Error, Result};
use crate::ir::Kernel;
use std::collections::VecDeque;
use std::fmt;
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Tells the device that something was done: work on one side, a window on the
/// other.
#[derive(Debug)]
pub struct Semaphore {
    context: Arc<Context>,
    pub handle: api::Semaphore,
}

impl Semaphore {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        let info = api::SemaphoreCreateInfo { structure: StructureType::SEMAPHORE_CREATE_INFO, next: null(), flags: 0 };
        let mut handle = 0;
        // SAFETY: the structure lives until the call returns.
        unsafe { (context.functions.create_semaphore)(context.device, &info, null(), &mut handle) }
            .check("vkCreateSemaphore")?;
        Ok(Self { context: context.clone(), handle })
    }
}

impl Drop for Semaphore {
    fn drop(&mut self) {
        // SAFETY: work that waits for the semaphore or signals it holds it, so the
        // device is done with it. A window is, too, when its swapchain is gone.
        unsafe { (self.context.functions.destroy_semaphore)(self.context.device, self.handle, null()) };
    }
}

/// Commands that are given to the device together, with all that they use.
struct Batch {
    context: Arc<Context>,
    pool: api::CommandPool,
    commands: api::CommandBuffer,
    /// Signalled when the device is done with the commands.
    fence: api::Fence,
    /// Memory of the host for the blocks of arguments. The first piece starts with
    /// the proof.
    arguments: Vec<Allocation>,
    /// The bytes of the last piece that are taken.
    taken: u64,
    /// What the commands use, which lives until they are done.
    memory: Vec<Arc<Allocation>>,
    programs: Vec<Arc<dyn Program>>,
    /// For a frame of a window: what its copy waits for, and what the end of the
    /// batch signals.
    frame: Option<[Arc<Semaphore>; 2]>,
    /// How many commands there are, and how many bytes they copy.
    length: u32,
    copied: u64,
    /// The pipeline that the last dispatch used, which the next need not bind.
    pipeline: api::Pipeline,
    /// The number that the device writes when it is done.
    serial: u32,
}

// SAFETY: the handles name objects of the device that only this batch uses, and a
// batch is only reached under the lock of its queue.
unsafe impl Send for Batch {}

impl Batch {
    /// The size of a piece of memory for arguments.
    const ARGUMENTS: u64 = 64 << 10;

    /// The bytes at the start of the first piece where the device writes that it
    /// is done.
    const PROOF: u64 = 8;

    /// The commands after which a batch is started without waiting for more.
    const LENGTH: u32 = 1024;

    /// The most bytes that one command copies between the host and the device,
    /// and the bytes of copies after which a batch is started.
    const COPY: u64 = 32 << 20;

    fn new(context: &Arc<Context>, host: &Arc<Allocator>) -> Result<Self> {
        let (device, functions) = (context.device, &context.functions);
        let arguments = vec![host.allocate(Self::ARGUMENTS)?];
        // (From here on `drop` destroys what was made, if something fails.)
        let mut batch = Self {
            context: context.clone(),
            pool: 0,
            commands: null_mut(),
            fence: 0,
            arguments,
            taken: Self::PROOF,
            memory: Vec::new(),
            programs: Vec::new(),
            frame: None,
            length: 0,
            copied: 0,
            pipeline: 0,
            serial: 0,
        };
        let info = api::CommandPoolCreateInfo {
            structure: StructureType::COMMAND_POOL_CREATE_INFO,
            next: null(),
            flags: 0,
            queue_family_index: context.family,
        };
        // SAFETY: the structure lives until the call returns.
        unsafe { (functions.create_command_pool)(device, &info, null(), &mut batch.pool) }
            .check("vkCreateCommandPool")?;
        let info = api::CommandBufferAllocateInfo {
            structure: StructureType::COMMAND_BUFFER_ALLOCATE_INFO,
            next: null(),
            command_pool: batch.pool,
            level: Constant::COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        // SAFETY: the pool is new and only used here, and there is room for the
        // one command buffer that is asked for.
        unsafe { (functions.allocate_command_buffers)(device, &info, &mut batch.commands) }
            .check("vkAllocateCommandBuffers")?;
        let info = api::FenceCreateInfo { structure: StructureType::FENCE_CREATE_INFO, next: null(), flags: 0 };
        // SAFETY: the structure lives until the call returns.
        unsafe { (functions.create_fence)(device, &info, null(), &mut batch.fence) }.check("vkCreateFence")?;
        Ok(batch)
    }

    /// Starts the recording of commands.
    fn begin(&mut self) -> Result<()> {
        let info = api::CommandBufferBeginInfo {
            structure: StructureType::COMMAND_BUFFER_BEGIN_INFO,
            next: null(),
            flags: Constant::COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT,
            inheritance_info: null(),
        };
        // SAFETY: the command buffer is new or was reset, and only used here.
        unsafe { (self.context.functions.begin_command_buffer)(self.commands, &info) }.check("vkBeginCommandBuffer")
    }

    /// Makes a batch whose commands are done ready for new ones, and lets go of
    /// what they used.
    fn reset(&mut self) -> Result<()> {
        let (device, functions) = (self.context.device, &self.context.functions);
        self.memory.clear();
        self.programs.clear();
        self.frame = None;
        self.arguments.truncate(1);
        (self.taken, self.length, self.copied, self.pipeline) = (Self::PROOF, 0, 0, 0);
        // SAFETY: the device is done with the commands of the pool, and with the
        // fence.
        unsafe {
            (functions.reset_command_pool)(device, self.pool, 0).check("vkResetCommandPool")?;
            (functions.reset_fences)(device, 1, &self.fence).check("vkResetFences")
        }
    }

    fn is_full(&self) -> bool {
        self.length >= Self::LENGTH || self.copied >= Self::COPY
    }

    /// Room for `bytes` bytes of arguments: where the host writes them, and their
    /// address for kernels.
    fn reserve(&mut self, host: &Arc<Allocator>, bytes: u64) -> Result<(*mut u8, u64)> {
        let fits = |piece: &Allocation, taken: u64| taken.checked_add(bytes).is_some_and(|end| end <= piece.size);
        if !self.arguments.last().is_some_and(|piece| fits(piece, self.taken)) {
            self.arguments.push(host.allocate(bytes.max(Self::ARGUMENTS))?);
            self.taken = 0;
        }
        let piece = self.arguments.last().expect("there is a piece that fits");
        let taken = self.taken;
        self.taken += bytes;
        // SAFETY: `taken` and the bytes after it lie inside of the piece, which is
        // memory that the host reaches.
        Ok((unsafe { piece.pointer.add(taken as usize) }, piece.address + taken))
    }

    /// Lets the commands that follow see what those before them wrote.
    fn barrier(&mut self) {
        let stages = Constant::PIPELINE_STAGE_COMPUTE_SHADER | Constant::PIPELINE_STAGE_TRANSFER;
        let reads = Constant::ACCESS_SHADER_READ | Constant::ACCESS_TRANSFER_READ;
        let writes = Constant::ACCESS_SHADER_WRITE | Constant::ACCESS_TRANSFER_WRITE;
        self.barrier_to(stages, reads | writes);
    }

    /// Lets `stages` see with `access` what the commands before wrote.
    fn barrier_to(&mut self, stages: api::Flags, access: api::Flags) {
        let before = Constant::PIPELINE_STAGE_COMPUTE_SHADER | Constant::PIPELINE_STAGE_TRANSFER;
        let barrier = api::MemoryBarrier {
            structure: StructureType::MEMORY_BARRIER,
            next: null(),
            src_access_mask: Constant::ACCESS_SHADER_WRITE | Constant::ACCESS_TRANSFER_WRITE,
            dst_access_mask: access,
        };
        // SAFETY: the command buffer is being recorded, and the barrier lives
        // until the call returns.
        unsafe {
            (self.context.functions.cmd_pipeline_barrier)(
                self.commands,
                before,
                stages,
                0,
                1,
                &barrier,
                0,
                null(),
                0,
                null(),
            )
        };
        self.length += 1;
    }

    /// Starts `groups` workgroups of a pipeline, with the address of its
    /// arguments.
    fn dispatch(&mut self, pipeline: api::Pipeline, arguments: u64, groups: [u32; 3]) {
        let functions = &self.context.functions;
        // SAFETY: the command buffer is being recorded; the pipeline is one of the
        // device with the layout of the context, whose push constant is this one
        // number; and the caller keeps what the commands use.
        unsafe {
            if self.pipeline != pipeline {
                (functions.cmd_bind_pipeline)(self.commands, Constant::PIPELINE_BIND_POINT_COMPUTE, pipeline);
                self.pipeline = pipeline;
            }
            let (layout, stage) = (self.context.layout, Constant::SHADER_STAGE_COMPUTE);
            (functions.cmd_push_constants)(
                self.commands,
                layout,
                stage,
                0,
                Context::PUSHED,
                (&raw const arguments).cast(),
            );
            (functions.cmd_dispatch)(self.commands, groups[0], groups[1], groups[2]);
        }
        self.length += 1;
    }

    /// Fills a range, whose start and size are multiples of four, with a word.
    fn fill(&mut self, buffer: api::Buffer, offset: u64, size: u64, word: u32) {
        // SAFETY: the command buffer is being recorded, and the range lies in the
        // buffer, which was made to be copied to.
        unsafe { (self.context.functions.cmd_fill_buffer)(self.commands, buffer, offset, size, word) };
        self.length += 1;
    }

    fn copy(&mut self, from: api::Buffer, to: api::Buffer, region: api::BufferCopy) {
        // SAFETY: the command buffer is being recorded, and the ranges lie in the
        // buffers, which were made to be copied from and to.
        unsafe { (self.context.functions.cmd_copy_buffer)(self.commands, from, to, 1, &region) };
        self.length += 1;
        self.copied += region.size;
    }

    /// Where the device writes its proof.
    fn proof(&self) -> (&Allocation, *mut u32) {
        let first = &self.arguments[0];
        (first, first.pointer.cast())
    }

    /// Ends the recording and gives the commands to the device.
    fn submit(&mut self, serial: u32) -> Result<()> {
        let functions = self.context.functions;
        self.serial = serial;
        let (first, proof) = self.proof();
        let (buffer, offset) = (first.buffer, first.offset);
        // SAFETY: the first bytes of the first piece are kept for the proof, and
        // the piece starts at a multiple of the size of a word.
        unsafe { proof.write_volatile(0) };
        // The last command: a device that was reset signals fences as if it had
        // done its work, and this number is then missing.
        // (The barrier: nothing else keeps a fill behind the work before it.)
        self.barrier();
        self.fill(buffer, offset, 4, serial);
        // A fence alone lets the host see nothing of what the device wrote.
        self.barrier_to(Constant::PIPELINE_STAGE_HOST, Constant::ACCESS_HOST_READ);
        // SAFETY: the command buffer is being recorded.
        unsafe { (functions.end_command_buffer)(self.commands) }.check("vkEndCommandBuffer")?;
        let frame = self.frame.as_ref().map(|frame| [frame[0].handle, frame[1].handle]);
        let [wait, signal] = frame.unwrap_or_default();
        let count = frame.is_some() as u32;
        let info = api::SubmitInfo {
            structure: StructureType::SUBMIT_INFO,
            next: null(),
            wait_semaphore_count: count,
            wait_semaphores: &wait,
            wait_dst_stage_mask: &Constant::PIPELINE_STAGE_TRANSFER,
            command_buffer_count: 1,
            command_buffers: &self.commands,
            signal_semaphore_count: count,
            signal_semaphores: &signal,
        };
        // SAFETY: the caller holds the lock of the queue; the commands are
        // complete, and the batch keeps what they use until they are done. The
        // numbers and the stage live until the call returns.
        unsafe { (functions.queue_submit)(self.context.queue, 1, &info, self.fence) }.check("vkQueueSubmit")
    }

    /// Whether the device is done with the commands, without waiting or, with
    /// `wait`, after waiting for it.
    fn is_done(&self, wait: bool) -> Result<bool> {
        let (device, functions) = (self.context.device, &self.context.functions);
        loop {
            // SAFETY: the fence is one of the device, and was given to the queue
            // with the commands.
            let code = unsafe {
                match wait {
                    true => (functions.wait_for_fences)(device, 1, &self.fence, Constant::TRUE, u64::MAX),
                    false => (functions.get_fence_status)(device, self.fence),
                }
            };
            match code {
                Code::SUCCESS => break,
                Code::NOT_READY => return Ok(false),
                // (Not possible without a limit of time; asked again to be sure.)
                Code::TIMEOUT => continue,
                code => return Err(code.error("waiting for the device")),
            }
        }
        // SAFETY: the device is done, so only the host uses the memory now.
        match unsafe { self.proof().1.read_volatile() } == self.serial {
            true => Ok(true),
            false => Err(Error::DeviceLost("the device says that it is done, but has not done the work".to_owned())),
        }
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        // SAFETY: the queue drops a batch only when the device does not work on
        // its commands. (Handles that are zero name nothing, which is allowed.)
        unsafe {
            (self.context.functions.destroy_fence)(self.context.device, self.fence, null());
            (self.context.functions.destroy_command_pool)(self.context.device, self.pool, null());
        }
    }
}

/// The batches of a queue.
#[derive(Default)]
struct Batches {
    /// The one that is being recorded.
    current: Option<Batch>,
    /// Those that the device works on, the oldest first.
    pending: VecDeque<Batch>,
    /// Those that are ready to be used again.
    spare: Vec<Batch>,
    /// The number of the last batch that was given to the device.
    serial: u32,
    /// Why the device does nothing any more.
    failure: Option<Error>,
}

/// The one queue of a device: it takes work in the order in which it is asked for,
/// and gives it to the device in batches.
///
/// A batch is started at once if the device has nothing to do. While the device
/// works, what is asked for is collected, so that many small pieces of work cost
/// little more than one.
pub struct Queue {
    context: Arc<Context>,
    /// Memory that the host reaches: for arguments, and for copies.
    host: Arc<Allocator>,
    batches: Mutex<Batches>,
}

impl Queue {
    /// The most batches that the device works on at once. More would let the
    /// memory of copies that are not done yet grow without a limit.
    const PENDING: usize = 4;

    /// The most batches that are kept to be used again.
    const SPARE: usize = 4;

    pub fn new(context: Arc<Context>, host: Arc<Allocator>) -> Self {
        Self { context, host, batches: Mutex::new(Batches::default()) }
    }

    /// The batches, if the device still works.
    fn batches(&self) -> Result<MutexGuard<'_, Batches>> {
        let batches = self.batches.lock().unwrap_or_else(PoisonError::into_inner);
        match &batches.failure {
            Some(failure) => Err(failure.clone()),
            None => Ok(batches),
        }
    }

    /// Ends all work after an error that leaves the order of the work broken:
    /// from now on everything fails with it.
    fn fail(&self, batches: &mut Batches, error: Error) -> Error {
        // SAFETY: the caller holds the lock of the queue. (If this fails too,
        // the device is lost, and works on nothing either.)
        unsafe { (self.context.functions.device_wait_idle)(self.context.device) };
        batches.current = None;
        batches.pending.clear();
        batches.failure = Some(error.clone());
        error
    }

    /// The batch that is being recorded, which is started if there is none.
    fn current<'a>(&self, batches: &'a mut Batches) -> Result<&'a mut Batch> {
        if batches.current.is_none() {
            let mut batch = match batches.spare.pop() {
                Some(batch) => batch,
                None => Batch::new(&self.context, &self.host)?,
            };
            batch.begin()?;
            batches.current = Some(batch);
        }
        Ok(batches.current.as_mut().expect("there is a batch now"))
    }

    /// Takes batches that are done off the device, the oldest first: after waiting
    /// for as many as `wait` says, and then all that are done already.
    fn finish(&self, batches: &mut Batches, mut wait: usize) -> Result<()> {
        while let Some(oldest) = batches.pending.front() {
            match oldest.is_done(wait > 0) {
                Ok(true) => {}
                Ok(false) => break,
                Err(error) => return Err(self.fail(batches, error)),
            }
            wait = wait.saturating_sub(1);
            let mut batch = batches.pending.pop_front().expect("the oldest batch is there");
            if batches.spare.len() < Self::SPARE && batch.reset().is_ok() {
                batches.spare.push(batch);
            }
        }
        Ok(())
    }

    /// Gives the batch that is being recorded to the device.
    fn submit(&self, batches: &mut Batches) -> Result<()> {
        let Some(mut batch) = batches.current.take() else { return Ok(()) };
        if batches.pending.len() >= Self::PENDING {
            self.finish(batches, 1)?;
        }
        // (Zero is what the proof is before the device writes it.)
        batches.serial = batches.serial.wrapping_add(1).max(1);
        match batch.submit(batches.serial) {
            Ok(()) => batches.pending.push_back(batch),
            // Work that later work may build on is missing.
            Err(error) => return Err(self.fail(batches, error)),
        }
        Ok(())
    }

    /// After something was recorded: starts it if the device has nothing else to
    /// do, or if it is much already.
    fn settle(&self, batches: &mut Batches) -> Result<()> {
        self.finish(batches, 0)?;
        if batches.pending.is_empty() || batches.current.as_ref().is_some_and(Batch::is_full) {
            self.submit(batches)?;
        }
        Ok(())
    }

    /// Fills an allocation with zeros.
    pub fn clear(&self, target: &Arc<Allocation>) -> Result<()> {
        let mut batches = self.batches()?;
        let batch = self.current(&mut batches)?;
        // (No barrier: the memory is new, so no work before this uses it.)
        batch.fill(target.buffer, target.offset, target.size, 0);
        batch.memory.push(target.clone());
        self.settle(&mut batches)
    }

    /// Starts the invocations of a grid of `size`, which has no zero. `arguments`
    /// has the addresses of its buffers already, which are those of `memory`.
    pub fn run(
        &self,
        program: &Arc<dyn Program>,
        pipeline: api::Pipeline,
        memory: Vec<Arc<Allocation>>,
        mut arguments: Arguments,
        size: [u32; 3],
    ) -> Result<()> {
        let too_large = || Error::Invalid("the grid is too large for the device".to_owned());
        if arguments.slots.len() < Kernel::HEADER as usize {
            return Err(Error::Invalid("the arguments have no header".to_owned()));
        }
        // One dispatch has a limit along each axis, so a larger grid is started
        // in parts.
        let size64 = size.map(u64::from);
        let most = self.context.description.groups.map(|groups| groups.max(1) as u64);
        let most = [most[0] * Module::GROUP as u64, most[1], most[2]];
        // (No more than the grid, so that the steps below fit every `usize`.)
        let most: [u64; 3] = std::array::from_fn(|axis| most[axis].min(size64[axis]));
        let parts = (0..3).try_fold(1u64, |parts, axis| parts.checked_mul(size64[axis].div_ceil(most[axis])));
        let block = arguments.slots.len() as u64 * 8;
        let bytes = parts.and_then(|parts| parts.checked_mul(block)).ok_or_else(too_large)?;

        let mut batches = self.batches()?;
        let batch = self.current(&mut batches)?;
        let (mut pointer, mut address) = batch.reserve(&self.host, bytes)?;
        batch.barrier();
        let starts = |axis: usize| (0..size64[axis]).step_by(most[axis] as usize);
        for z in starts(2) {
            for y in starts(1) {
                for x in starts(0) {
                    let base = [x, y, z];
                    let count: [u64; 3] = std::array::from_fn(|axis| most[axis].min(size64[axis] - base[axis]));
                    arguments.set_grid(size, base.map(|start| start as u32));
                    // SAFETY: `reserve` gave room for the blocks of all parts,
                    // which the host reaches and nothing else uses.
                    unsafe {
                        std::ptr::copy_nonoverlapping(arguments.slots.as_ptr().cast::<u8>(), pointer, block as usize)
                    };
                    let groups = [count[0].div_ceil(Module::GROUP as u64), count[1], count[2]];
                    batch.dispatch(pipeline, address, groups.map(|groups| groups as u32));
                    // SAFETY: as above: the next block, or the end of the last one.
                    (pointer, address) = (unsafe { pointer.add(block as usize) }, address + block);
                }
            }
        }
        batch.memory.extend(memory);
        batch.programs.push(program.clone());
        self.settle(&mut batches)
    }

    /// Copies from the host into an allocation, after the work that was asked for
    /// before. The range lies inside of the allocation.
    pub fn write(&self, target: &Arc<Allocation>, offset: u64, data: &[u8]) -> Result<()> {
        let mut offset = target.offset + offset;
        for part in data.chunks(Batch::COPY as usize) {
            let staging = Arc::new(self.host.allocate(part.len() as u64)?);
            // SAFETY: the allocation is new memory of the host with room for the
            // part.
            unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), staging.pointer, part.len()) };
            let region = api::BufferCopy { src_offset: staging.offset, dst_offset: offset, size: part.len() as u64 };
            let mut batches = self.batches()?;
            let batch = self.current(&mut batches)?;
            batch.barrier();
            batch.copy(staging.buffer, target.buffer, region);
            batch.memory.extend([staging, target.clone()]);
            self.settle(&mut batches)?;
            offset += part.len() as u64;
        }
        Ok(())
    }

    /// Copies from an allocation to the host, after the work that was asked for
    /// before. The range lies inside of the allocation.
    pub fn read(&self, source: &Arc<Allocation>, offset: u64, data: &mut [u8]) -> Result<()> {
        let mut offset = source.offset + offset;
        for part in data.chunks_mut(Batch::COPY as usize) {
            let staging = Arc::new(self.host.allocate(part.len() as u64)?);
            let region = api::BufferCopy { src_offset: offset, dst_offset: staging.offset, size: part.len() as u64 };
            let mut batches = self.batches()?;
            let batch = self.current(&mut batches)?;
            batch.barrier();
            batch.copy(source.buffer, staging.buffer, region);
            batch.memory.extend([staging.clone(), source.clone()]);
            self.submit(&mut batches)?;
            self.finish(&mut batches, usize::MAX)?;
            drop(batches);
            // SAFETY: the device is done with the copy, so the host alone uses
            // the allocation, which has room for the part.
            unsafe { std::ptr::copy_nonoverlapping(staging.pointer, part.as_mut_ptr(), part.len()) };
            offset += part.len() as u64;
        }
        Ok(())
    }

    /// Copies an allocation to an image of a window, after the work that was asked
    /// for before, and gives the image to the window. `record` writes the copy; it
    /// waits for the first of the semaphores, and the second is signalled when it is
    /// done. `present` then hands the image over, while nobody else uses the queue.
    ///
    /// Fails before `present` was called, or else gives what that gave.
    pub fn frame<R>(
        &self,
        source: Arc<Allocation>,
        semaphores: [Arc<Semaphore>; 2],
        record: impl FnOnce(api::CommandBuffer),
        present: impl FnOnce(api::Queue) -> R,
    ) -> Result<R> {
        let mut batches = self.batches()?;
        self.finish(&mut batches, 0)?;
        let batch = self.current(&mut batches)?;
        batch.barrier();
        record(batch.commands);
        batch.memory.push(source);
        batch.frame = Some(semaphores);
        self.submit(&mut batches)?;
        Ok(present(self.context.queue))
    }

    /// Returns when the device has done all work that it was given, also after a
    /// failure, and when the windows have what they were given to wait for.
    pub fn idle(&self) {
        let _batches = self.batches.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: the lock keeps others from the queue. (If this fails, the device
        // is lost, and works on nothing.)
        unsafe { (self.context.functions.device_wait_idle)(self.context.device) };
    }

    /// Returns when the device has done all work that was asked for.
    pub fn wait(&self) -> Result<()> {
        let mut batches = self.batches()?;
        self.submit(&mut batches)?;
        self.finish(&mut batches, usize::MAX)
    }
}

impl fmt::Debug for Queue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Queue").finish_non_exhaustive()
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // The batches are dropped after this, and the device must not work on
        // them then.
        self.idle();
    }
}
