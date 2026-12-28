//! Command buffers, and what is encoded into them.

use super::super::{Allocation, Command, Failures, GroupCount, QueueObject, Resource};
use super::Object;
use super::context::{Context, MetalProgram};
use super::memory::{MetalAllocation, MetalTexture};
use crate::commands::Fence;
use crate::device::{BackendKind, Lock};
use crate::error::{Error, Result};
use crate::ir::Access;
use crate::render::{Cull, DrawArguments, IndexedDrawArguments, Load, RenderPass, Store, Topology, Vertices};
use crate::texture::{SamplerStorage, TextureDescriptor, TextureKind, TextureMemory, TextureRegion, TextureStorage};
use block2::RcBlock;
use objc2::rc::autoreleasepool;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::*;
use std::any::Any;
use std::collections::{HashSet, VecDeque};
use std::ffi::c_void;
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
    pub(super) context: Arc<Context>,
    pub(super) queue: Object<dyn MTLCommandQueue>,
    pub(super) event: Object<dyn MTLSharedEvent>,
    pub(super) state: Mutex<QueueState>,
}

// SAFETY: command queues, shared events and committed command buffers can be
// used from any thread.
unsafe impl Send for MetalQueue {}
// SAFETY: as above.
unsafe impl Sync for MetalQueue {}

impl MetalQueue {
    /// How long a thread stays awake for the result of work that is over.
    const SETTLING: Duration = Duration::from_micros(200);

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
            let mut encoder = Encoder { context: &self.context, buffer: &buffer, current: Current::None };
            for command in commands.iter() {
                if let Err(error) = encoder.encode(command) {
                    encoder.end();
                    return Err(error);
                }
            }
            encoder.end();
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

enum Current {
    None,
    Compute(Compute),
    Blit(Object<dyn MTLBlitCommandEncoder>),
}

/// State belongs to one compute encoder, including when copies and fills
/// use kernels. A new encoder must bind the pipeline again.
struct Compute {
    encoder: Object<dyn MTLComputeCommandEncoder>,
    pipeline: Object<dyn MTLComputePipelineState>,
    resources: HashSet<(usize, bool)>,
}

/// Turns commands into those of a command buffer.
struct Encoder<'a> {
    pub(super) context: &'a Context,
    pub(super) buffer: &'a ProtocolObject<dyn MTLCommandBuffer>,
    current: Current,
}

impl Encoder<'_> {
    /// Bytes Metal copies into the command buffer itself.
    const INLINE: usize = 4096;
    /// Bytes one dispatch fills at most.
    const FILLED: u64 = 1 << 32;
    /// Bytes that are copied and filled by kernels among other kernels. To change
    /// between encoders takes the device longer than to copy so few.
    const SMALL: u64 = 1 << 20;

    fn end(&mut self) {
        match std::mem::replace(&mut self.current, Current::None) {
            Current::None => {}
            Current::Compute(compute) => compute.encoder.endEncoding(),
            Current::Blit(encoder) => encoder.endEncoding(),
        }
    }

    fn blit(&mut self) -> Result<Object<dyn MTLBlitCommandEncoder>> {
        if let Current::Blit(encoder) = &self.current {
            return Ok(encoder.clone());
        }
        self.end();
        let encoder = self.buffer.blitCommandEncoder().ok_or_else(|| Context::failed("no encoder could be made"))?;
        self.current = Current::Blit(encoder.clone());
        Ok(encoder)
    }

    fn compute(
        &mut self,
        pipeline: &Object<dyn MTLComputePipelineState>,
    ) -> Result<Object<dyn MTLComputeCommandEncoder>> {
        if let Current::Compute(compute) = &mut self.current {
            if !std::ptr::eq(&*compute.pipeline, &**pipeline) {
                compute.encoder.setComputePipelineState(pipeline);
                compute.pipeline = pipeline.clone();
            }
            return Ok(compute.encoder.clone());
        }
        self.end();
        let encoder = self.buffer.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent);
        let encoder = encoder.ok_or_else(|| Context::failed("no encoder could be made"))?;
        // SAFETY: the indices are the ones kernels use, and nothing else does.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&*self.context.textures.buffer), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(&*self.context.samplers.buffer), 0, 2);
        }
        encoder.setComputePipelineState(pipeline);
        self.current = Current::Compute(Compute {
            encoder: encoder.clone(),
            pipeline: pipeline.clone(),
            resources: HashSet::new(),
        });
        Ok(encoder)
    }

    fn memory(memory: &Arc<dyn Allocation>) -> Result<&ProtocolObject<dyn MTLBuffer>> {
        let memory = memory.as_any().downcast_ref::<MetalAllocation>();
        memory.map(|m| &*m.buffer).ok_or_else(|| Context::failed("memory of another backend"))
    }

    pub(super) fn texture(texture: &TextureMemory) -> Result<&ProtocolObject<dyn MTLTexture>> {
        let object = match &texture.storage {
            TextureStorage::Object(object) => object.as_any().downcast_ref::<MetalTexture>(),
            TextureStorage::Memory { .. } => None,
        };
        object.map(|t| &*t.texture).ok_or_else(|| Context::failed("a texture of another backend"))
    }

    /// The Metal object behind a resource; samplers need no mention.
    fn resource(resource: &Resource) -> Result<Option<&ProtocolObject<dyn MTLResource>>> {
        match resource {
            Resource::Memory { memory, .. } => Ok(Some(Self::memory(memory)?.as_ref())),
            Resource::Texture(texture) => Ok(Some(Self::texture(texture)?.as_ref())),
            Resource::Sampler(sampler) => match sampler {
                SamplerStorage::Memory(memory) => Ok(Some(Self::memory(memory)?.as_ref())),
                SamplerStorage::Object(_) => Ok(None),
            },
        }
    }

    fn usage(access: Access) -> MTLResourceUsage {
        match access {
            Access::Read => MTLResourceUsage::Read,
            Access::ReadWrite => MTLResourceUsage::Read | MTLResourceUsage::Write,
        }
    }

    pub(super) const fn size([width, height, depth]: [u32; 3]) -> MTLSize {
        MTLSize { width: width as usize, height: height as usize, depth: depth as usize }
    }

    /// Gives arguments to a stage: by `inline`, which copies the bytes into the
    /// commands, or by `buffer` if they are too many for that.
    fn give_arguments(
        &self,
        bytes: &[u8],
        inline: impl FnOnce(NonNull<c_void>, usize),
        buffer: impl FnOnce(&ProtocolObject<dyn MTLBuffer>),
    ) -> Result<()> {
        let pointer = NonNull::from(bytes).cast::<c_void>();
        if bytes.len() <= Self::INLINE {
            inline(pointer, bytes.len());
            return Ok(());
        }
        // SAFETY: Metal copies `bytes.len()` bytes from there.
        let memory = unsafe {
            self.context.device.newBufferWithBytes_length_options(
                pointer,
                bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
        };
        buffer(&*memory.ok_or(Error::OutOfMemory { bytes: bytes.len() as u64 })?);
        Ok(())
    }

    fn encode(&mut self, command: &Command) -> Result<()> {
        match command {
            // Within a blit or render encoder Metal keeps the order itself.
            Command::Barrier => {
                if let Current::Compute(compute) = &self.current {
                    compute.encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers | MTLBarrierScope::Textures);
                }
                Ok(())
            }
            Command::Dispatch { program, arguments, workgroup, groups, resources, .. } => {
                let Some(MetalProgram::Compute(pipeline)) = program.as_any().downcast_ref::<MetalProgram>() else {
                    return Err(Context::failed("not a compute program of this backend"));
                };
                self.dispatch(pipeline, arguments, *workgroup, groups, resources)
            }
            Command::Copy { from, to, size }
                if self.has_tools() && (self.suits_kernels(*size) || (from.1 | to.1 | size) % 4 != 0) =>
            {
                // (On macOS, copies of Metal itself are for multiples of four. Others were
                // right on every GPU that was tried, which is what is left without tools.)
                let unit = if (from.1 | to.1 | size) % 4 == 0 { 4 } else { 1 };
                let (source, target) = (Self::memory(&from.0)?, Self::memory(&to.0)?);
                let tools = self.context.tools()?;
                let encoder = self.compute(if unit == 4 { &tools.copy } else { &tools.copy_bytes })?;
                // The shader counts with 32 bits.
                let most = unit << 30;
                for start in (0..size.div_ceil(most)).map(|part| part * most) {
                    // SAFETY: the frontend checked both ranges.
                    unsafe {
                        encoder.setBuffer_offset_atIndex(Some(target), (to.1 + start) as usize, 0);
                        encoder.setBuffer_offset_atIndex(Some(source), (from.1 + start) as usize, 3);
                    }
                    Self::threads(&encoder, (size - start).min(most) / unit);
                }
                Ok(())
            }
            Command::Copy { from, to, size } => {
                let encoder = self.blit()?;
                // SAFETY: the frontend checked both ranges.
                unsafe {
                    encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        Self::memory(&from.0)?,
                        from.1 as usize,
                        Self::memory(&to.0)?,
                        to.1 as usize,
                        *size as usize,
                    );
                }
                Ok(())
            }
            Command::Fill { memory, offset, size, value } => self.fill(memory, *offset, *size, *value),
            Command::CopyToTexture { from, texture, region } => {
                let encoder = self.blit()?;
                let descriptor = &texture.descriptor;
                Self::slices(descriptor, region, |slice, offset, row, image, size, origin| {
                    // SAFETY: the frontend checked the size of the buffer.
                    unsafe {
                        encoder.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                            Self::memory(&from.0)?,
                            from.1 as usize + offset,
                            row,
                            image,
                            size,
                            Self::texture(texture)?,
                            slice,
                            region.level as usize,
                            origin,
                        );
                    }
                    Ok(())
                })
            }
            Command::CopyFromTexture { texture, region, to } => {
                let encoder = self.blit()?;
                let descriptor = &texture.descriptor;
                Self::slices(descriptor, region, |slice, offset, row, image, size, origin| {
                    // SAFETY: the frontend checked the size of the buffer.
                    unsafe {
                        encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                            Self::texture(texture)?,
                            slice,
                            region.level as usize,
                            origin,
                            size,
                            Self::memory(&to.0)?,
                            to.1 as usize + offset,
                            row,
                            image,
                        );
                    }
                    Ok(())
                })
            }
            Command::Render(pass) => self.render(pass),
        }
    }

    /// Calls `copy` for each slice of a region, with the slice, its offset in
    /// packed memory, the bytes of a row and of an image, its extent, and where
    /// it starts.
    fn slices(
        texture: &TextureDescriptor,
        region: &TextureRegion,
        mut copy: impl FnMut(usize, usize, usize, usize, MTLSize, MTLOrigin) -> Result<()>,
    ) -> Result<()> {
        let [width, height, depth] = region.size;
        let [x, y, z] = region.origin.map(|place| place as usize);
        let row = width as usize * texture.format.size() as usize;
        let image = row * height as usize;
        if texture.kind == TextureKind::D3 {
            return copy(0, 0, row, image, Self::size(region.size), MTLOrigin { x, y, z });
        }
        for slice in 0..depth as usize {
            copy(z + slice, slice * image, row, image, Self::size([width, height, 1]), MTLOrigin { x, y, z: 0 })?;
        }
        Ok(())
    }

    fn dispatch(
        &mut self,
        pipeline: &Object<dyn MTLComputePipelineState>,
        arguments: &[u8],
        workgroup: [u32; 3],
        groups: &GroupCount,
        resources: &[(Resource, Access)],
    ) -> Result<()> {
        let encoder = self.compute(pipeline)?;
        // SAFETY: Metal copies the bytes; the index is the one kernels use.
        unsafe {
            self.give_arguments(
                arguments,
                |bytes, length| encoder.setBytes_length_atIndex(bytes, length, 0),
                |buffer| encoder.setBuffer_offset_atIndex(Some(buffer), 0, 0),
            )?;
        }
        if let Current::Compute(compute) = &mut self.current {
            for (resource, access) in resources {
                let Some(resource) = Self::resource(resource)? else { continue };
                let key = std::ptr::from_ref(resource).cast::<()>() as usize;
                if compute.resources.insert((key, *access == Access::ReadWrite)) {
                    encoder.useResource_usage(resource, Self::usage(*access));
                }
            }
        }
        match groups {
            GroupCount::Direct(groups) => {
                encoder.dispatchThreadgroups_threadsPerThreadgroup(Self::size(*groups), Self::size(workgroup));
            }
            // SAFETY: the frontend checked that three numbers fit.
            GroupCount::Indirect(memory, offset) => unsafe {
                encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    Self::memory(memory)?,
                    *offset as usize,
                    Self::size(workgroup),
                );
            },
        }
        Ok(())
    }

    /// Whether the device may compile kernels of Mibri's own.
    fn has_tools(&self) -> bool {
        self.context.supply.engines().jit
    }

    /// Whether so few bytes come right after kernels.
    fn suits_kernels(&self, size: u64) -> bool {
        matches!(self.current, Current::Compute(..)) && (1..=Self::SMALL).contains(&size)
    }

    /// Starts the kernel that is set so many times.
    fn threads(encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>, count: u64) {
        let threads = MTLSize { width: count as usize, height: 1, depth: 1 };
        encoder.dispatchThreads_threadsPerThreadgroup(threads, Self::size([256, 1, 1]));
    }

    fn fill(&mut self, memory: &Arc<dyn Allocation>, offset: u64, size: u64, value: u32) -> Result<()> {
        let buffer = Self::memory(memory)?;
        let byte = value as u8;
        if value == u32::from_ne_bytes([byte; 4]) && !(self.has_tools() && self.suits_kernels(size)) {
            self.blit()?.fillBuffer_range_value(buffer, NSRange::new(offset as usize, size as usize), byte);
            return Ok(());
        }
        let pipeline = &self.context.tools()?.fill;
        let encoder = self.compute(pipeline)?;
        // SAFETY: the value is copied.
        unsafe { encoder.setBytes_length_atIndex(NonNull::from(&value).cast(), 4, 3) };
        // The shader counts with 32 bits.
        for start in (0..size.div_ceil(Self::FILLED)).map(|part| part * Self::FILLED) {
            // SAFETY: the range was checked by the frontend.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), (offset + start) as usize, 0) };
            Self::threads(&encoder, (size - start).min(Self::FILLED) / 4);
        }
        Ok(())
    }

    fn render(&mut self, pass: &RenderPass) -> Result<()> {
        self.end();
        let descriptor = MTLRenderPassDescriptor::new();
        for (index, color) in pass.colors.iter().enumerate() {
            // SAFETY: a pass has at most four colours.
            let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(index) };
            attachment.setTexture(Some(Self::texture(&color.texture)?));
            attachment.setLevel(color.level as usize);
            attachment.setSlice(color.layer as usize);
            match color.load {
                Load::Clear([red, green, blue, alpha]) => {
                    let [red, green, blue, alpha] = [red, green, blue, alpha].map(f64::from);
                    attachment.setLoadAction(MTLLoadAction::Clear);
                    attachment.setClearColor(MTLClearColor { red, green, blue, alpha });
                }
                Load::Keep => attachment.setLoadAction(MTLLoadAction::Load),
            }
            if let Some(texture) = &color.resolve {
                attachment.setResolveTexture(Some(Self::texture(texture)?));
            }
            attachment.setStoreAction(match (color.store, &color.resolve) {
                (Store::Keep, None) => MTLStoreAction::Store,
                (Store::Keep, Some(_)) => MTLStoreAction::StoreAndMultisampleResolve,
                (Store::Discard, None) => MTLStoreAction::DontCare,
                (Store::Discard, Some(_)) => MTLStoreAction::MultisampleResolve,
            });
        }
        if let Some((texture, load)) = &pass.depth {
            let attachment = descriptor.depthAttachment();
            attachment.setTexture(Some(Self::texture(texture)?));
            attachment.setStoreAction(match pass.depth_store {
                Store::Keep => MTLStoreAction::Store,
                Store::Discard => MTLStoreAction::DontCare,
            });
            match load {
                Load::Clear(depth) => {
                    attachment.setLoadAction(MTLLoadAction::Clear);
                    attachment.setClearDepth(*depth as f64);
                }
                Load::Keep => attachment.setLoadAction(MTLLoadAction::Load),
            }
        }
        let encoder = self.buffer.renderCommandEncoderWithDescriptor(&descriptor);
        let encoder = encoder.ok_or_else(|| Context::failed("no encoder could be made"))?;
        let result = self.draws(&encoder, pass);
        encoder.endEncoding();
        result
    }

    fn draws(&self, encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>, pass: &RenderPass) -> Result<()> {
        let stages = MTLRenderStages::Vertex | MTLRenderStages::Fragment;
        let targets = pass.colors.iter().flat_map(|c| std::iter::once(&c.texture).chain(&c.resolve));
        let targets: Vec<_> = targets.chain(pass.depth.as_ref().map(|(texture, _)| texture)).collect();
        for (resource, access) in &pass.resources {
            if matches!(resource, Resource::Texture(texture) if targets.iter().any(|t| t.is(texture))) {
                continue;
            }
            if let Some(resource) = Self::resource(resource)? {
                encoder.useResource_usage_stages(resource, Self::usage(*access), stages);
            }
        }
        for (index, table) in [(1, &self.context.textures), (2, &self.context.samplers)] {
            // SAFETY: the indices are the ones shaders use.
            unsafe {
                encoder.setVertexBuffer_offset_atIndex(Some(&*table.buffer), 0, index);
                encoder.setFragmentBuffer_offset_atIndex(Some(&*table.buffer), 0, index);
            }
        }
        encoder.setFrontFacingWinding(MTLWinding::CounterClockwise);
        let (mut last, mut area, mut cull) = (None, None, Cull::None);
        for draw in &pass.draws {
            let Some(MetalProgram::Render { pipeline, depth, state }) =
                draw.program.as_any().downcast_ref::<MetalProgram>()
            else {
                return Err(Context::failed("not a render program of this backend"));
            };
            // What stays the same is not said again: that takes as long as the
            // draw itself.
            if !last.replace(&draw.program).is_some_and(|last| Arc::ptr_eq(last, &draw.program)) {
                encoder.setRenderPipelineState(pipeline);
                encoder.setDepthStencilState(Some(depth));
                if std::mem::replace(&mut cull, state.draw.cull) != state.draw.cull {
                    encoder.setCullMode(match state.draw.cull {
                        Cull::None => MTLCullMode::None,
                        Cull::Clockwise => MTLCullMode::Back,
                        Cull::CounterClockwise => MTLCullMode::Front,
                    });
                }
            }
            if area.replace(draw.scissor) != Some(draw.scissor) {
                let [x, y, width, height] = draw.scissor.map(|v| v as usize);
                encoder.setScissorRect(MTLScissorRect { x, y, width, height });
            }
            // SAFETY: Metal copies the arguments; the index is the one
            // shaders use.
            unsafe {
                self.give_arguments(
                    &draw.vertex_arguments,
                    |bytes, length| encoder.setVertexBytes_length_atIndex(bytes, length, 0),
                    |buffer| encoder.setVertexBuffer_offset_atIndex(Some(buffer), 0, 0),
                )?;
                self.give_arguments(
                    &draw.fragment_arguments,
                    |bytes, length| encoder.setFragmentBytes_length_atIndex(bytes, length, 0),
                    |buffer| encoder.setFragmentBuffer_offset_atIndex(Some(buffer), 0, 0),
                )?;
            }
            let topology = match state.draw.topology {
                Topology::Triangles => MTLPrimitiveType::Triangle,
                Topology::TriangleStrip => MTLPrimitiveType::TriangleStrip,
            };
            let instances = draw.instances.len();
            // SAFETY: vertices are fetched by the shader, which checks its
            // indices; the index buffer has `count` numbers.
            unsafe {
                match &draw.vertices {
                    Vertices::Range(range) => {
                        encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                            topology,
                            range.start as usize,
                            range.len(),
                            instances,
                            draw.instances.start as usize,
                        );
                    }
                    Vertices::Indexed { memory, offset, count } => {
                        encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                            topology,
                            *count as usize,
                            MTLIndexType::UInt32,
                            Self::memory(memory)?,
                            *offset as usize,
                            instances,
                            0,
                            draw.instances.start as usize,
                        );
                    }
                    Vertices::Indirect { memory, offset, draws } => {
                        let memory = Self::memory(memory)?;
                        for number in 0..*draws as usize {
                            encoder.drawPrimitives_indirectBuffer_indirectBufferOffset(
                                topology,
                                memory,
                                *offset as usize + number * size_of::<DrawArguments>(),
                            );
                        }
                    }
                    Vertices::IndexedIndirect { indices, memory, offset, draws } => {
                        let (memory, numbers) = (Self::memory(memory)?, Self::memory(&indices.0)?);
                        for number in 0..*draws as usize {
                            encoder.drawIndexedPrimitives_indexType_indexBuffer_indexBufferOffset_indirectBuffer_indirectBufferOffset(
                                topology,
                                MTLIndexType::UInt32,
                                numbers,
                                indices.1 as usize,
                                memory,
                                *offset as usize + number * size_of::<IndexedDrawArguments>(),
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
