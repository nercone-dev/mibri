//! Turns commands into those of a command buffer.
//!
//! Metal has an encoder for each kind of work: kernels, copies, and passes. Only one can be open at
//! a time, and to change between them costs time, so the [`Encoder`] leaves the last one open for as long
//! as the next command can use it.

mod render;
mod transfer;

use super::Object;
use super::context::Context;
use super::memory::MetalAllocation;
use super::program::MetalProgram;
use super::texture::MetalTexture;
use crate::backend::{Allocation, Command, GroupCount, Resource, SamplerStorage, TextureMemory, TextureStorage};
use crate::error::{Error, Result};
use crate::ir::Access;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::collections::HashSet;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

/// Records commands into a command buffer.
pub(super) struct Encoder<'a> {
    context: &'a Context,
    buffer: &'a ProtocolObject<dyn MTLCommandBuffer>,
    open: OpenEncoder,
}

/// The encoder of Metal's that is open. (Those of passes are never left open.)
enum OpenEncoder {
    None,
    Compute(ComputeEncoder),
    Blit(Object<dyn MTLBlitCommandEncoder>),
}

/// An encoder for kernels, and what it knows already.
struct ComputeEncoder {
    encoder: Object<dyn MTLComputeCommandEncoder>,
    pipeline: Object<dyn MTLComputePipelineState>,
    /// Addresses of the resources it was told of, and whether they are written to.
    resources: HashSet<(usize, bool)>,
}

impl<'a> Encoder<'a> {
    /// Bytes of arguments that Metal copies into the command buffer itself.
    const INLINE: usize = 4096;

    pub(super) fn new(context: &'a Context, buffer: &'a ProtocolObject<dyn MTLCommandBuffer>) -> Self {
        Self { context, buffer, open: OpenEncoder::None }
    }

    pub(super) fn encode(&mut self, command: &Command) -> Result<()> {
        match command {
            Command::Barrier => {
                // (Within a blit or render encoder Metal keeps the order itself.)
                if let OpenEncoder::Compute(compute) = &self.open {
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
            Command::Copy { from, to, size } => self.copy(from, to, *size),
            Command::Fill { memory, offset, size, value } => self.fill(memory, *offset, *size, *value),
            Command::CopyToTexture { from, texture, region } => self.copy_to_texture(from, texture, region),
            Command::CopyFromTexture { texture, region, to } => self.copy_from_texture(texture, region, to),
            Command::Render(pass) => self.render(pass),
        }
    }

    /// Closes the encoder that is open. This has to come before the command buffer is committed.
    pub(super) fn end(&mut self) {
        match std::mem::replace(&mut self.open, OpenEncoder::None) {
            OpenEncoder::None => {}
            OpenEncoder::Compute(compute) => compute.encoder.endEncoding(),
            OpenEncoder::Blit(encoder) => encoder.endEncoding(),
        }
    }

    /// The encoder for Metal's own copies.
    fn blit(&mut self) -> Result<Object<dyn MTLBlitCommandEncoder>> {
        if let OpenEncoder::Blit(encoder) = &self.open {
            return Ok(encoder.clone());
        }
        self.end();
        let encoder = self.buffer.blitCommandEncoder().ok_or_else(|| Context::failed("no encoder could be made"))?;
        self.open = OpenEncoder::Blit(encoder.clone());
        Ok(encoder)
    }

    /// The encoder for kernels, with this one set.
    fn compute(
        &mut self,
        pipeline: &Object<dyn MTLComputePipelineState>,
    ) -> Result<Object<dyn MTLComputeCommandEncoder>> {
        if let OpenEncoder::Compute(compute) = &mut self.open {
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
        self.open = OpenEncoder::Compute(ComputeEncoder {
            encoder: encoder.clone(),
            pipeline: pipeline.clone(),
            resources: HashSet::new(),
        });
        Ok(encoder)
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
        if let OpenEncoder::Compute(compute) = &mut self.open {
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

    /// The Metal object behind a resource; samplers need no mention.
    fn resource(resource: &Resource) -> Result<Option<&ProtocolObject<dyn MTLResource>>> {
        match resource {
            Resource::Memory { memory, .. } | Resource::Sampler(SamplerStorage::Memory(memory)) => {
                Ok(Some(Self::memory(memory)?.as_ref()))
            }
            Resource::Texture(texture) => Ok(Some(Self::texture(texture)?.as_ref())),
            Resource::Sampler(SamplerStorage::Object(_)) => Ok(None),
        }
    }

    fn memory(memory: &Arc<dyn Allocation>) -> Result<&ProtocolObject<dyn MTLBuffer>> {
        let memory = memory.as_any().downcast_ref::<MetalAllocation>();
        memory.map(|m| &*m.buffer).ok_or_else(|| Context::failed("memory of another backend"))
    }

    fn texture(texture: &TextureMemory) -> Result<&ProtocolObject<dyn MTLTexture>> {
        let object = match &texture.storage {
            TextureStorage::Object(object) => object.as_any().downcast_ref::<MetalTexture>(),
            TextureStorage::Memory { .. } => None,
        };
        object.map(|t| &*t.texture).ok_or_else(|| Context::failed("a texture of another backend"))
    }

    fn usage(access: Access) -> MTLResourceUsage {
        match access {
            Access::Read => MTLResourceUsage::Read,
            Access::ReadWrite => MTLResourceUsage::Read | MTLResourceUsage::Write,
        }
    }

    const fn size([width, height, depth]: [u32; 3]) -> MTLSize {
        MTLSize { width: width as usize, height: height as usize, depth: depth as usize }
    }
}
