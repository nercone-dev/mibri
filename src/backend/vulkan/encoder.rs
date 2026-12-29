//! Turns commands into those of a command buffer.

mod recorder;
mod render;
mod transition;

pub(super) use recorder::Recorder;
pub(super) use transition::{ImageUse, Transition};

use super::context::Context;
use super::memory::VulkanAllocation;
use super::program::VulkanProgram;
use super::texture::VulkanTexture;
use crate::backend::{Allocation, Command, GroupCount};
use crate::error::{Error, Result};
use crate::texture::{TextureDescriptor, TextureKind, TextureMemory, TextureRegion, TextureStorage};
use ash::vk;
use std::sync::Arc;

/// Records commands for the queues of a family.
pub(super) struct Encoder<'a> {
    context: &'a Context,
    family: u32,
    recorder: &'a mut Recorder,
    /// Where the descriptors are bound.
    bound: Option<vk::PipelineBindPoint>,
    /// The kernel that runs next, unless another one is asked for: a large dispatch is
    /// many small ones.
    pipeline: vk::Pipeline,
}

impl<'a> Encoder<'a> {
    pub(super) fn new(context: &'a Context, family: u32, recorder: &'a mut Recorder) -> Self {
        Self { context, family, recorder, bound: None, pipeline: vk::Pipeline::null() }
    }

    pub(super) fn encode(&mut self, command: &Command) -> Result<()> {
        let buffer = self.recorder.buffer;
        match command {
            Command::Barrier => {
                self.barrier();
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
            Command::CopyToTexture { from, texture, region } => self.copy_texels(from, texture, region, true),
            Command::CopyFromTexture { texture, region, to } => self.copy_texels(to, texture, region, false),
            Command::Render(pass) => self.render(pass),
        }
    }

    fn dispatch(&mut self, program: &VulkanProgram, arguments: &[u8], groups: &GroupCount) -> Result<()> {
        if !self.context.families.computes(self.family) {
            return Err(Error::Invalid("copy queues cannot run kernels".to_owned()));
        }
        self.bind(vk::PipelineBindPoint::COMPUTE);
        let buffer = self.recorder.buffer;
        if arguments.len() <= self.context.abilities.options.push_constants as usize {
            self.push(arguments);
        } else {
            let address = self.recorder.store_arguments(arguments)?;
            self.push(&address.to_ne_bytes());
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

    /// Binds the descriptors for kernels or for drawing, once.
    fn bind(&mut self, point: vk::PipelineBindPoint) {
        if self.bound != Some(point) {
            self.bound = Some(point);
            let (buffer, layout, sets) = (self.recorder.buffer, self.context.layout, [self.context.descriptors.set]);
            // SAFETY: set and layout live as long as the context.
            unsafe { self.device().cmd_bind_descriptor_sets(buffer, point, layout, 0, &sets, &[]) };
        }
    }

    /// Sets the first bytes of the push constants.
    fn push(&mut self, bytes: &[u8]) {
        let (buffer, layout) = (self.recorder.buffer, self.context.layout);
        // SAFETY: callers push no more than the layout has room for.
        unsafe { self.device().cmd_push_constants(buffer, layout, Context::STAGES, 0, bytes) };
    }

    /// Copies a region between a texture and memory, where it is packed at an offset.
    fn copy_texels(
        &mut self,
        (memory, offset): &(Arc<dyn Allocation>, u64),
        texture: &TextureMemory,
        region: &TextureRegion,
        is_to_texture: bool,
    ) -> Result<()> {
        self.check_region(&texture.descriptor, region)?;
        let is_volume = texture.descriptor.kind == TextureKind::D3;
        let (texture, memory) = (Self::texture(texture)?, Self::memory(memory)?);
        let ([x, y, z], [width, height, depth]) = (region.origin, region.size);
        let (layer, layers, z, depth) = if is_volume { (0, 1, z, depth) } else { (z, depth, 0, 1) };
        // Another queue may use other levels and layers.
        let range = vk::ImageSubresourceRange { layer_count: layers, ..texture.part(region.level, layer) };
        let copies = [vk::BufferImageCopy::default()
            .buffer_offset(*offset)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: range.aspect_mask,
                mip_level: range.base_mip_level,
                base_array_layer: range.base_array_layer,
                layer_count: range.layer_count,
            })
            .image_offset(vk::Offset3D { x: x as i32, y: y as i32, z: z as i32 })
            .image_extent(vk::Extent3D { width, height, depth })];
        let usage = if is_to_texture { ImageUse::COPY_TO } else { ImageUse::COPY_FROM }.of(texture);
        // Textures whose layout fits everything stay as they are.
        let transition = (usage.layout != texture.layout).then(|| Transition::start(texture, range, usage));
        if let Some(transition) = transition {
            self.transition([transition]);
        }
        let (device, buffer) = (self.device(), self.recorder.buffer);
        // SAFETY: the frontend checked the size of the buffer.
        unsafe {
            if is_to_texture {
                device.cmd_copy_buffer_to_image(buffer, memory, texture.image, usage.layout, &copies);
            } else {
                device.cmd_copy_image_to_buffer(buffer, texture.image, usage.layout, memory, &copies);
            }
        }
        if let Some(transition) = transition {
            self.transition([transition.reversed()]);
        }
        Ok(())
    }

    /// Whether this queue can copy a region.
    fn check_region(&self, texture: &TextureDescriptor, region: &TextureRegion) -> Result<()> {
        if texture.format.is_depth() && !self.context.families.is_general(self.family) {
            return Err(Error::Invalid("depth textures are copied on general queues only".to_owned()));
        }
        // Some queues that only copy know nothing but whole levels, or blocks.
        if *region != texture.level(region.level) && !self.context.families.copies_texels(self.family) {
            return Err(Error::Invalid("parts of a texture are not copied by this copy queue".to_owned()));
        }
        Ok(())
    }

    /// Fills an image that is there to be copied to with zeros.
    pub(super) fn clear(&mut self, texture: &VulkanTexture) {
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

    /// Lets all later commands see what all earlier ones wrote.
    pub(super) fn barrier(&mut self) {
        let access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        self.barrier_before(vk::PipelineStageFlags2::ALL_COMMANDS, access);
    }

    /// Lets the host see what all earlier commands wrote.
    pub(super) fn barrier_for_host(&mut self) {
        self.barrier_before(vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ);
    }

    fn barrier_before(&mut self, stages: vk::PipelineStageFlags2, access: vk::AccessFlags2) {
        let barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(stages)
            .dst_access_mask(access)];
        let info = vk::DependencyInfo::default().memory_barriers(&barriers);
        // SAFETY: the command buffer is being recorded, outside of a pass.
        unsafe { self.device().cmd_pipeline_barrier2(self.recorder.buffer, &info) };
    }

    /// Changes what parts of images are used for.
    pub(super) fn transition<'t>(&mut self, transitions: impl IntoIterator<Item = Transition<'t>>) {
        let barriers: Vec<_> = transitions.into_iter().map(Transition::barrier).collect();
        let info = vk::DependencyInfo::default().image_memory_barriers(&barriers);
        // SAFETY: the command buffer is being recorded, outside of a pass.
        unsafe { self.device().cmd_pipeline_barrier2(self.recorder.buffer, &info) };
    }

    fn device(&self) -> &ash::Device {
        &self.context.device
    }

    fn memory(memory: &Arc<dyn Allocation>) -> Result<vk::Buffer> {
        let memory = memory.as_any().downcast_ref::<VulkanAllocation>();
        memory.map(|m| m.buffer).ok_or_else(|| Context::failed("memory of another backend"))
    }

    fn texture(texture: &TextureMemory) -> Result<&VulkanTexture> {
        let object = match &texture.storage {
            TextureStorage::Object(object) => object.as_any().downcast_ref::<VulkanTexture>(),
            TextureStorage::Memory { .. } => None,
        };
        let object = object.ok_or_else(|| Context::failed("a texture of another backend"))?;
        object.check()?;
        Ok(object)
    }
}
