//! Render passes.

use super::{Encoder, ImageUse, Transition};
use crate::backend::vulkan::context::Context;
use crate::backend::vulkan::program::VulkanProgram;
use crate::backend::{ColorAttachment, RenderPass, Vertices};
use crate::error::{Error, Result};
use crate::render::{DrawArguments, IndexedDrawArguments, Load, Store};
use crate::texture::TextureMemory;
use ash::vk;
use std::ops::Range;

/// The textures that a pass draws to.
struct Attachments<'a> {
    colors: Vec<vk::RenderingAttachmentInfo<'static>>,
    depth: Option<vk::RenderingAttachmentInfo<'static>>,
    /// What makes them ready for the pass.
    transitions: Vec<Transition<'a>>,
}

impl<'a> Attachments<'a> {
    fn of(pass: &'a RenderPass) -> Result<Self> {
        let colors = Vec::with_capacity(pass.colors.len());
        let mut attachments = Self { colors, depth: None, transitions: Vec::new() };
        for color in &pass.colors {
            attachments.add_color(color)?;
        }
        if let Some((texture, load)) = &pass.depth {
            attachments.add_depth(texture, load, pass.depth_store)?;
        }
        Ok(attachments)
    }

    fn add_color(&mut self, color: &'a ColorAttachment) -> Result<()> {
        let (view, layout) = self.target(&color.texture, color.level, color.layer, ImageUse::COLOR)?;
        let mut info = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(layout)
            .store_op(Self::store(color.store));
        info = Self::load(info, &color.load, |float32| vk::ClearValue { color: vk::ClearColorValue { float32 } });
        if let Some(resolve) = &color.resolve {
            let (view, layout) = self.target(resolve, 0, 0, ImageUse::COLOR)?;
            info =
                info.resolve_mode(vk::ResolveModeFlags::AVERAGE).resolve_image_view(view).resolve_image_layout(layout);
        }
        self.colors.push(info);
        Ok(())
    }

    fn add_depth(&mut self, texture: &'a TextureMemory, load: &Load<f32>, store: Store) -> Result<()> {
        let (view, layout) = self.target(texture, 0, 0, ImageUse::DEPTH)?;
        let info =
            vk::RenderingAttachmentInfo::default().image_view(view).image_layout(layout).store_op(Self::store(store));
        self.depth = Some(Self::load(info, load, |depth| vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue { depth, stencil: 0 },
        }));
        Ok(())
    }

    /// Notes that a level and layer of a texture is drawn to, and gives its view and layout.
    fn target(
        &mut self,
        texture: &'a TextureMemory,
        level: u32,
        layer: u32,
        usage: ImageUse,
    ) -> Result<(vk::ImageView, vk::ImageLayout)> {
        let texture = Encoder::texture(texture)?;
        let usage = usage.of(texture);
        self.transitions.push(Transition::start(texture, texture.part(level, layer), usage));
        Ok((texture.target(level, layer)?, usage.layout))
    }

    fn load<T: Copy>(
        info: vk::RenderingAttachmentInfo<'static>,
        load: &Load<T>,
        clear: impl Fn(T) -> vk::ClearValue,
    ) -> vk::RenderingAttachmentInfo<'static> {
        match load {
            Load::Clear(value) => info.load_op(vk::AttachmentLoadOp::CLEAR).clear_value(clear(*value)),
            Load::Keep => info.load_op(vk::AttachmentLoadOp::LOAD),
        }
    }

    fn store(store: Store) -> vk::AttachmentStoreOp {
        match store {
            Store::Keep => vk::AttachmentStoreOp::STORE,
            Store::Discard => vk::AttachmentStoreOp::DONT_CARE,
        }
    }
}

impl Encoder<'_> {
    pub(super) fn render(&mut self, pass: &RenderPass) -> Result<()> {
        if !self.context.families.is_general(self.family) {
            return Err(Error::Invalid("only general queues can draw".to_owned()));
        }
        let attachments = Attachments::of(pass)?;
        self.transition(attachments.transitions.iter().copied());
        let [width, height] = pass.size;
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width, height } };
        let mut info =
            vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&attachments.colors);
        if let Some(depth) = &attachments.depth {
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
        self.transition(attachments.transitions.iter().map(|transition| transition.reversed()));
        result
    }

    fn draws(&mut self, pass: &RenderPass) -> Result<()> {
        self.bind(vk::PipelineBindPoint::GRAPHICS);
        let buffer = self.recorder.buffer;
        let (mut bound, mut area) = (vk::Pipeline::null(), None);
        for draw in &pass.draws {
            let Some(program) = draw.program.as_any().downcast_ref::<VulkanProgram>() else {
                return Err(Context::failed("a program of another backend"));
            };
            let vertex = self.recorder.store_arguments(&draw.vertex_arguments)?;
            let fragment = self.recorder.store_arguments(&draw.fragment_arguments)?;
            self.push(bytemuck::cast_slice(&[vertex, fragment]));
            if bound != program.pipeline {
                bound = program.pipeline;
                // SAFETY: the pipeline is alive: the commands keep it.
                unsafe { self.device().cmd_bind_pipeline(buffer, vk::PipelineBindPoint::GRAPHICS, bound) };
            }
            if area.replace(draw.scissor) != Some(draw.scissor) {
                let [x, y, width, height] = draw.scissor;
                let offset = vk::Offset2D { x: x as i32, y: y as i32 };
                let scissor = vk::Rect2D { offset, extent: vk::Extent2D { width, height } };
                // SAFETY: the frontend checked that it lies in the target.
                unsafe { self.device().cmd_set_scissor(buffer, 0, &[scissor]) };
            }
            self.vertices(&draw.vertices, &draw.instances)?;
        }
        Ok(())
    }

    /// Draws with the pipeline and arguments that are bound.
    fn vertices(&mut self, vertices: &Vertices, instances: &Range<u32>) -> Result<()> {
        let (device, buffer) = (self.device(), self.recorder.buffer);
        let (first, instances) = (instances.start, instances.len() as u32);
        // SAFETY: vertices are fetched by the shader, which checks its
        // indices; the index buffer has `count` numbers.
        unsafe {
            match vertices {
                Vertices::Range(range) => {
                    device.cmd_draw(buffer, range.len() as u32, instances, range.start, first);
                }
                Vertices::Indexed { memory, offset, count } => {
                    let indices = Self::memory(memory)?;
                    device.cmd_bind_index_buffer(buffer, indices, *offset, vk::IndexType::UINT32);
                    device.cmd_draw_indexed(buffer, *count, instances, 0, 0, first);
                }
                Vertices::Indirect { memory, offset, draws } => {
                    let (memory, stride) = (Self::memory(memory)?, size_of::<DrawArguments>() as u32);
                    self.in_groups(*offset, stride, *draws, |offset, count| {
                        device.cmd_draw_indirect(buffer, memory, offset, count, stride);
                    });
                }
                Vertices::IndexedIndirect { indices, memory, offset, draws } => {
                    let (memory, stride) = (Self::memory(memory)?, size_of::<IndexedDrawArguments>() as u32);
                    let numbers = Self::memory(&indices.0)?;
                    device.cmd_bind_index_buffer(buffer, numbers, indices.1, vk::IndexType::UINT32);
                    self.in_groups(*offset, stride, *draws, |offset, count| {
                        device.cmd_draw_indexed_indirect(buffer, memory, offset, count, stride);
                    });
                }
            }
        }
        Ok(())
    }

    /// Calls `draw` with the offset and the number of as many indirect draws as
    /// one command does, until all are done.
    fn in_groups(&self, offset: u64, stride: u32, draws: u32, draw: impl Fn(u64, u32)) {
        let most = self.context.abilities.draws_at_once;
        for first in (0..draws).step_by(most as usize) {
            draw(offset + first as u64 * stride as u64, most.min(draws - first));
        }
    }
}
