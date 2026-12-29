//! Render passes, and the draws in them.

use super::Encoder;
use crate::backend::metal::context::Context;
use crate::backend::metal::program::MetalProgram;
use crate::backend::{ColorAttachment, Draw, PipelineState, Program, RenderPass, Resource, Vertices};
use crate::error::Result;
use crate::render::{Cull, DrawArguments, IndexedDrawArguments, Load, Store, Topology};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::sync::Arc;

type RenderEncoder = ProtocolObject<dyn MTLRenderCommandEncoder>;

/// What the encoder of a pass was told last. What stays the same is not said again: that
/// takes as long as the draw itself.
struct Settings<'a> {
    program: Option<&'a Arc<dyn Program>>,
    scissor: Option<[u32; 4]>,
    cull: Cull,
}

impl Encoder<'_> {
    pub(super) fn render(&mut self, pass: &RenderPass) -> Result<()> {
        self.end();
        let descriptor = Self::pass_descriptor(pass)?;
        let encoder = self.buffer.renderCommandEncoderWithDescriptor(&descriptor);
        let encoder = encoder.ok_or_else(|| Context::failed("no encoder could be made"))?;
        let result = self.draws(&encoder, pass);
        encoder.endEncoding();
        result
    }

    /// The targets of a pass, and what becomes of them.
    fn pass_descriptor(pass: &RenderPass) -> Result<Retained<MTLRenderPassDescriptor>> {
        let descriptor = MTLRenderPassDescriptor::new();
        for (index, color) in pass.colors.iter().enumerate() {
            // SAFETY: a pass has at most four colours.
            let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(index) };
            Self::describe_color(&attachment, color)?;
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
        Ok(descriptor)
    }

    fn describe_color(attachment: &MTLRenderPassColorAttachmentDescriptor, color: &ColorAttachment) -> Result<()> {
        attachment.setTexture(Some(Self::texture(&color.texture)?));
        attachment.setLevel(color.level as usize);
        attachment.setSlice(color.layer as usize);
        match color.load {
            Load::Clear(clear) => {
                let [red, green, blue, alpha] = clear.map(f64::from);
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
        Ok(())
    }

    fn draws(&self, encoder: &RenderEncoder, pass: &RenderPass) -> Result<()> {
        Self::use_resources(encoder, pass)?;
        for (index, table) in [(1, &self.context.textures), (2, &self.context.samplers)] {
            // SAFETY: the indices are the ones shaders use.
            unsafe {
                encoder.setVertexBuffer_offset_atIndex(Some(&*table.buffer), 0, index);
                encoder.setFragmentBuffer_offset_atIndex(Some(&*table.buffer), 0, index);
            }
        }
        encoder.setFrontFacingWinding(MTLWinding::CounterClockwise);
        let mut settings = Settings { program: None, scissor: None, cull: Cull::None };
        for draw in &pass.draws {
            let state = settings.change(encoder, draw)?;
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
            Self::draw(encoder, draw, state)?;
        }
        Ok(())
    }

    /// Names what the shaders reach, except for the targets, which the pass names already.
    fn use_resources(encoder: &RenderEncoder, pass: &RenderPass) -> Result<()> {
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
        Ok(())
    }

    fn draw(encoder: &RenderEncoder, draw: &Draw, state: &PipelineState) -> Result<()> {
        let topology = match state.draw.topology {
            Topology::Triangles => MTLPrimitiveType::Triangle,
            Topology::TriangleStrip => MTLPrimitiveType::TriangleStrip,
        };
        let (instances, first_instance) = (draw.instances.len(), draw.instances.start as usize);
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
                        first_instance,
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
                        first_instance,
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
        Ok(())
    }
}

impl<'a> Settings<'a> {
    /// Says what is different for this draw, and gives the state its shaders were compiled with.
    fn change(&mut self, encoder: &RenderEncoder, draw: &'a Draw) -> Result<&'a PipelineState> {
        let Some(MetalProgram::Render { pipeline, depth, state }) =
            draw.program.as_any().downcast_ref::<MetalProgram>()
        else {
            return Err(Context::failed("not a render program of this backend"));
        };
        if !self.program.replace(&draw.program).is_some_and(|last| Arc::ptr_eq(last, &draw.program)) {
            encoder.setRenderPipelineState(pipeline);
            encoder.setDepthStencilState(Some(depth));
            if std::mem::replace(&mut self.cull, state.draw.cull) != state.draw.cull {
                encoder.setCullMode(match state.draw.cull {
                    Cull::None => MTLCullMode::None,
                    Cull::Clockwise => MTLCullMode::Back,
                    Cull::CounterClockwise => MTLCullMode::Front,
                });
            }
        }
        if self.scissor.replace(draw.scissor) != Some(draw.scissor) {
            let [x, y, width, height] = draw.scissor.map(|v| v as usize);
            encoder.setScissorRect(MTLScissorRect { x, y, width, height });
        }
        Ok(state)
    }
}
