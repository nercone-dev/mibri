//! Pipelines.

use super::context::Context;
use super::texture::VulkanTexture;
use crate::backend::{PipelineState, Program};
use crate::compile::spirv::SPIRVWriter;
use crate::device::BackendKind;
use crate::error::{Error, Result};
use crate::ir::Kernel;
use crate::render::{Blend, BlendFactor, Cull, DepthCompare, Topology};
use ash::vk;
use std::any::Any;
use std::sync::Arc;

pub(super) struct VulkanProgram {
    context: Arc<Context>,
    pub(super) pipeline: vk::Pipeline,
}

impl VulkanProgram {
    /// The pipeline of a kernel.
    pub(super) fn compute(context: &Arc<Context>, kernel: &Kernel) -> Result<Self> {
        let abilities = &context.abilities;
        let refuse = |message: String| {
            Err(Error::Compile { backend: BackendKind::Vulkan, kernel: kernel.name.clone(), message })
        };
        let lanes = abilities.info.subgroup_size;
        let full = SPIRVWriter::has_full_subgroups(kernel, lanes);
        let invocations = kernel.workgroup.iter().product();
        let most = abilities.max_workgroup;
        if !full && kernel.workgroup.iter().zip(most).any(|(size, most)| *size > most) {
            return refuse(format!("a workgroup of {:?}; the device allows {most:?}", kernel.workgroup));
        }
        let collective = SPIRVWriter::uses_subgroups(kernel);
        if collective && !abilities.allows_subgroups(invocations) {
            return refuse(format!("a workgroup of {invocations} has too many subgroups"));
        }
        let module = Module::new(context, kernel)?;
        let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(lanes);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module.module)
            .name(c"main");
        if full {
            stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }
        if collective && abilities.fixes_subgroups {
            stage = stage.push_next(&mut size);
        }
        let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(context.layout);
        // SAFETY: the structures live until after the call.
        let pipelines = unsafe { context.device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
        match pipelines {
            Ok(pipelines) => Ok(Self { context: context.clone(), pipeline: pipelines[0] }),
            Err((_, error)) => Err(Self::refused(&kernel.name, error)),
        }
    }

    /// The pipeline of a pair of shaders.
    pub(super) fn render(
        context: &Arc<Context>,
        vertex: &Kernel,
        fragment: &Kernel,
        state: &PipelineState,
    ) -> Result<Self> {
        let modules = [Module::new(context, vertex)?, Module::new(context, fragment)?];
        let stages = [(vk::ShaderStageFlags::VERTEX, &modules[0]), (vk::ShaderStageFlags::FRAGMENT, &modules[1])].map(
            |(stage, module)| {
                vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module.module).name(c"main")
            },
        );
        Self::check_blending(context, state)?;
        // Kernels fetch the vertices themselves.
        let input = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly =
            vk::PipelineInputAssemblyStateCreateInfo::default().topology(Self::topology(state.draw.topology));
        let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .cull_mode(Self::cull(state.draw.cull))
            .line_width(1.0);
        let samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::from_raw(state.samples));
        let mut depth = vk::PipelineDepthStencilStateCreateInfo::default();
        if let Some(test) = state.draw.depth {
            depth = depth
                .depth_test_enable(true)
                .depth_write_enable(test.write)
                .depth_compare_op(Self::compare(test.compare));
        }
        let blends = vec![Self::blend(state.draw.blend); state.colors.len()];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let formats: Vec<_> = state.colors.iter().map(|format| VulkanTexture::format_of(*format)).collect();
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&formats)
            .depth_attachment_format(state.depth.map_or(vk::Format::UNDEFINED, VulkanTexture::format_of));
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(context.layout)
            .push_next(&mut rendering);
        // SAFETY: the structures live until after the call.
        match unsafe { context.device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) } {
            Ok(pipelines) => Ok(Self { context: context.clone(), pipeline: pipelines[0] }),
            Err((_, error)) => Err(Self::refused(&format!("{} and {}", vertex.name, fragment.name), error)),
        }
    }

    /// Whether the device can blend in textures of these formats.
    fn check_blending(context: &Context, state: &PipelineState) -> Result<()> {
        if state.draw.blend == Blend::Replace {
            return Ok(());
        }
        for format in &state.colors {
            // SAFETY: the device is one of the instance.
            let known = unsafe {
                let functions = &context.instance.instance;
                functions.get_physical_device_format_properties(context.physical, VulkanTexture::format_of(*format))
            };
            if !known.optimal_tiling_features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND) {
                return Err(Error::Unavailable(format!("{} cannot blend {format:?}", context.abilities.info.name)));
            }
        }
        Ok(())
    }

    fn topology(topology: Topology) -> vk::PrimitiveTopology {
        match topology {
            Topology::Triangles => vk::PrimitiveTopology::TRIANGLE_LIST,
            Topology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
        }
    }

    fn cull(cull: Cull) -> vk::CullModeFlags {
        match cull {
            Cull::None => vk::CullModeFlags::NONE,
            Cull::Clockwise => vk::CullModeFlags::BACK,
            Cull::CounterClockwise => vk::CullModeFlags::FRONT,
        }
    }

    fn compare(compare: DepthCompare) -> vk::CompareOp {
        match compare {
            DepthCompare::Always => vk::CompareOp::ALWAYS,
            DepthCompare::Less => vk::CompareOp::LESS,
            DepthCompare::LessOrEqual => vk::CompareOp::LESS_OR_EQUAL,
            DepthCompare::Equal => vk::CompareOp::EQUAL,
            DepthCompare::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
            DepthCompare::Greater => vk::CompareOp::GREATER,
        }
    }

    fn blend(blend: Blend) -> vk::PipelineColorBlendAttachmentState {
        let state = vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA);
        let factor = |factor| match factor {
            BlendFactor::Zero => vk::BlendFactor::ZERO,
            BlendFactor::One => vk::BlendFactor::ONE,
            BlendFactor::SourceColor => vk::BlendFactor::SRC_COLOR,
            BlendFactor::OneMinusSourceColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
            BlendFactor::SourceAlpha => vk::BlendFactor::SRC_ALPHA,
            BlendFactor::OneMinusSourceAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            BlendFactor::TargetColor => vk::BlendFactor::DST_COLOR,
            BlendFactor::OneMinusTargetColor => vk::BlendFactor::ONE_MINUS_DST_COLOR,
            BlendFactor::TargetAlpha => vk::BlendFactor::DST_ALPHA,
            BlendFactor::OneMinusTargetAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        };
        let Some((source, target)) = blend.factors() else { return state };
        let (source, target) = (factor(source), factor(target));
        state
            .blend_enable(true)
            .src_color_blend_factor(source)
            .src_alpha_blend_factor(source)
            .dst_color_blend_factor(target)
            .dst_alpha_blend_factor(target)
            .color_blend_op(vk::BlendOp::ADD)
            .alpha_blend_op(vk::BlendOp::ADD)
    }

    fn refused(name: &str, error: vk::Result) -> Error {
        match Context::error(error) {
            Error::Driver { backend, message } => Error::Compile { backend, kernel: name.to_owned(), message },
            // No fault of the kernel.
            error => error,
        }
    }
}

impl Drop for VulkanProgram {
    fn drop(&mut self) {
        // SAFETY: running work keeps its programs.
        unsafe { self.context.device.destroy_pipeline(self.pipeline, None) };
    }
}

impl Program for VulkanProgram {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A module that lives until its pipeline is made.
struct Module<'a> {
    context: &'a Context,
    module: vk::ShaderModule,
}

impl<'a> Module<'a> {
    fn new(context: &'a Context, kernel: &Kernel) -> Result<Self> {
        let source = context.supply.code(kernel)?;
        let code: Vec<u32> = source.bytes().as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
        let info = vk::ShaderModuleCreateInfo::default().code(&code);
        // SAFETY: the writer gives valid modules, which use only what was
        // enabled.
        let module = unsafe { context.device.create_shader_module(&info, None) };
        let module = module.map_err(|error| VulkanProgram::refused(&kernel.name, error))?;
        Ok(Self { context, module })
    }
}

impl Drop for Module<'_> {
    fn drop(&mut self) {
        // SAFETY: modules are not needed once the pipeline exists.
        unsafe { self.context.device.destroy_shader_module(self.module, None) };
    }
}
