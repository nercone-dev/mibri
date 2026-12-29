//! Compiled kernels, and pairs of shaders.

use super::Object;
use super::context::Context;
use super::texture::MetalTexture;
use crate::backend::{PipelineState, Program};
use crate::compile::c::CWriter;
use crate::device::BackendKind;
use crate::error::{Error, Result};
use crate::ir::{Builtin, Kernel, Op};
use crate::precompile::Profile;
use crate::render::{BlendFactor, DepthCompare};
use objc2::rc::autoreleasepool;
use objc2_metal::*;
use std::any::Any;

pub(super) enum MetalProgram {
    Compute(Object<dyn MTLComputePipelineState>),
    Render {
        pipeline: Object<dyn MTLRenderPipelineState>,
        depth: Object<dyn MTLDepthStencilState>,
        state: PipelineState,
    },
}

impl MetalProgram {
    pub(super) fn compute(context: &Context, kernel: &Kernel) -> Result<Self> {
        autoreleasepool(|_| {
            let library = context.library_of(kernel)?;
            let pipeline = context.compute(&kernel.name, &library, CWriter::ENTRY)?;
            let refuse = |message: String| {
                Err(Error::Compile { backend: BackendKind::Metal, kernel: kernel.name.clone(), message })
            };
            let invocations = kernel.workgroup.iter().product::<u32>() as usize;
            if pipeline.maxTotalThreadsPerThreadgroup() < invocations {
                let most = pipeline.maxTotalThreadsPerThreadgroup();
                return refuse(format!("it needs too many registers for more than {most} invocations in a workgroup"));
            }
            // Indices made of these are taken to be small enough, or tell subgroups apart.
            let counts_lanes = |op: &Op| {
                use Builtin::{Lane, SubgroupCount, SubgroupID, SubgroupSize};
                matches!(op, Op::Builtin(Lane | SubgroupCount | SubgroupID | SubgroupSize))
            };
            let needs_lanes = kernel.collective || kernel.uses(&counts_lanes);
            if needs_lanes && pipeline.threadExecutionWidth() != Profile::METAL_LANES as usize {
                return refuse(format!("its subgroups have {} lanes", pipeline.threadExecutionWidth()));
            }
            Ok(Self::Compute(pipeline))
        })
    }

    pub(super) fn render(context: &Context, vertex: &Kernel, fragment: &Kernel, state: &PipelineState) -> Result<Self> {
        autoreleasepool(|_| {
            let name = format!("{} and {}", vertex.name, fragment.name);
            let function = |kernel: &Kernel, entry: &str| Context::function(&*context.library_of(kernel)?, entry);
            let descriptor = MTLRenderPipelineDescriptor::new();
            descriptor.setVertexFunction(Some(&*function(vertex, CWriter::VERTEX_ENTRY)?));
            descriptor.setFragmentFunction(Some(&*function(fragment, CWriter::FRAGMENT_ENTRY)?));
            descriptor.setRasterSampleCount(state.samples as usize);
            for (index, format) in state.colors.iter().enumerate() {
                // SAFETY: a pass has at most four colours.
                let color = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(index) };
                color.setPixelFormat(MetalTexture::format_of(*format));
                let Some((source, target)) = state.draw.blend.factors() else { continue };
                let (source, target) = (Self::blend_factor(source), Self::blend_factor(target));
                color.setBlendingEnabled(true);
                color.setSourceRGBBlendFactor(source);
                color.setSourceAlphaBlendFactor(source);
                color.setDestinationRGBBlendFactor(target);
                color.setDestinationAlphaBlendFactor(target);
            }
            if let Some(format) = state.depth {
                descriptor.setDepthAttachmentPixelFormat(MetalTexture::format_of(format));
            }
            let pipeline = context.device.newRenderPipelineStateWithDescriptor_error(&descriptor).map_err(|error| {
                Error::Compile { backend: BackendKind::Metal, kernel: name, message: Context::message(&error) }
            })?;
            let depth = Self::depth_state(context, state)?;
            Ok(Self::Render { pipeline, depth, state: state.clone() })
        })
    }

    fn blend_factor(factor: BlendFactor) -> MTLBlendFactor {
        match factor {
            BlendFactor::Zero => MTLBlendFactor::Zero,
            BlendFactor::One => MTLBlendFactor::One,
            BlendFactor::SourceColor => MTLBlendFactor::SourceColor,
            BlendFactor::OneMinusSourceColor => MTLBlendFactor::OneMinusSourceColor,
            BlendFactor::SourceAlpha => MTLBlendFactor::SourceAlpha,
            BlendFactor::OneMinusSourceAlpha => MTLBlendFactor::OneMinusSourceAlpha,
            BlendFactor::TargetColor => MTLBlendFactor::DestinationColor,
            BlendFactor::OneMinusTargetColor => MTLBlendFactor::OneMinusDestinationColor,
            BlendFactor::TargetAlpha => MTLBlendFactor::DestinationAlpha,
            BlendFactor::OneMinusTargetAlpha => MTLBlendFactor::OneMinusDestinationAlpha,
        }
    }

    fn depth_state(context: &Context, state: &PipelineState) -> Result<Object<dyn MTLDepthStencilState>> {
        let descriptor = MTLDepthStencilDescriptor::new();
        if let Some(test) = state.draw.depth {
            descriptor.setDepthCompareFunction(match test.compare {
                DepthCompare::Always => MTLCompareFunction::Always,
                DepthCompare::Less => MTLCompareFunction::Less,
                DepthCompare::LessOrEqual => MTLCompareFunction::LessEqual,
                DepthCompare::Equal => MTLCompareFunction::Equal,
                DepthCompare::GreaterOrEqual => MTLCompareFunction::GreaterEqual,
                DepthCompare::Greater => MTLCompareFunction::Greater,
            });
            descriptor.setDepthWriteEnabled(test.write);
        }
        let state = context.device.newDepthStencilStateWithDescriptor(&descriptor);
        state.ok_or_else(|| Context::failed("no depth state could be made"))
    }
}

// SAFETY: pipeline states never change.
unsafe impl Send for MetalProgram {}
// SAFETY: as above.
unsafe impl Sync for MetalProgram {}

impl Program for MetalProgram {
    fn as_any(&self) -> &dyn Any {
        self
    }
}
