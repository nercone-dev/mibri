//! Render passes, as backends get them.

use super::{Allocation, Program, Resource};
use crate::error::{Error, Result};
use crate::invocation::Arguments;
use crate::ir::{Access, Kernel, LocalID, Varying};
use crate::render::{DrawState, Load, Store};
use crate::texture::{TextureFormat, TextureMemory};
use std::ops::Range;
use std::sync::Arc;

/// Where the vertices of a draw come from.
#[derive(Clone, Debug)]
pub enum Vertices {
    /// These vertices, one after the other.
    Range(Range<u32>),
    /// The numbers in memory, from this byte offset on.
    Indexed {
        /// Where the numbers are.
        memory: Arc<dyn Allocation>,
        /// In bytes.
        offset: u64,
        /// How many numbers there are.
        count: u32,
    },
    /// As [`DrawArguments`](crate::render::DrawArguments) in memory say, which are `draws` draws.
    Indirect {
        /// Where the draws are.
        memory: Arc<dyn Allocation>,
        /// In bytes.
        offset: u64,
        /// How many draws there are.
        draws: u32,
    },
    /// As [`IndexedDrawArguments`](crate::render::IndexedDrawArguments) in memory say.
    IndexedIndirect {
        /// The indices of the vertices, and a byte offset.
        indices: (Arc<dyn Allocation>, u64),
        /// Where the draws are.
        memory: Arc<dyn Allocation>,
        /// In bytes.
        offset: u64,
        /// How many draws there are.
        draws: u32,
    },
}

/// A draw, as backends get it.
#[derive(Clone, Debug)]
pub struct Draw {
    /// The compiled shaders with their state.
    pub program: Arc<dyn Program>,
    /// The argument block of the vertex shader.
    pub vertex_arguments: Arguments,
    /// The argument block of the fragment shader.
    pub fragment_arguments: Arguments,
    /// Where the vertices come from.
    pub vertices: Vertices,
    /// The instances that are drawn.
    pub instances: Range<u32>,
    /// The pixels that can change: x, y, width and height.
    pub scissor: [u32; 4],
}

/// A colour target, as backends get it.
#[derive(Clone, Debug)]
pub struct ColorAttachment {
    /// The texture.
    pub texture: TextureMemory,
    /// The mip level.
    pub level: u32,
    /// The layer, or the side of a cube.
    pub layer: u32,
    /// What it holds when the pass starts.
    pub load: Load<[f32; 4]>,
    /// Gets the average of each pixel's samples after the pass.
    pub resolve: Option<TextureMemory>,
    /// What becomes of the texture itself after the pass.
    pub store: Store,
}

/// A render pass, as backends get it.
#[derive(Clone, Debug)]
pub struct RenderPass {
    /// Width and height of the targets.
    pub size: [u32; 2],
    /// The colour targets.
    pub colors: Vec<ColorAttachment>,
    /// The depth target, and what it holds when the pass starts.
    pub depth: Option<(TextureMemory, Load<f32>)>,
    /// What becomes of the depth target after the pass.
    pub depth_store: Store,
    /// The draws, in their order.
    pub draws: Vec<Draw>,
    /// What the shaders of all draws reach.
    pub resources: Vec<(Resource, Access)>,
}

/// Everything besides the shaders that a pipeline is compiled for.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PipelineState {
    /// The formats of the colour targets.
    pub colors: Vec<TextureFormat>,
    /// The format of the depth target, if there is one.
    pub depth: Option<TextureFormat>,
    /// Samples per pixel.
    pub samples: u32,
    /// How triangles become pixels.
    pub draw: DrawState,
}

impl PipelineState {
    pub(crate) fn check(&self, vertex: &Kernel, fragment: &Kernel) -> Result<()> {
        let fail = |message: String| Err(Error::Kernel(format!("{} and {}: {message}", vertex.name, fragment.name)));
        let (given, taken) = (&vertex.interface.varyings, &fragment.interface.varyings);
        let scalars = |list: &[(LocalID, Varying)]| list.iter().map(|(_, v)| v.scalar).collect::<Vec<_>>();
        if !taken.is_empty() && scalars(given) != scalars(taken) {
            return fail("the input of the fragment shader is not what the vertex shader gives".to_owned());
        }
        if scalars(given).iter().any(|s| s.size() != 4) {
            return fail("shaders can only pass on values of 32 bits".to_owned());
        }
        if given.len() > 60 {
            return fail("shaders can pass on at most 60 numbers".to_owned());
        }
        if fragment.interface.depth.is_some() && self.depth.is_none() {
            return fail("the fragment shader sets a depth, but the pass has no depth target".to_owned());
        }
        if fragment.interface.colors.len() != self.colors.len() {
            return fail(format!(
                "the fragment shader gives {} colours for {} targets",
                fragment.interface.colors.len(),
                self.colors.len()
            ));
        }
        Ok(())
    }
}
