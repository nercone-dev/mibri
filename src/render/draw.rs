//! Draws and passes, as backends get them.

use super::{Load, Store};
use crate::backend::{Allocation, Program, Resource};
use crate::ir::Access;
use crate::program::Arguments;
use crate::texture::TextureMemory;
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
    /// As [`DrawArguments`] in memory say, which are `draws` draws.
    Indirect {
        /// Where the draws are.
        memory: Arc<dyn Allocation>,
        /// In bytes.
        offset: u64,
        /// How many draws there are.
        draws: u32,
    },
    /// As [`IndexedDrawArguments`] in memory say.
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

/// A draw that a kernel can write to a buffer, for [`Pass::draw_indirect`](super::Pass::draw_indirect).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, mibri_macros::KernelType)]
pub struct DrawArguments {
    /// The number of vertices.
    pub vertices: u32,
    /// None if it is zero, which leaves out the draw.
    pub instances: u32,
    /// The first vertex.
    pub first_vertex: u32,
    /// The first instance.
    pub first_instance: u32,
}

/// The same for [`Pass::draw_indexed_indirect`](super::Pass::draw_indexed_indirect).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, mibri_macros::KernelType)]
pub struct IndexedDrawArguments {
    /// The number of indices.
    pub indices: u32,
    /// None if it is zero, which leaves out the draw.
    pub instances: u32,
    /// The first index.
    pub first_index: u32,
    /// Added to each index.
    pub vertex_offset: i32,
    /// The first instance.
    pub first_instance: u32,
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
