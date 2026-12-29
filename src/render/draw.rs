//! Draws: as a pass keeps them, and as kernels write them to buffers.

use super::{DrawState, Topology};
use crate::backend::Vertices;
use crate::invocation::Invocation;
use mibri_macros::KernelType;
use std::ops::Range;

/// A draw whose shaders are not compiled yet.
pub struct RecordedDraw {
    pub vertex: Invocation,
    pub fragment: Invocation,
    pub state: DrawState,
    pub vertices: Vertices,
    pub instances: Range<u32>,
    /// x, y, width, height
    pub scissor: [u32; 4],
}

impl RecordedDraw {
    /// Whether another draw has the same shaders and state, so that both need the same program.
    pub fn is_like(&self, other: &Self) -> bool {
        self.state == other.state && self.vertex.is_like(&other.vertex) && self.fragment.is_like(&other.fragment)
    }

    pub fn is_indexed(&self) -> bool {
        matches!(self.vertices, Vertices::Indexed { .. } | Vertices::IndexedIndirect { .. })
    }

    /// The triangles of an instance. If only memory says how many there are, it is zero.
    pub fn triangles(&self) -> u32 {
        let vertices = match &self.vertices {
            Vertices::Range(range) => range.len() as u32,
            Vertices::Indexed { count, .. } => *count,
            Vertices::Indirect { .. } | Vertices::IndexedIndirect { .. } => 0,
        };
        match self.state.topology {
            Topology::Triangles => vertices / 3,
            Topology::TriangleStrip => vertices.saturating_sub(2),
        }
    }
}

/// A draw that a kernel can write to a buffer, for [`Pass::draw_indirect`](super::Pass::draw_indirect).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, KernelType)]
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, KernelType)]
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
