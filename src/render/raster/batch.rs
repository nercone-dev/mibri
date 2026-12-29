//! Batches: as many triangles of a draw as there is memory for.

use super::masks::Masks;
use super::merge::MergedDraw;
use super::scratch::Scratch;
use super::{Pipeline, Rasterizer};
use crate::backend::{Allocation, Resource, Vertices};
use crate::buffer::Buffer;
use crate::commands::Commands;
use crate::error::{Error, Result};
use crate::invocation::Invocation;
use crate::ir::Access;
use crate::kernel::{Expr, Float2, Float4, UInt4, Value, Vector, float2};
use crate::render::draw::RecordedDraw;
use mibri_macros::function;
use std::sync::Arc;

impl Rasterizer<'_> {
    /// Triangles are taken in multiples of this.
    const STEP: u32 = 1024;

    /// The most triangles of a batch, by the memory they may take.
    pub(super) fn most_triangles(&self, area: &Batch, varyings: u32) -> u32 {
        let budget = self.device.raster_memory().min(1 << 31);
        // Of each mask a step takes a bit for a triangle, and a word of the summary.
        let step = Self::STEP as u64 * Scratch::record_size(varyings) + area.lines() * (Self::STEP as u64 / 8 + 4);
        (budget / step).max(1) as u32 * Self::STEP
    }

    /// Draws one draw, in as many batches as it needs.
    pub(super) fn draw(&mut self, draw: RecordedDraw) -> Result<()> {
        let (triangles, instances) = (draw.triangles(), draw.instances.clone());
        let area = Batch::over(self.attachments.size, Self::bounds(draw.scissor));
        let vertices = FirstVertex::of(&draw.vertices);
        let pipeline = Pipeline::new(&self.device, self.attachments, draw, false)?;
        let Some(FirstVertex { vertex, indices }) = vertices.filter(|_| triangles > 0) else { return Ok(()) };
        if triangles > 1 << 30 {
            return Err(Error::Invalid("a draw of more than 2^30 triangles".to_owned()));
        }
        let most = self.most_triangles(&area, pipeline.varyings) as u64;
        let all = triangles as u64 * instances.len() as u64;
        if all.div_ceil(most) > Commands::MOST_PARTS {
            return Err(Error::Invalid(format!("a draw of {all} triangles is too large")));
        }
        let source = Source::Single(indices);
        let mut done = 0;
        while done < all {
            let count = (all - done).min(most) as u32;
            let batch = Batch {
                first: (done % triangles as u64) as u32,
                instance: instances.start + (done / triangles as u64) as u32,
                triangles,
                vertex,
                ..area.with_room(count)
            };
            self.draw_batch(&pipeline, batch, count, &source)?;
            done += count as u64;
        }
        Ok(())
    }

    /// The sides of a rectangle: left, top, right and bottom.
    pub(super) fn bounds([x, y, width, height]: [u32; 4]) -> [u32; 4] {
        [x, y, x + width, y + height]
    }
}

/// The numbers of vertices, in a buffer.
pub(super) struct Indices {
    pub(super) memory: Arc<dyn Allocation>,
    pub(super) offset: u64,
    pub(super) count: u32,
}

/// Where the vertices of a draw start: at a number, or with the first of some indices.
pub(super) struct FirstVertex {
    pub(super) vertex: u32,
    pub(super) indices: Option<Indices>,
}

impl FirstVertex {
    /// `None` for draws that memory describes. [`DeviceInfo::indirect_draws`] says that there are
    /// none here, so they are refused before.
    ///
    /// [`DeviceInfo::indirect_draws`]: crate::DeviceInfo::indirect_draws
    pub(super) fn of(vertices: &Vertices) -> Option<Self> {
        match vertices {
            Vertices::Range(range) => Some(Self { vertex: range.start, indices: None }),
            Vertices::Indexed { memory, offset, count } => {
                let indices = Indices { memory: memory.clone(), offset: *offset, count: *count };
                Some(Self { vertex: 0, indices: Some(indices) })
            }
            Vertices::Indirect { .. } | Vertices::IndexedIndirect { .. } => None,
        }
    }
}

/// Some triangles of a draw, or all of several small ones, as the kernels see them.
#[repr(C)]
#[derive(Clone, Copy, Debug, mibri_macros::KernelType)]
pub(super) struct Batch {
    /// Of the target, in pixels.
    pub(super) size: Float2,
    /// The pixels that may change: from x and y up to, not including, z and w.
    pub(super) scissor: UInt4,
    /// The first tile the scissor touches, and how many it does.
    pub(super) tiles: UInt4,
    /// The number of the first triangle in its instance.
    pub(super) first: u32,
    /// The instance of the first triangle.
    pub(super) instance: u32,
    /// Triangles of an instance.
    pub(super) triangles: u32,
    /// The first vertex of the draw.
    pub(super) vertex: u32,
    /// Words of a mask, and of the summary before it, see [`Masks`].
    pub(super) words: u32,
    pub(super) summaries: u32,
}

impl Batch {
    /// Pixels along a side of a tile.
    pub(super) const TILE: u32 = 8;

    /// The tiles that a rectangle from x and y up to z and w touches, without
    /// any triangles yet.
    pub(super) fn over([width, height]: [u32; 2], scissor: [u32; 4]) -> Self {
        let [x, y, z, w] = scissor;
        let start = [x / Self::TILE, y / Self::TILE];
        let count = [z.div_ceil(Self::TILE) - start[0], w.div_ceil(Self::TILE) - start[1]];
        Self {
            size: Vector([width as f32, height as f32]),
            scissor: Vector(scissor),
            tiles: Vector([start[0], start[1], count[0], count[1]]),
            first: 0,
            instance: 0,
            triangles: 1,
            vertex: 0,
            words: 0,
            summaries: 0,
        }
    }

    /// The same with room for so many triangles in the masks.
    pub(super) fn with_room(self, triangles: u32) -> Self {
        Self { words: triangles.div_ceil(32), summaries: triangles.div_ceil(Masks::SUMMARY), ..self }
    }

    /// Columns and rows of tiles, each of which has a mask.
    pub(super) fn lines(&self) -> u64 {
        self.tiles.0[2] as u64 + self.tiles.0[3] as u64
    }

    /// Words of all masks with their summaries.
    pub(super) fn mask_words(&self) -> u32 {
        self.lines() as u32 * (self.words + self.summaries)
    }

    /// Clip space, without a division by w, at a place in pixels.
    pub(super) fn clip(batch: Value<Self>, x: Expr<f32>, y: Expr<f32>) -> Value<Float2> {
        float2(x * 2.0 / batch.size.x() - 1.0, Expr::from(1.0) - y * 2.0 / batch.size.y())
    }

    /// Where a corner in clip space is on the target, in pixels.
    #[function]
    pub(super) fn pixels(batch: Batch, corner: Float4) -> Float2 {
        float2(corner.x / corner.w + 1.0, 1.0 - corner.y / corner.w) * (batch.size * 0.5)
    }
}

/// Where the kernels of a batch find the numbers of vertices and the arguments of the shaders.
pub(super) enum Source {
    /// In arguments of their own.
    Single(Option<Indices>),
    /// In a table of draws.
    Merged {
        /// The draw that each triangle belongs to.
        owners: Buffer<u32>,
        draws: Buffer<MergedDraw>,
        /// The argument blocks of the draws.
        blocks: Buffer<UInt4>,
        /// What the draws use.
        resources: Vec<(Resource, Access)>,
    },
}

impl Source {
    /// Makes a shader a part of `kernel`, which takes its arguments or the table with those of
    /// all draws ([`MergedDraws`](super::merge::MergedDraws)).
    pub(super) fn include(&self, kernel: &mut Invocation, shader: &Invocation) {
        match self {
            Self::Single(_) => kernel.include(shader),
            Self::Merged { owners, draws, blocks, resources } => {
                kernel.buffer(owners, Access::Read);
                kernel.buffer(draws, Access::Read);
                kernel.uses(blocks, Access::Read);
                kernel.resources.extend(resources.iter().cloned());
                kernel.include_program(shader);
            }
        }
    }
}
