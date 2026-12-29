//! Small draws that are done together in one batch.
//!
//! A page or the interface of a game has thousands of them, and each batch looks at all tiles.

use super::batch::{Batch, FirstVertex, Source};
use super::{Pipeline, Rasterizer};
use crate::backend::Resource;
use crate::buffer::Buffer;
use crate::error::Result;
use crate::ir::Access;
use crate::kernel::{Element, Expr, Language, UInt4, Value, Variable, Vector, View};
use crate::render::draw::RecordedDraw;
use bytemuck::Zeroable;
use std::collections::HashMap;
use std::iter::Peekable;
use std::sync::Arc;

impl Rasterizer<'_> {
    /// Draws of at most so many triangles are merged with others like them.
    const SMALL: u32 = 1024;
    /// The most triangles of merged draws.
    const MERGED_TRIANGLES: u32 = 1 << 15;
    /// The most draws that are merged, as each has arguments.
    const MERGED_DRAWS: usize = 1 << 12;

    /// Draws everything in order, in as few batches as possible.
    pub(super) fn draw_all(&mut self, draws: Vec<RecordedDraw>) -> Result<()> {
        let mut draws = draws.into_iter().peekable();
        while let Some(first) = draws.next() {
            let mut group = self.group(first, &mut draws)?;
            if group.len() > 1 {
                self.draw_merged(group)?;
            } else if let Some(draw) = group.pop() {
                self.draw(draw)?;
            }
        }
        Ok(())
    }

    /// Takes the draws after `first` that can be merged with it.
    fn group(
        &self,
        first: RecordedDraw,
        rest: &mut Peekable<impl Iterator<Item = RecordedDraw>>,
    ) -> Result<Vec<RecordedDraw>> {
        let Some(mut triangles) = Self::small(&first) else { return Ok(vec![first]) };
        let state = self.attachments.pipeline_state(first.state);
        let varyings = self.device.pair(&first.vertex, &first.fragment, &state)?.varyings;
        let [width, height] = self.attachments.size;
        let whole = Batch::over([width, height], [0, 0, width, height]);
        let most = self.most_triangles(&whole, varyings).min(Self::MERGED_TRIANGLES);
        let mut group = vec![first];
        while let Some(next) = rest.peek()
            && let Some(more) = Self::small(next).filter(|more| triangles + more <= most)
            && group.len() < Self::MERGED_DRAWS
            && group[0].is_like(next)
            && group[0].is_indexed() == next.is_indexed()
        {
            triangles += more;
            group.extend(rest.next());
        }
        Ok(group)
    }

    /// How many triangles a draw has, if it is small enough to be merged with others.
    fn small(draw: &RecordedDraw) -> Option<u32> {
        let all = draw.triangles() as u64 * draw.instances.len() as u64;
        (all <= Self::SMALL as u64).then_some(all as u32)
    }

    /// Draws a [`group`](Self::group) in one batch.
    fn draw_merged(&mut self, group: Vec<RecordedDraw>) -> Result<()> {
        let mut table = DrawTable::default();
        group.iter().for_each(|draw| table.add(draw));
        let Some(first) = group.into_iter().next() else { return Ok(()) };
        let pipeline = Pipeline::new(&self.device, self.attachments, first, true)?;
        let count = table.owners.len() as u32;
        if count == 0 {
            return Ok(());
        }
        let batch = Batch::over(self.attachments.size, table.bounds).with_room(count);
        let source = self.upload_table(table)?;
        self.draw_batch(&pipeline, batch, count, &source)
    }

    fn upload_table(&mut self, mut table: DrawTable) -> Result<Source> {
        let blocks = self.upload(&table.blocks)?;
        for draw in &mut table.draws {
            draw.vertex_arguments += blocks.pointer().address();
            draw.fragment_arguments += blocks.pointer().address();
        }
        Ok(Source::Merged {
            owners: self.upload(&table.owners)?,
            draws: self.upload(&table.draws)?,
            blocks,
            resources: table.resources.into_values().collect(),
        })
    }

    fn upload<T: Element>(&mut self, list: &[T]) -> Result<Buffer<T>> {
        let buffer = Buffer::scratch(&self.device, list.len() as u32)?;
        self.commands.write(&buffer, list)?;
        Ok(buffer)
    }
}

/// What the kernels have to know about merged draws, before it is on the device.
struct DrawTable {
    /// The draw that each triangle belongs to.
    owners: Vec<u32>,
    /// The addresses of their arguments count from the start of `blocks`.
    draws: Vec<MergedDraw>,
    blocks: Vec<UInt4>,
    /// What the draws use, by address, range and access.
    resources: HashMap<(usize, Option<(u64, u64)>, Access), (Resource, Access)>,
    /// The sides of the rectangle around all scissors.
    bounds: [u32; 4],
}

impl Default for DrawTable {
    fn default() -> Self {
        let bounds = [u32::MAX, u32::MAX, 0, 0];
        Self { owners: Vec::new(), draws: Vec::new(), blocks: Vec::new(), resources: HashMap::new(), bounds }
    }
}

impl DrawTable {
    fn add(&mut self, draw: &RecordedDraw) {
        let Some(FirstVertex { vertex, indices }) = FirstVertex::of(&draw.vertices) else { return };
        let scissor = Rasterizer::bounds(draw.scissor);
        let ([left, top, right, bottom], [x, y, z, w]) = (self.bounds, scissor);
        self.bounds = [left.min(x), top.min(y), right.max(z), bottom.max(w)];

        let shaders = [&draw.vertex, &draw.fragment];
        let [vertex_arguments, fragment_arguments] = shaders.map(|shader| {
            let start = self.blocks.len() * size_of::<UInt4>();
            self.blocks.extend(shader.block().iter().copied().map(Vector));
            start as u64
        });
        for (resource, access) in shaders.into_iter().flat_map(|shader| &shader.resources) {
            // Devices without rendering hardware have no others.
            if let Resource::Memory { memory, range } = resource {
                let key = (Arc::as_ptr(memory).cast::<()>() as usize, *range, *access);
                self.resources.entry(key).or_insert_with(|| (resource.clone(), *access));
            }
        }

        let (triangles, first) = (draw.triangles(), self.owners.len());
        self.owners.resize(first + triangles as usize * draw.instances.len(), self.draws.len() as u32);
        self.draws.push(MergedDraw {
            scissor: Vector(scissor),
            indices: indices.as_ref().map_or(0, |indices| indices.memory.address() + indices.offset),
            index_count: indices.as_ref().map_or(0, |indices| indices.count),
            vertex_arguments,
            fragment_arguments,
            first: first as u32,
            instance: draw.instances.start,
            triangles,
            vertex,
            ..MergedDraw::zeroed()
        });
    }
}

/// What differs between merged draws.
#[repr(C)]
#[derive(Clone, Copy, Debug, mibri_macros::KernelType)]
pub(super) struct MergedDraw {
    /// As in [`Batch`].
    pub(super) scissor: UInt4,
    /// The address of the numbers of the vertices, if the draws have any.
    pub(super) indices: u64,
    /// The addresses of the argument blocks of its shaders.
    pub(super) vertex_arguments: u64,
    pub(super) fragment_arguments: u64,
    pub(super) index_count: u32,
    /// The number of its first triangle among all.
    pub(super) first: u32,
    pub(super) instance: u32,
    /// Triangles of an instance.
    pub(super) triangles: u32,
    pub(super) vertex: u32,
    padding: u32,
}

/// The table of merged draws inside of a kernel.
pub(super) struct MergedDraws {
    owners: View<u32>,
    draws: View<MergedDraw>,
}

impl MergedDraws {
    pub(super) fn parameters() -> Self {
        Self { owners: View::parameter(Access::Read), draws: View::parameter(Access::Read) }
    }

    /// The draw that a triangle belongs to.
    pub(super) fn of(&self, triangle: Expr<u32>) -> Value<MergedDraw> {
        // SAFETY: the host wrote an owner for each triangle, and everything
        // about each owner.
        unsafe { Language::unchecked(|| self.draws.at(self.owners.at(triangle).get()).get()) }
    }
}
