//! Passes while they are recorded.

use super::attachments::Attachments;
use super::draw::RecordedDraw;
use super::hardware::Hardware;
use super::raster::Rasterizer;
use super::{DrawArguments, DrawState, IndexedDrawArguments, Targets};
use crate::backend::Vertices;
use crate::buffer::Buffer;
use crate::commands::Commands;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::invocation::Invocation;
use crate::ir::{Access, Stage, TextureModel};
use crate::kernel::{Element, Global};
use mibri_macros::kernel;
use std::ops::Range;

/// Takes the draws of a render pass.
pub struct Pass<'a> {
    device: &'a Device,
    attachments: Attachments,
    scissor: [u32; 4],
    draws: Vec<RecordedDraw>,
    /// Kernels that check indirect draws before the pass, and how many each has.
    limits: Vec<(Invocation, u32)>,
}

impl std::fmt::Debug for Pass<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (targets, draws) = (&self.attachments, self.draws.len());
        f.debug_struct("Pass").field("targets", targets).field("draws", &draws).finish_non_exhaustive()
    }
}

impl<'a> Pass<'a> {
    pub(crate) fn new(device: &'a Device, targets: &Targets<'_>) -> Result<Self> {
        let attachments = Attachments::new(device, targets)?;
        let [width, height] = attachments.size;
        Ok(Self { device, attachments, scissor: [0, 0, width, height], draws: Vec::new(), limits: Vec::new() })
    }

    /// Width and height of the targets.
    pub fn size(&self) -> [u32; 2] {
        self.attachments.size
    }

    /// Keeps the following draws inside of a rectangle of pixels.
    pub fn scissor(&mut self, x: u32, y: u32, width: u32, height: u32) {
        let [right, bottom] = self.attachments.size;
        let (x, y) = (x.min(right), y.min(bottom));
        self.scissor = [x, y, width.min(right - x), height.min(bottom - y)];
    }

    /// Draws the vertices of a range, for each instance.
    pub fn draw(
        &mut self,
        vertex: Invocation,
        fragment: Invocation,
        state: DrawState,
        vertices: Range<u32>,
        instances: Range<u32>,
    ) -> Result<()> {
        if vertices.is_empty() {
            return Ok(());
        }
        self.record(vertex, fragment, state, Vertices::Range(vertices), instances)
    }

    /// Draws the vertices an index buffer names, for each instance.
    pub fn draw_indexed(
        &mut self,
        mut vertex: Invocation,
        fragment: Invocation,
        state: DrawState,
        indices: &Buffer<u32>,
        instances: Range<u32>,
    ) -> Result<()> {
        let count = self.check_indices(indices)?;
        vertex.uses(indices, Access::Read);
        let vertices = Vertices::Indexed { memory: indices.memory.clone(), offset: indices.offset, count };
        self.record(vertex, fragment, state, vertices, instances)
    }

    /// Draws what a buffer says when the pass runs: a draw for each of its
    /// elements, one after the other. A kernel can write them, for example to
    /// leave out what nobody sees. Needs [`DeviceInfo::indirect_draws`].
    ///
    /// [`DeviceInfo::indirect_draws`]: crate::DeviceInfo::indirect_draws
    pub fn draw_indirect(
        &mut self,
        mut vertex: Invocation,
        fragment: Invocation,
        state: DrawState,
        draws: &Buffer<DrawArguments>,
    ) -> Result<()> {
        let count = self.check_indirect(draws)?;
        vertex.uses(draws, Access::Read);
        let vertices = Vertices::Indirect { memory: draws.memory.clone(), offset: draws.offset, draws: count };
        self.record(vertex, fragment, state, vertices, 0..1)
    }

    /// The same with the vertices an index buffer names. Of a draw that goes
    /// beyond the end of `indices` only the part before is done.
    pub fn draw_indexed_indirect(
        &mut self,
        mut vertex: Invocation,
        fragment: Invocation,
        state: DrawState,
        indices: &Buffer<u32>,
        draws: &Buffer<IndexedDrawArguments>,
    ) -> Result<()> {
        let count = self.check_indirect(draws)?;
        let length = self.check_indices(indices)?;
        // Nobody else checks what the draws say.
        let limited = Buffer::scratch(self.device, count)?;
        self.limits.push((Self::limit(length, draws, &limited), count));
        vertex.uses(indices, Access::Read);
        vertex.uses(&limited, Access::Read);
        let vertices = Vertices::IndexedIndirect {
            indices: (indices.memory.clone(), indices.offset),
            memory: limited.memory.clone(),
            offset: limited.offset,
            draws: count,
        };
        self.record(vertex, fragment, state, vertices, 0..1)
    }

    /// Checks an index buffer, and gives its length.
    fn check_indices(&self, indices: &Buffer<u32>) -> Result<u32> {
        if !indices.device.is(self.device) {
            return Err(Error::Invalid("the index buffer belongs to another device".to_owned()));
        }
        u32::try_from(indices.len()).map_err(|_| Error::Invalid("too many indices".to_owned()))
    }

    /// Checks a buffer of draws, and gives its length.
    fn check_indirect<T: Element>(&self, draws: &Buffer<T>) -> Result<u32> {
        if !self.device.info().indirect_draws {
            return Err(Error::Unavailable(format!("{} draws nothing that a buffer says", self.device.info().name)));
        }
        if !draws.device.is(self.device) {
            return Err(Error::Invalid("the buffer of draws belongs to another device".to_owned()));
        }
        if !(draws.pointer().address().is_multiple_of(4) && draws.offset.is_multiple_of(4)) {
            return Err(Error::Invalid("draws start at a multiple of four bytes".to_owned()));
        }
        u32::try_from(draws.len()).map_err(|_| Error::Invalid("too many draws".to_owned()))
    }

    /// Keeps draws inside of `length` indices.
    #[kernel]
    fn limit(length: u32, draws: &[IndexedDrawArguments], limited: &mut [IndexedDrawArguments]) {
        let i = Global::id().x;
        let mut draw = draws[i];
        draw.first_index = draw.first_index.min(length);
        draw.indices = draw.indices.min(length - draw.first_index);
        limited[i] = draw;
    }

    fn record(
        &mut self,
        vertex: Invocation,
        fragment: Invocation,
        state: DrawState,
        vertices: Vertices,
        instances: Range<u32>,
    ) -> Result<()> {
        vertex.check(self.device, Stage::Vertex)?;
        fragment.check(self.device, Stage::Fragment)?;
        if state.depth.is_some() && self.attachments.depth.is_none() {
            return Err(Error::Invalid("a draw with a depth test in a pass without a depth target".to_owned()));
        }
        let [_, _, width, height] = self.scissor;
        if instances.is_empty() || width == 0 || height == 0 {
            return Ok(());
        }
        self.draws.push(RecordedDraw { vertex, fragment, state, vertices, instances, scissor: self.scissor });
        Ok(())
    }

    pub(crate) fn finish(self, commands: &mut Commands) -> Result<()> {
        let Self { device, attachments, draws, limits, .. } = self;
        for draw in &draws {
            let mut used = draw.vertex.resources.iter().chain(&draw.fragment.resources);
            if used.any(|(resource, _)| attachments.textures().any(|target| target.is_in(resource))) {
                return Err(Error::Invalid(format!("{} samples a target of its pass", draw.fragment.name)));
            }
        }
        if device.backend().target().textures == TextureModel::Memory {
            return Rasterizer::record(commands, &attachments, draws);
        }
        for (kernel, count) in limits {
            commands.dispatch(kernel, count)?;
        }
        Hardware::record(commands, attachments, draws)
    }
}
