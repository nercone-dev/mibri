//! Fill: the kernel that draws the pixels of a tile.
//!
//! All invocations of a workgroup go through the triangles of its tile together, in order. So
//! blending needs no atomics, and four lanes always hold a square of pixels for the derivatives.

use super::batch::{Batch, Source};
use super::edges::Shape;
use super::merge::MergedDraws;
use super::scratch::{Scratch, ScratchViews};
use super::search::Search;
use super::shade::Triangle;
use super::target::{Target, TargetMemory};
use super::{Pipeline, Rasterizer};
use crate::buffer::Buffer;
use crate::device::BackendKind;
use crate::invocation::Invocation;
use crate::ir::{Access, Builder, CompareOp, Stage};
use crate::kernel::{
    Argument, Expr, Float4, Flow, Group, KernelType, Local, UInt2, UInt4, Value, Variable, View, uint2,
};
use crate::render::Blend;
use crate::texture::{Texels, TextureFormat};

/// Where a sample is in a pixel.
pub(super) type SamplePlace = (f32, f32);

impl Pipeline {
    /// The kernel for a batch of `count` triangles, with a workgroup for each tile. `extent` says
    /// which tiles these are, or it is all of the batch.
    pub(super) fn fill(
        &self,
        batch: Batch,
        count: u32,
        source: &Source,
        scratch: &Scratch,
        extent: Option<&Buffer<u32>>,
        targets: &[TargetMemory],
    ) -> Invocation {
        let mut kernel = Invocation::new(Stage::Compute, "fill", concat!(module_path!(), "::fill"));
        kernel.constant(&(&self.state, self.varyings, self.merged));
        kernel.data(&batch);
        scratch.bind(&mut kernel, &batch, count, self.varyings, Access::Read);
        if let Some(extent) = extent {
            kernel.buffer(extent, Access::Read);
        }
        for target in targets {
            target.bind(&mut kernel, Access::ReadWrite);
        }
        source.include(&mut kernel, &self.fragment);
        let pipeline = self.clone();
        kernel.body(move || pipeline.describe_fill());
        kernel
    }

    fn describe_fill(&self) {
        let batch = Batch::parameter();
        let scratch = ScratchViews::parameters(Access::Read);
        let extent = Rasterizer::measures(Builder::with(|b| b.target().backend));
        let extent = extent.then(|| View::<u32>::parameter(Access::Read));
        let formats: Vec<TextureFormat> = self.state.colors.iter().copied().chain(self.state.depth).collect();
        let targets: Vec<_> = formats.iter().map(|_| Target::parameter()).collect();
        let draws = self.merged.then(MergedDraws::parameters);
        let samples = Self::sample_places(self.state.samples);

        let [column, row] = Self::pixel_in_tile();
        let group = Group::id();
        let tile = match extent {
            Some(extent) => uint2(group.x() + extent.at(3).get(), group.y() + extent.at(4).get()),
            None => uint2(group.x(), group.y()),
        };
        let x = (batch.tiles.x() + tile.x()) * Batch::TILE + column;
        let y = (batch.tiles.y() + tile.y()) * Batch::TILE + row;
        let pixel = uint2(x, y);
        let inside = Self::is_inside(pixel, batch.scissor);

        let search = Search::new(batch, tile, scratch, &samples);
        let held = HeldTarget::all(&formats, &targets, pixel, samples.len());
        let (next, is_held) = (Flow::variable(0u32.constant()), Flow::variable(false.constant()));
        let changed = Flow::variable(false.constant());
        let is_left = || next.get().compare(CompareOp::Lt, batch.summaries);
        Flow::while_loop(is_left, || {
            let count = search.advance(next);
            Flow::if_then(count.compare(CompareOp::Ne, 0) & !is_held.get(), || {
                is_held.set(true.constant());
                Flow::if_then(inside, || self.load_targets(&held));
            });
            Flow::for_each(Flow::range::<u32>(0, count), |i: Expr<u32>| {
                let number = search.triangle(i);
                let (rows, flags) = (Shape::load(scratch.shapes, number), scratch.flags.at(number).get());
                let varyings = (scratch.varyings, number * 3 * self.varyings);
                let draw = draws.as_ref().map(|draws| draws.of(number));
                let inside = draw.as_ref().map_or(inside, |draw| Self::is_inside(pixel, draw.scissor));
                let arguments = draw.map(|draw| draw.fragment_arguments);
                let triangle = Triangle::new(batch, pixel, rows, flags, varyings);
                let is_drawn = self.shade(&triangle, inside, arguments, &samples, &held);
                changed.set(changed.get() | is_drawn);
            });
            // The others may still read what the first subgroup found.
            Flow::if_then(is_left(), Group::barrier);
        });
        Flow::if_then(changed.get(), || self.store_targets(&held));
    }

    /// Where samples are in a pixel, as everywhere with 1 or 4 of them.
    fn sample_places(count: u32) -> Vec<SamplePlace> {
        match count {
            4 => vec![(0.375, 0.125), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875)],
            _ => vec![(0.5, 0.5)],
        }
    }

    /// The column and row of the invocation's pixel. The bits of its number take turns for the
    /// two, so that the lowest two choose the pixel of a square of four.
    fn pixel_in_tile() -> [Expr<u32>; 2] {
        let local = Local::index();
        let bit = |from: u32, to: u32| ((local >> from) & 1) << to;
        [bit(0, 0) | bit(2, 1) | bit(4, 2), bit(1, 0) | bit(3, 1) | bit(5, 2)]
    }

    fn is_inside(pixel: Value<UInt2>, scissor: Value<UInt4>) -> Expr<bool> {
        let less = |a: Expr<u32>, b: Expr<u32>| a.compare(CompareOp::Lt, b);
        let (x, y) = (pixel.x(), pixel.y());
        !less(x, scissor.x()) & !less(y, scissor.y()) & less(x, scissor.z()) & less(y, scissor.w())
    }

    /// Reads what the targets hold, as far as anybody asks for it.
    fn load_targets(&self, held: &[HeldTarget]) {
        // A colour that replaces the old one has no use for it: only pixels that changed are
        // written. (With several samples some of them may stay.) A processor saves the time to
        // read them, but a GPU of AMD took longer without.
        let is_processor = Builder::with(|b| b.target().backend) == BackendKind::CPU;
        let is_replaced = is_processor && self.state.draw.blend == Blend::Replace && self.state.samples == 1;
        let (colors, depth) = held.split_at(self.state.colors.len());
        if !is_replaced {
            colors.iter().for_each(HeldTarget::load);
        }
        if self.state.draw.depth.is_some() {
            depth.iter().for_each(HeldTarget::load);
        }
    }

    fn store_targets(&self, held: &[HeldTarget]) {
        let (colors, depth) = held.split_at(self.state.colors.len());
        colors.iter().for_each(HeldTarget::store);
        if self.state.draw.depth.is_some_and(|test| test.write) {
            depth.iter().for_each(HeldTarget::store);
        }
    }
}

/// What a target has in the invocation's pixel, in registers until the tile is done.
pub(super) struct HeldTarget {
    pub(super) format: TextureFormat,
    target: Value<Target>,
    /// For each sample its number in the target, and what it holds.
    samples: Vec<(Expr<u32>, <Float4 as KernelType>::Place)>,
}

impl HeldTarget {
    fn all(formats: &[TextureFormat], targets: &[Value<Target>], pixel: Value<UInt2>, samples: usize) -> Vec<Self> {
        let index = |target: &Value<Target>, sample: usize| {
            Target::index(*target, samples as u32, pixel.x(), pixel.y(), sample as u32)
        };
        let indices: Vec<Vec<_>> =
            (0..samples).map(|sample| targets.iter().map(|target| index(target, sample)).collect()).collect();
        let held = |(number, (format, target)): (usize, (&TextureFormat, &Value<Target>))| {
            let zero = || Flow::variable(Float4::splat(0.0).constant());
            let samples = indices.iter().map(|indices| (indices[number], zero())).collect();
            Self { format: *format, target: *target, samples }
        };
        formats.iter().zip(targets).enumerate().map(held).collect()
    }

    fn load(&self) {
        for (index, value) in &self.samples {
            value.set(Texels::decode_at(self.format, self.target.address, *index));
        }
    }

    fn store(&self) {
        for (index, value) in &self.samples {
            Texels::encode_at(self.format, self.target.address, *index, value.get());
        }
    }

    pub(super) fn get(&self, sample: usize) -> Value<Float4> {
        self.samples[sample].1.get()
    }

    /// Replaces what a sample holds, if `condition` holds.
    pub(super) fn replace(&self, sample: usize, condition: Expr<bool>, new: Value<Float4>, old: Value<Float4>) {
        self.samples[sample].1.set(condition.select::<Float4>(new, old));
    }
}
