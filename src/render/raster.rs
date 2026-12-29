//! Rendering with kernels, for devices without hardware for it.
//!
//! A pass takes these steps. The host records them, and what happens on the device is written
//! beside the function that records it.
//!
//! 1. `target` **clears** the targets.
//! 2. `batch` divides draws into **batches** by the memory that triangles take, and merges small draws
//!    that only differ in their arguments into one batch.
//! 3. Each batch runs two kernels, and `scratch` is the memory between them:
//!    - `setup` has an invocation for each triangle. It runs the vertex shader for its corners,
//!      computes its edge functions (`edges`), and marks it in the **masks** of the columns and
//!      rows of 8x8 tiles that it may touch (`masks`).
//!    - `fill` has a workgroup for each tile. It **searches** for the triangles that both the tile's
//!      column and its row have (`search`), goes through them in order, and **shades** its pixels for
//!      each: coverage, depth, fragment shader (`shade`) and blending (`blend`). Colours stay in
//!      registers until the tile is done.
//! 4. `target` **resolves** samples.
//!
//! `shader` makes the shaders of the user a part of these kernels.

mod batch;
mod blend;
mod edges;
mod fill;
mod masks;
mod merge;
mod scratch;
mod search;
mod setup;
mod shade;
mod shader;
mod target;

use super::attachments::Attachments;
use super::draw::RecordedDraw;
use crate::backend::PipelineState;
use crate::buffer::Buffer;
use crate::commands::{Commands, Dispatch};
use crate::device::{BackendKind, Device};
use crate::error::Result;
use crate::invocation::Invocation;
use crate::render::Load;
use batch::{Batch, Source};
use masks::Masks;
use scratch::Scratch;
use target::TargetMemory;

/// Draws triangles with compute kernels.
pub struct Rasterizer<'a> {
    commands: &'a mut Commands,
    device: Device,
    attachments: &'a Attachments,
    /// The colour targets, and then the one for depth.
    targets: Vec<TargetMemory>,
    scratch: Option<Scratch>,
}

impl<'a> Rasterizer<'a> {
    pub fn record(commands: &'a mut Commands, attachments: &'a Attachments, draws: Vec<RecordedDraw>) -> Result<()> {
        let Attachments { colors, depth, samples, .. } = attachments;
        for color in colors {
            if let Load::Clear(value) = color.load {
                TargetMemory::clear(commands, &color.texture, color.level, color.layer, value)?;
            }
        }
        if let Some((texture, Load::Clear(value))) = depth {
            TargetMemory::clear(commands, texture, 0, 0, [*value, 0.0, 0.0, 0.0])?;
        }

        let targets = colors.iter().map(|color| (&color.texture, color.level, color.layer));
        let targets = targets.chain(depth.iter().map(|(texture, _)| (texture, 0, 0)));
        let targets = targets.map(|(texture, level, layer)| TargetMemory::new(texture, level, layer));
        let mut rasterizer = Self {
            device: commands.device().clone(),
            commands,
            attachments,
            targets: targets.collect::<Result<_>>()?,
            scratch: None,
        };
        rasterizer.draw_all(draws)?;

        let Self { commands, targets, .. } = rasterizer;
        for (color, target) in colors.iter().zip(&targets) {
            if let Some(resolve) = &color.resolve {
                target.resolve(commands, *samples, resolve)?;
            }
        }
        Ok(())
    }

    /// Records the kernels that draw a batch of `count` triangles.
    fn draw_batch(&mut self, pipeline: &Pipeline, batch: Batch, count: u32, source: &Source) -> Result<()> {
        let scratch = Scratch::with_room(&self.device, self.scratch.as_ref(), &batch, count, pipeline.varyings)?;
        let commands = &mut *self.commands;
        let masks = Buffer::<u32>::from_memory(&self.device, scratch.masks.clone(), batch.mask_words() as usize);
        commands.fill_bytes(scratch.masks.clone(), 0, masks.size(), 0);
        commands.dispatch(pipeline.setup(batch, count, source, &scratch), count)?;
        let extent = Self::measures(self.device.info().backend)
            .then(|| Buffer::from_memory(&self.device, scratch.extent.clone(), Masks::EXTENT as usize));
        let tiles = match &extent {
            Some(extent) => {
                commands.dispatch(Masks::measure(batch, &masks, extent), 1)?;
                Dispatch::Indirect(extent.clone())
            }
            None => Dispatch::Groups([batch.tiles.0[2], batch.tiles.0[3], 1]),
        };
        commands.dispatch(pipeline.fill(batch, count, source, &scratch, extent.as_ref(), &self.targets), tiles)?;
        self.scratch = Some(scratch);
        Ok(())
    }

    /// Whether only the tiles between the outermost marks are filled. Their
    /// number is known when setup is done, which costs a processor nothing. The
    /// streams of CUDA and HIP would have to wait for it.
    fn measures(backend: BackendKind) -> bool {
        backend == BackendKind::CPU
    }
}

/// The shaders and the state that the kernels of a batch are made for.
#[derive(Clone)]
struct Pipeline {
    vertex: Invocation,
    fragment: Invocation,
    state: PipelineState,
    indexed: bool,
    /// Numbers that the vertex shader passes on.
    varyings: u32,
    /// Whether a batch has several draws ([`Source::Merged`]).
    merged: bool,
}

impl Pipeline {
    fn new(device: &Device, attachments: &Attachments, draw: RecordedDraw, merged: bool) -> Result<Self> {
        let state = attachments.pipeline_state(draw.state);
        let varyings = device.pair(&draw.vertex, &draw.fragment, &state)?.varyings;
        let indexed = draw.is_indexed();
        Ok(Self { vertex: draw.vertex, fragment: draw.fragment, state, indexed, varyings, merged })
    }
}
