//! Makes steps of a kernel.
//!
//! `control` goes through the statements and keeps the masks, `values` finds a row for each value
//! and the function that computes it, `memory` makes addresses, and `slots` knows which part of
//! the context is free.

mod control;
mod memory;
mod slots;
mod values;

use super::operations::Operations;
use super::{ComputeRow, FrameRow, Interpreter, Region, Slot, Step};
use crate::compile::processor::analysis::{Divergence, Uses};
use crate::compile::processor::tiles::ProcessorTile;
use crate::ir::*;
use slots::Slots;
use std::collections::{HashMap, HashSet};
use values::FixedRow;

/// Where a jump goes, by its number in [`Writer::labels`].
#[derive(Clone, Copy)]
struct Label(u32);

/// A loop around the statement being written.
#[derive(Clone, Copy)]
struct Loop {
    next: Label,
    exit: Label,
    /// For loops that lanes leave at different times: the lanes that are still
    /// in the loop, and those that are still in this round.
    masks: Option<[Slot; 2]>,
}

/// Writes the steps of a kernel.
pub(super) struct Writer<'a> {
    kernel: &'a Kernel,
    divergence: Divergence<'a>,
    uses: Uses<'a>,
    lanes: u32,
    /// The position of the current statement, as [`Uses`] counts them.
    position: u32,
    /// What is done once for all workgroups that use the same context.
    preparation: Vec<Step>,
    /// What is done for each workgroup. Jumps go to labels until all are placed.
    steps: Vec<Step>,
    /// The steps that labels stand before.
    labels: Vec<u32>,
    slots: Slots,
    /// Rows that the preparation writes, by what is in them.
    fixed: HashMap<FixedRow, Slot>,
    /// All rows that the preparation writes, also those it computes from others.
    fixed_slots: HashSet<Slot>,
    values: Vec<Option<Slot>>,
    /// The row of each variable, or the address of the array.
    locals: Vec<Slot>,
    /// Addresses of shared arrays.
    shared: Vec<Slot>,
    /// Offsets in the context.
    tiles: Vec<u32>,
    loops: Vec<Loop>,
    /// The ends of the blocks around the current statement.
    ends: Vec<Label>,
    /// Lanes the current statement is for.
    active: Slot,
    /// Lanes that have not returned.
    alive: Slot,
    /// Whether all lanes of all subgroups exist.
    is_whole: bool,
}

impl<'a> Writer<'a> {
    /// Gives the steps of a kernel.
    pub fn write(kernel: &'a Kernel, lanes: u32) -> Result<Interpreter, String> {
        let invocations: u32 = kernel.workgroup.iter().product();
        let mut slots = Slots::default();
        let alive = slots.reserve_slot(1);
        let mut writer = Self {
            kernel,
            divergence: Divergence::of(kernel, lanes),
            uses: Uses::of(kernel),
            lanes,
            position: 0,
            preparation: Vec::new(),
            steps: Vec::new(),
            labels: Vec::new(),
            slots,
            fixed: HashMap::new(),
            fixed_slots: HashSet::new(),
            values: vec![None; kernel.values.len()],
            locals: Vec::new(),
            shared: Vec::new(),
            tiles: Vec::new(),
            loops: Vec::new(),
            ends: Vec::new(),
            active: alive,
            alive,
            is_whole: lanes as usize == Interpreter::LANES && invocations.is_multiple_of(lanes),
        };
        // Only lanes that return change it.
        let begin = if writer.divergence.returns_diverge() { &mut writer.steps } else { &mut writer.preparation };
        begin.push(Step::ReadFrame { to: alive, row: FrameRow::Exists });
        writer.declare();
        let end = writer.label();
        writer.ends.push(end);
        writer.block(&kernel.body)?;
        writer.place(end);
        writer.steps.push(Step::End);
        writer.preparation.push(Step::End);
        for step in &mut writer.steps {
            if let Step::Jump(to) | Step::JumpIfNone(_, to) | Step::JumpUnless(_, to) = step {
                *to = writer.labels[*to as usize];
            }
        }
        let Self { preparation, steps, slots, .. } = writer;
        Ok(Interpreter { preparation, steps, lanes, invocations, context_size: slots.size() })
    }

    /// Gives places to arrays, variables and tiles.
    fn declare(&mut self) {
        for offset in self.kernel.shared_offsets() {
            let start = self.fixed(FixedRow::Address { region: Region::Shared, offset });
            self.shared.push(start);
        }
        for local in &self.kernel.locals {
            let size = Operations::held_size(local.scalar);
            let slot = match local.length {
                None => {
                    let slot = self.slots.reserve_slot(size);
                    self.steps.push(Step::Fill { to: slot, size, bits: 0 });
                    slot
                }
                Some(length) => {
                    let offset = self.slots.reserve(length * size * Interpreter::LANES as u32);
                    self.fixed(FixedRow::Address { region: Region::Context, offset })
                }
            };
            self.locals.push(slot);
        }
        for tile in &self.kernel.tiles {
            self.tiles.push(self.slots.reserve(ProcessorTile::size(tile)));
        }
    }

    fn label(&mut self) -> Label {
        self.labels.push(0);
        Label(self.labels.len() as u32 - 1)
    }

    /// Lets a label stand before the next step.
    fn place(&mut self, label: Label) {
        self.labels[label.0 as usize] = self.steps.len() as u32;
    }

    fn compute(&mut self, run: ComputeRow, to: Slot, from: &[Slot]) {
        let from = std::array::from_fn(|i| from.get(i).copied().unwrap_or(from[0]));
        self.steps.push(Step::Compute { run, to, from });
    }
}
