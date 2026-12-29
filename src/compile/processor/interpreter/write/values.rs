//! Values, and the rows that hold them.

use super::Writer;
use crate::compile::processor::interpreter::memory::Memory;
use crate::compile::processor::interpreter::operations::Operations;
use crate::compile::processor::interpreter::{ComputeRow, FrameRow, Region, Slot, Step};
use crate::ir::*;

/// What a row holds that is the same in every workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FixedRow {
    /// Bits in all lanes, in elements of `size` bytes.
    Number {
        size: u32,
        bits: u64,
    },
    Address {
        region: Region,
        offset: u32,
    },
    /// The address of the buffer that a parameter is.
    Buffer(u32),
    Frame(FrameRow),
}

impl Writer<'_> {
    /// Rows of a context that are kept for what is the same in every workgroup, at most.
    const MOST_FIXED: usize = 1024;

    /// The row that holds this from the start on.
    pub(super) fn fixed(&mut self, row: FixedRow) -> Slot {
        if let Some(slot) = self.fixed.get(&row) {
            return *slot;
        }
        let (to, step) = match row {
            FixedRow::Number { size, bits } => {
                let to = self.slots.reserve_slot(size);
                (to, Step::Fill { to, size, bits })
            }
            FixedRow::Address { region, offset } => {
                let to = self.slots.reserve_slot(8);
                (to, Step::Address { to, region, offset })
            }
            FixedRow::Buffer(index) => {
                let address = self.argument(self.kernel.parameters[index as usize].offset());
                let (to, run) = (self.slots.reserve_slot(8), Memory::load(Scalar::U64, address.is_aligned));
                (to, Step::Load { run, to, mask: self.alive, address: Box::new(address) })
            }
            FixedRow::Frame(row) => {
                let to = self.slots.reserve_slot(4);
                (to, Step::ReadFrame { to, row })
            }
        };
        self.preparation.push(step);
        self.fixed.insert(row, to);
        self.fixed_slots.insert(to);
        to
    }

    /// The row that holds a number.
    pub(super) fn number(&mut self, size: u32, bits: u64) -> Slot {
        self.fixed(FixedRow::Number { size, bits })
    }

    /// The row of a value that was computed.
    pub(super) fn value(&self, id: ValueID) -> Slot {
        match self.values[id.0 as usize] {
            Some(slot) => slot,
            None => unreachable!("the validator checked that values are computed before they are used"),
        }
    }

    /// A slot for a value until its last use.
    pub(super) fn define(&mut self, id: ValueID) -> Slot {
        let last = self.uses.values[id.0 as usize].last;
        let slot = self.slots.take_until(Operations::held_size(self.kernel.scalar(id)), last);
        self.values[id.0 as usize] = Some(slot);
        slot
    }

    pub(super) fn operation(&mut self, id: ValueID, op: &Op) -> Result<(), String> {
        if let Some(slot) = self.existing(id, op) {
            self.values[id.0 as usize] = Some(slot);
            return Ok(());
        }
        if !self.is_fixed(op) {
            let to = self.define(id);
            return self.write_operation(id, op, to);
        }
        // Nobody writes the row a second time, so it is never free again.
        let to = self.slots.reserve_slot(Operations::held_size(self.kernel.scalar(id)));
        self.values[id.0 as usize] = Some(to);
        self.fixed_slots.insert(to);
        let before = self.steps.len();
        let result = self.write_operation(id, op, to);
        self.preparation.extend(self.steps.drain(before..));
        result
    }

    /// The row that holds the result of an operation already.
    fn existing(&mut self, id: ValueID, op: &Op) -> Option<Slot> {
        match op {
            Op::Constant(constant) => {
                Some(self.number(Operations::held_size(constant.scalar), Operations::held_bits(*constant)))
            }
            Op::Builtin(builtin) => self.builtin(*builtin),
            Op::LoadLocal { id: local, index: None } if self.uses.is_unchanged(*local, id, self.position) => {
                Some(self.locals[local.0 as usize])
            }
            _ => None,
        }
    }

    /// The row of a builtin that is the same for every workgroup.
    fn builtin(&mut self, builtin: Builtin) -> Option<Slot> {
        let size = self.kernel.workgroup;
        let row = match builtin {
            Builtin::GroupID(_) | Builtin::GroupsInRow => return None,
            Builtin::SubgroupSize => return Some(self.number(4, self.lanes as u64)),
            Builtin::SubgroupCount => {
                return Some(self.number(4, size.iter().product::<u32>().div_ceil(self.lanes) as u64));
            }
            Builtin::GroupCount(axis) => FrameRow::GroupCount(axis),
            Builtin::SubgroupID => FrameRow::SubgroupID,
            Builtin::Lane => FrameRow::Lane,
            Builtin::LocalID(axis) => {
                FrameRow::LocalID { below: size[..axis as usize].iter().product(), width: size[axis as usize] }
            }
            Builtin::VertexIndex | Builtin::InstanceIndex => {
                unreachable!("vertex shaders are parts of kernels for this backend")
            }
        };
        Some(self.fixed(FixedRow::Frame(row)))
    }

    /// Whether an operation gives the same in every workgroup.
    fn is_fixed(&self, op: &Op) -> bool {
        // (The builtins that have no fixed row differ.)
        if !op.is_pure() || matches!(op, Op::Builtin(_)) {
            return false;
        }
        let (mut is_fixed, mut op) = (self.fixed_slots.len() < Self::MOST_FIXED, *op);
        op.operands(&mut |value| is_fixed &= self.fixed_slots.contains(&self.value(*value)));
        is_fixed
    }

    /// Writes the steps for an operation whose result is not there yet.
    fn write_operation(&mut self, id: ValueID, op: &Op, to: Slot) -> Result<(), String> {
        let scalar_of = |value: &ValueID| self.kernel.scalar(*value);
        let scalar = scalar_of(&id);
        let same = self.divergence.is_uniform(id);
        match op {
            Op::Unary(op, a) => self.compute_values(Operations::unary(*op, scalar, same), to, &[*a]),
            Op::Binary(op, a, b) => self.compute_values(Operations::binary(*op, scalar, same), to, &[*a, *b]),
            Op::Compare(op, a, b) => {
                self.compute_values(Operations::compare(*op, scalar_of(a), same), to, &[*a, *b]);
            }
            Op::Select(condition, a, b) => {
                self.compute_values(Operations::select(scalar, same), to, &[*condition, *a, *b]);
            }
            Op::Fma(a, b, c) => self.compute_values(Operations::fma(scalar, same), to, &[*a, *b, *c]),
            Op::Cast(a) => self.compute_values(Operations::cast(scalar_of(a), scalar, same), to, &[*a]),
            Op::Bitcast(a) => self.compute_values(Operations::bitcast(scalar_of(a), scalar, same), to, &[*a]),
            Op::Dot4 { signed, a, b } => self.compute_values(Operations::dot4(*signed, same), to, &[*a, *b]),
            Op::Shuffle(a, lane) => {
                // There are more lanes in a row than in some subgroups.
                let (most, inside) = (self.number(4, self.lanes as u64 - 1), self.slots.take(4));
                self.compute(Operations::binary(BinaryOp::And, Scalar::U32, false), inside, &[self.value(*lane), most]);
                self.compute(Operations::shuffle(scalar), to, &[self.value(*a), inside]);
                self.slots.give(4, inside);
            }
            Op::Subgroup(op, a) => {
                self.compute(Operations::reduce(*op, scalar), to, &[self.value(*a), self.active]);
            }
            Op::Any(a) => self.compute(Operations::any(), to, &[self.value(*a), self.active]),
            Op::All(a) => self.compute(Operations::all(), to, &[self.value(*a), self.active]),
            Op::Builtin(Builtin::GroupID(axis)) => {
                self.steps.push(Step::ReadFrame { to, row: FrameRow::GroupID(*axis) });
            }
            Op::Builtin(Builtin::GroupsInRow) => self.steps.push(Step::ReadFrame { to, row: FrameRow::GroupsInRow }),
            Op::Argument(offset) => {
                let address = self.argument(*offset);
                self.load(to, scalar, address);
            }
            Op::Load(address) => {
                let address = self.buffer(address, scalar);
                self.load(to, scalar, address);
            }
            Op::LoadLocal { id, index: None } => {
                self.compute(Operations::copy(scalar), to, &[self.locals[id.0 as usize]]);
            }
            Op::LoadLocal { id, index: Some(index) } => {
                self.load(to, Operations::held(scalar), self.private(*id, *index));
            }
            Op::LoadShared { id, index } => self.load(to, scalar, self.shared(*id, *index, scalar)),
            Op::Atomic { op, place, value } => self.atomic(to, scalar, *op, place, *value)?,
            Op::CompareExchange { place, expected, value } => {
                self.compare_exchange(to, scalar, place, [*expected, *value])?;
            }
            Op::Constant(_) | Op::Builtin(_) => unreachable!("these have fixed rows"),
        }
        Ok(())
    }

    /// Computes a row from those of values.
    fn compute_values(&mut self, run: ComputeRow, to: Slot, from: &[ValueID]) {
        let from: Vec<_> = from.iter().map(|value| self.value(*value)).collect();
        self.compute(run, to, &from);
    }
}
