//! Makes steps of a kernel.

mod control;
mod lifetimes;

use super::memory::{Memory, Place, Reach};
use super::operations::Operations;
use super::{Compute, Interpreter, Known, Slot, Start, Step};
use crate::compile::processor::analysis::{Analysis, Shape};
use crate::compile::processor::tile::ProcessorTile;
use crate::ir::*;
use lifetimes::Lifetimes;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Where a jump goes, by its number in [`Writer::labels`].
#[derive(Clone, Copy)]
struct Label(u32);

/// What is written after a statement.
#[derive(Clone, Copy, PartialEq)]
enum Next {
    /// The statement after it.
    Statement,
    /// Nothing: no lane comes to the end of the block.
    Nowhere,
}

/// A loop around the statement being written.
#[derive(Clone, Copy)]
struct Loop {
    next: Label,
    exit: Label,
    /// For loops that lanes leave at different times: the lanes that are still
    /// in the loop, and those that are still in this round.
    masks: Option<[Slot; 2]>,
}

/// Slots of a block that can be used again once the value in them is not used
/// any more, with the end of the last use.
type Expiring = BinaryHeap<Reverse<(u32, u32, u32)>>;

/// Writes the steps of a kernel.
pub(super) struct Writer<'a> {
    kernel: &'a Kernel,
    analysis: Analysis<'a>,
    lifetimes: Lifetimes,
    lanes: u32,
    position: u32,
    /// What is done once for all workgroups that use the same context.
    fixed: Vec<Step>,
    /// What is done before everything else in each workgroup.
    first: Vec<Step>,
    steps: Vec<Step>,
    /// The steps that labels stand before.
    labels: Vec<u32>,
    /// Bytes of the context so far.
    size: u32,
    /// Free slots for elements of each size.
    free: HashMap<u32, Vec<Slot>>,
    constants: HashMap<(u32, u64), Slot>,
    starts: HashMap<(u8, u32), Slot>,
    parameters: HashMap<u32, Slot>,
    builtins: HashMap<Builtin, Slot>,
    values: Vec<Option<Slot>>,
    /// Rows that hold the same in every workgroup, and are written before the
    /// first.
    steady: HashSet<Slot>,
    /// The row of each variable, or the address of the array.
    locals: Vec<Slot>,
    /// Addresses of shared arrays.
    shared: Vec<Slot>,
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
    /// Gives the steps that prepare a context, those of the kernel, and the bytes
    /// of context they need.
    pub fn write(kernel: &'a Kernel, lanes: u32) -> Result<(Vec<Step>, Vec<Step>, u32), String> {
        let invocations: u32 = kernel.workgroup.iter().product();
        let mut writer = Self {
            kernel,
            analysis: Analysis::new(kernel, lanes),
            lifetimes: Lifetimes::of(kernel),
            lanes,
            position: 0,
            fixed: Vec::new(),
            first: Vec::new(),
            steps: Vec::new(),
            labels: Vec::new(),
            size: 0,
            free: HashMap::new(),
            constants: HashMap::new(),
            starts: HashMap::new(),
            parameters: HashMap::new(),
            builtins: HashMap::new(),
            values: vec![None; kernel.values.len()],
            steady: HashSet::new(),
            locals: Vec::new(),
            shared: Vec::new(),
            tiles: Vec::new(),
            loops: Vec::new(),
            ends: Vec::new(),
            active: Slot(0),
            alive: Slot(0),
            is_whole: lanes as usize == Interpreter::LANES && invocations.is_multiple_of(lanes),
        };
        writer.alive = writer.new_slot(1);
        writer.active = writer.alive;
        // Only lanes that return change it.
        let begins = if writer.analysis.returns_diverge() { &mut writer.first } else { &mut writer.fixed };
        begins.push(Step::Know { to: writer.alive, what: Known::Exists });
        writer.declare();
        let end = writer.label();
        writer.ends.push(end);
        writer.block(&kernel.body)?;
        writer.place(end);
        writer.steps.push(Step::End);
        let (offset, mut steps) = (writer.first.len() as u32, writer.first);
        steps.append(&mut writer.steps);
        for step in &mut steps {
            if let Step::Jump(to) | Step::JumpIfNone(_, to) | Step::JumpUnless(_, to) = step {
                *to = writer.labels[*to as usize] + offset;
            }
        }
        writer.fixed.push(Step::End);
        Ok((writer.fixed, steps, writer.size))
    }

    fn declare(&mut self) {
        let mut offset = 0;
        for array in &self.kernel.shared {
            let start = self.start(Start::Shared, offset);
            self.shared.push(start);
            offset += (array.length * array.scalar.size()).next_multiple_of(16);
        }
        for local in &self.kernel.locals {
            let size = Operations::held_size(local.scalar);
            let slot = match local.length {
                None => {
                    let slot = self.new_slot(size);
                    self.first.push(Step::Fill { to: slot, size, bits: 0 });
                    slot
                }
                Some(length) => {
                    let array = self.reserve(length * size * Interpreter::LANES as u32);
                    self.start(Start::Context, array)
                }
            };
            self.locals.push(slot);
        }
        for tile in &self.kernel.tiles {
            let offset = self.reserve(ProcessorTile::size(tile));
            self.tiles.push(offset);
        }
    }

    fn reserve(&mut self, bytes: u32) -> u32 {
        let offset = self.size;
        self.size = (offset + bytes).next_multiple_of(64);
        offset
    }

    /// A slot that was never used.
    fn new_slot(&mut self, size: u32) -> Slot {
        Slot(self.reserve(size * Interpreter::LANES as u32))
    }

    fn slot(&mut self, size: u32) -> Slot {
        self.free.get_mut(&size).and_then(Vec::pop).unwrap_or_else(|| self.new_slot(size))
    }

    fn give(&mut self, size: u32, slot: Slot) {
        self.free.entry(size).or_default().push(slot);
    }

    /// A row that holds a constant from the start on.
    fn number(&mut self, size: u32, bits: u64) -> Slot {
        if let Some(slot) = self.constants.get(&(size, bits)) {
            return *slot;
        }
        let slot = self.new_slot(size);
        self.fixed.push(Step::Fill { to: slot, size, bits });
        self.constants.insert((size, bits), slot);
        self.steady.insert(slot);
        slot
    }

    /// A row that holds an address from the start on.
    fn start(&mut self, start: Start, offset: u32) -> Slot {
        if let Some(slot) = self.starts.get(&(start as u8, offset)) {
            return *slot;
        }
        let slot = self.new_slot(8);
        self.fixed.push(Step::Address { to: slot, start, offset });
        self.starts.insert((start as u8, offset), slot);
        slot
    }

    /// The row with the address of a buffer, which is read at the start.
    fn parameter(&mut self, index: u32) -> Slot {
        if let Some(slot) = self.parameters.get(&index) {
            return *slot;
        }
        let place = self.argument(self.kernel.parameters[index as usize].offset());
        let (slot, mask) = (self.new_slot(8), self.alive);
        self.fixed.push(Step::Load { run: Memory::load(Scalar::U64, place.is_aligned), to: slot, mask, place });
        self.parameters.insert(index, slot);
        self.steady.insert(slot);
        slot
    }

    fn argument(&mut self, offset: u32) -> Box<Place> {
        let (root, index) = (self.start(Start::Arguments, 0), self.number(4, 0));
        Box::new(Place {
            root,
            base: None,
            index,
            bound: None,
            stride: 0,
            offset,
            apart: 0,
            reach: Reach::Same,
            is_aligned: true,
        })
    }

    fn value(&self, id: ValueID) -> Slot {
        match self.values[id.0 as usize] {
            Some(slot) => slot,
            None => unreachable!("the validator checked that values are computed before they are used"),
        }
    }

    fn label(&mut self) -> Label {
        self.labels.push(0);
        Label(self.labels.len() as u32 - 1)
    }

    fn place(&mut self, label: Label) {
        self.labels[label.0 as usize] = self.steps.len() as u32;
    }

    fn compute(&mut self, run: Compute, to: Slot, from: &[Slot]) {
        let from = std::array::from_fn(|i| from.get(i).copied().unwrap_or(from[0]));
        self.steps.push(Step::Compute { run, to, from });
    }

    /// The type that a private array or variable has in the context.
    const fn held(scalar: Scalar) -> Scalar {
        match scalar {
            Scalar::F16 => Scalar::F32,
            other => other,
        }
    }

    fn address(&mut self, address: &Address, scalar: Scalar) -> Box<Place> {
        let is_same = |value: Option<ValueID>| value.is_none_or(|v| self.analysis.shape(v) == Shape::Uniform);
        let pointer = match address.root {
            Root::Pointer(pointer) => Some(pointer),
            Root::Parameter(_) => None,
        };
        let has_one_start = is_same(pointer) && is_same(address.base) && is_same(address.bound);
        let reach = match self.analysis.shape(address.index) {
            Shape::Uniform if has_one_start => Reach::Same,
            Shape::Linear(1) if has_one_start && address.stride == scalar.size() => Reach::Row,
            _ => Reach::Lanes,
        };
        let root = match address.root {
            Root::Pointer(pointer) => self.value(pointer),
            Root::Parameter(index) => self.parameter(index),
        };
        Box::new(Place {
            root,
            base: address.base.map(|base| self.value(base)),
            index: self.value(address.index),
            bound: address.bound.map(|bound| self.value(bound)),
            stride: address.stride,
            offset: address.offset,
            apart: 0,
            reach,
            is_aligned: pointer.is_none(),
        })
    }

    fn shared(&mut self, id: SharedID, index: ValueID, scalar: Scalar) -> Box<Place> {
        let reach = match self.analysis.shape(index) {
            Shape::Uniform => Reach::Same,
            Shape::Linear(1) => Reach::Row,
            _ => Reach::Lanes,
        };
        let (root, index) = (self.shared[id.0 as usize], self.value(index));
        Box::new(Place {
            root,
            base: None,
            index,
            bound: None,
            stride: scalar.size(),
            offset: 0,
            apart: 0,
            reach,
            is_aligned: true,
        })
    }

    /// An element of a private array: a row of them for each index.
    fn private(&mut self, id: LocalID, index: ValueID) -> Box<Place> {
        let size = Operations::held_size(self.kernel.locals[id.0 as usize].scalar);
        let reach = if self.analysis.shape(index) == Shape::Uniform { Reach::WholeRow } else { Reach::Lanes };
        let (root, index) = (self.locals[id.0 as usize], self.value(index));
        let stride = size * Interpreter::LANES as u32;
        Box::new(Place {
            root,
            base: None,
            index,
            bound: None,
            stride,
            offset: 0,
            apart: size,
            reach,
            is_aligned: true,
        })
    }

    fn store(&mut self, place: Box<Place>, value: ValueID) {
        let run = Memory::store(self.kernel.scalar(value), place.is_aligned);
        self.steps.push(Step::Store { run, from: self.value(value), mask: self.active, place });
    }

    fn atomic_place(&mut self, place: &MemoryPlace, scalar: Scalar) -> Result<Box<Place>, String> {
        let place = match place {
            MemoryPlace::Buffer(address) => self.address(address, scalar),
            MemoryPlace::Shared { id, index } => self.shared(*id, *index, scalar),
        };
        // (Processors with 32 bits align some types to fewer bytes than they have.)
        if !(place.stride | place.offset).is_multiple_of(scalar.size()) {
            return Err(format!("an atomic {scalar:?} does not lie at a multiple of its size"));
        }
        Ok(place)
    }

    fn operation(&mut self, id: ValueID, op: &Op, expiring: &mut Expiring) -> Result<(), String> {
        let scalar = self.kernel.scalar(id);
        // What is there already.
        let known = match op {
            Op::Constant(constant) => {
                Some(self.number(Operations::held_size(scalar), Operations::held_bits(*constant)))
            }
            Op::Builtin(builtin) => self.builtin(*builtin),
            Op::LoadLocal { id: local, index: None } if self.lifetimes.keeps(*local, id, self.position) => {
                Some(self.locals[local.0 as usize])
            }
            _ => None,
        };
        if known.is_some() {
            self.values[id.0 as usize] = known;
            return Ok(());
        }
        if self.is_steady(op) {
            // It is never free again, as nobody writes it a second time.
            let to = self.new_slot(Operations::held_size(scalar));
            self.values[id.0 as usize] = Some(to);
            self.steady.insert(to);
            let before = self.steps.len();
            let result = self.work_out(id, op, to);
            self.fixed.extend(self.steps.drain(before..));
            return result;
        }
        let to = self.define(id, expiring);
        self.work_out(id, op, to)
    }

    /// Whether an operation gives the same in every workgroup.
    fn is_steady(&self, op: &Op) -> bool {
        /// Rows of a context that are kept for this, at most.
        const MOST: usize = 1024;
        // (The builtins that are not there already differ.)
        if !op.is_pure() || matches!(op, Op::Builtin(_)) {
            return false;
        }
        let (mut is_steady, mut op) = (self.steady.len() < MOST, *op);
        op.operands(&mut |value| is_steady &= self.steady.contains(&self.value(*value)));
        is_steady
    }

    /// Writes the steps for an operation whose result is not there yet.
    fn work_out(&mut self, id: ValueID, op: &Op, to: Slot) -> Result<(), String> {
        let scalar = self.kernel.scalar(id);
        let same = self.analysis.shape(id) == Shape::Uniform;
        let mask = self.active;
        let (run, from): (Compute, &[ValueID]) = match op {
            Op::Unary(op, a) => (Operations::unary(*op, scalar, same), &[*a]),
            Op::Binary(op, a, b) => (Operations::binary(*op, scalar, same), &[*a, *b]),
            Op::Compare(op, a, b) => (Operations::compare(*op, self.kernel.scalar(*a), same), &[*a, *b]),
            Op::Select(condition, a, b) => (Operations::select(scalar, same), &[*condition, *a, *b]),
            Op::Fma(a, b, c) => (Operations::fma(scalar, same), &[*a, *b, *c]),
            Op::Cast(a) => (Operations::cast(self.kernel.scalar(*a), scalar, same), &[*a]),
            Op::Bitcast(a) => (Operations::bitcast(self.kernel.scalar(*a), scalar, same), &[*a]),
            Op::Dot4 { signed, a, b } => (Operations::dot4(*signed, same), &[*a, *b]),
            Op::Shuffle(a, lane) => {
                // There are more lanes in a row than in some subgroups.
                let (most, inside) = (self.number(4, self.lanes as u64 - 1), self.slot(4));
                self.compute(Operations::binary(BinaryOp::And, Scalar::U32, false), inside, &[self.value(*lane), most]);
                self.compute(Operations::shuffle(scalar), to, &[self.value(*a), inside]);
                self.give(4, inside);
                return Ok(());
            }
            Op::LoadLocal { id, index: None } => {
                self.compute(Operations::copy(scalar), to, &[self.locals[id.0 as usize]]);
                return Ok(());
            }
            Op::Subgroup(op, a) => {
                self.compute(Operations::reduce(*op, scalar), to, &[self.value(*a), mask]);
                return Ok(());
            }
            Op::Any(a) | Op::All(a) => {
                let run = if matches!(op, Op::Any(_)) { Operations::any() } else { Operations::all() };
                self.compute(run, to, &[self.value(*a), mask]);
                return Ok(());
            }
            Op::Builtin(Builtin::GroupID(axis)) => {
                self.steps.push(Step::Know { to, what: Known::Group(*axis) });
                return Ok(());
            }
            Op::Builtin(_) => unreachable!("these are there already"),
            Op::Load(address) => {
                let place = self.address(address, scalar);
                self.steps.push(Step::Load { run: Memory::load(scalar, place.is_aligned), to, mask, place });
                return Ok(());
            }
            Op::Argument(offset) => {
                let place = self.argument(*offset);
                self.steps.push(Step::Load { run: Memory::load(scalar, place.is_aligned), to, mask, place });
                return Ok(());
            }
            Op::LoadLocal { id, index: Some(index) } => {
                let place = self.private(*id, *index);
                self.steps.push(Step::Load {
                    run: Memory::load(Self::held(scalar), place.is_aligned),
                    to,
                    mask,
                    place,
                });
                return Ok(());
            }
            Op::LoadShared { id, index } => {
                let place = self.shared(*id, *index, scalar);
                self.steps.push(Step::Load { run: Memory::load(scalar, place.is_aligned), to, mask, place });
                return Ok(());
            }
            Op::Atomic { op, place, value } => {
                let place = self.atomic_place(place, scalar)?;
                let run = Memory::atomic(*op, scalar).ok_or_else(|| format!("no atomic {op:?} of {scalar:?}"))?;
                self.steps.push(Step::Atomic { run, to, mask, place, with: [self.value(*value); 2] });
                return Ok(());
            }
            Op::CompareExchange { place, expected, value } => {
                let place = self.atomic_place(place, scalar)?;
                let run = Memory::compare_exchange(scalar).ok_or_else(|| format!("no exchange of {scalar:?}"))?;
                let with = [self.value(*value), self.value(*expected)];
                self.steps.push(Step::Atomic { run, to, mask, place, with });
                return Ok(());
            }
            Op::Constant(_) => unreachable!("it is there already"),
        };
        let from: Vec<_> = from.iter().map(|value| self.value(*value)).collect();
        self.compute(run, to, &from);
        Ok(())
    }

    /// The row of something that is the same for every workgroup.
    fn builtin(&mut self, builtin: Builtin) -> Option<Slot> {
        if let Some(slot) = self.builtins.get(&builtin) {
            return Some(*slot);
        }
        let size = self.kernel.workgroup;
        let what = match builtin {
            Builtin::GroupID(_) => return None,
            Builtin::SubgroupSize => return Some(self.number(4, self.lanes as u64)),
            Builtin::SubgroupCount => {
                return Some(self.number(4, size.iter().product::<u32>().div_ceil(self.lanes) as u64));
            }
            Builtin::GroupsInRow => return Some(self.number(4, 1)),
            Builtin::GroupCount(axis) => Known::Count(axis),
            Builtin::SubgroupID => Known::Subgroup,
            Builtin::Lane => Known::Lane,
            Builtin::LocalID(axis) => {
                Known::Position { below: size[..axis as usize].iter().product(), width: size[axis as usize] }
            }
            Builtin::VertexIndex | Builtin::InstanceIndex => {
                unreachable!("vertex shaders are parts of kernels for this backend")
            }
        };
        let to = self.new_slot(4);
        self.fixed.push(Step::Know { to, what });
        self.builtins.insert(builtin, to);
        self.steady.insert(to);
        Some(to)
    }
}
