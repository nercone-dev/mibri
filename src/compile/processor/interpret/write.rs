use super::super::analysis::{Analysis, Shape};
use super::super::tile::ProcessorTile;
use super::memory::{Memory, Place, Reach};
use super::operations::Operations;
use super::{Compute, Interpreter, Known, Slot, Start, Step};
use crate::ir::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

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

/// How long values are used. Statements are counted in the order they are
/// written in.
struct Lifetimes {
    /// The end of the last statement that uses the value, among those of the
    /// block it was computed in: what is in a loop runs again.
    last: Vec<u32>,
    /// Blocks around the statement that computes the value.
    depth: Vec<usize>,
    /// Where each variable is written.
    stores: Vec<Vec<u32>>,
    /// Uses inside of the statements around the current one, whose end is not
    /// known yet, by the depth of that statement.
    inside: Vec<Vec<ValueID>>,
    position: u32,
}

impl Lifetimes {
    fn of(kernel: &Kernel) -> Self {
        let mut lifetimes = Self {
            last: vec![0; kernel.values.len()],
            depth: vec![0; kernel.values.len()],
            stores: vec![Vec::new(); kernel.locals.len()],
            inside: Vec::new(),
            position: 0,
        };
        lifetimes.block(&kernel.body);
        lifetimes
    }

    fn used(&mut self, value: ValueID) {
        self.last[value.0 as usize] = self.position;
        let depth = self.depth[value.0 as usize];
        if depth + 1 < self.inside.len() {
            self.inside[depth].push(value);
        }
    }

    fn defined(&mut self, value: ValueID) {
        self.depth[value.0 as usize] = self.inside.len() - 1;
    }

    fn block(&mut self, block: &Block) {
        self.inside.push(Vec::new());
        self.statements(block);
        self.inside.pop();
    }

    fn statements(&mut self, block: &Block) {
        let mut operands = Vec::new();
        for statement in block {
            self.position += 1;
            operands.clear();
            statement.collect_operands(&mut operands);
            operands.iter().for_each(|value| self.used(*value));
            match statement {
                Statement::Let(id, _) => self.defined(*id),
                Statement::StoreLocal { id, .. } => self.stores[id.0 as usize].push(self.position),
                Statement::If { then, otherwise, .. } => {
                    self.block(then);
                    self.block(otherwise);
                }
                // The end is compared in every round.
                Statement::For { index, end, body, .. } => {
                    self.defined(*index);
                    self.block(body);
                    self.used(*end);
                }
                // The body sees the values of the head, so both are one block.
                Statement::While { head, condition, body } => {
                    self.inside.push(Vec::new());
                    self.statements(head);
                    self.position += 1;
                    self.used(*condition);
                    self.statements(body);
                    self.inside.pop();
                }
                _ => {}
            }
            let depth = self.inside.len() - 1;
            for value in std::mem::take(&mut self.inside[depth]) {
                self.last[value.0 as usize] = self.position;
            }
        }
    }

    /// Whether a variable keeps what it holds now, at `position`, as long as
    /// the value is used that was read from it.
    fn keeps(&self, variable: LocalID, value: ValueID, position: u32) -> bool {
        let stores = &self.stores[variable.0 as usize];
        let next = stores.partition_point(|store| *store <= position);
        stores.get(next).is_none_or(|store| *store > self.last[value.0 as usize])
    }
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

    // Slots.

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
        self.fixed.push(Step::Load { run: Memory::load(Scalar::U64), to: slot, mask, place });
        self.parameters.insert(index, slot);
        slot
    }

    fn argument(&mut self, offset: u32) -> Box<Place> {
        let (root, index) = (self.start(Start::Arguments, 0), self.number(4, 0));
        Box::new(Place { root, base: None, index, bound: None, stride: 0, offset, apart: 0, reach: Reach::Same })
    }

    fn value(&self, id: ValueID) -> Slot {
        match self.values[id.0 as usize] {
            Some(slot) => slot,
            None => unreachable!("the validator checked that values are computed before they are used"),
        }
    }

    // Labels.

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

    // Statements.

    /// Writes a block.
    fn block(&mut self, block: &Block) -> Result<Next, String> {
        let mut expiring = Expiring::new();
        let next = self.statements(block, &mut expiring)?;
        self.expire(&mut expiring, u32::MAX);
        Ok(next)
    }

    fn expire(&mut self, expiring: &mut Expiring, position: u32) {
        while let Some(Reverse((last, size, slot))) = expiring.peek().copied()
            && last <= position
        {
            expiring.pop();
            self.give(size, Slot(slot));
        }
    }

    fn statements(&mut self, block: &Block, expiring: &mut Expiring) -> Result<Next, String> {
        for (index, statement) in block.iter().enumerate() {
            self.position += 1;
            if self.statement(statement, expiring)? == Next::Nowhere {
                // Positions go on after what is left out.
                block[index + 1..].iter().for_each(|statement| self.position += Self::length(statement));
                return Ok(Next::Nowhere);
            }
            self.expire(expiring, self.position);
        }
        Ok(Next::Statement)
    }

    /// The positions that a statement takes.
    fn length(statement: &Statement) -> u32 {
        let own = if matches!(statement, Statement::While { .. }) { 2 } else { 1 };
        own + statement.blocks().into_iter().flatten().flatten().map(Self::length).sum::<u32>()
    }

    /// A slot for a value until its last use.
    fn define(&mut self, id: ValueID, expiring: &mut Expiring) -> Slot {
        let size = Operations::held_size(self.kernel.scalar(id));
        let slot = self.slot(size);
        expiring.push(Reverse((self.lifetimes.last[id.0 as usize], size, slot.0)));
        self.values[id.0 as usize] = Some(slot);
        slot
    }

    fn statement(&mut self, statement: &Statement, expiring: &mut Expiring) -> Result<Next, String> {
        match statement {
            Statement::Let(id, op) => self.operation(*id, op, expiring)?,
            Statement::Store { address, value } => {
                let place = self.address(address, self.kernel.scalar(*value));
                self.store(place, *value);
            }
            Statement::StoreLocal { id, index: None, value } => {
                let (to, value) = (self.locals[id.0 as usize], self.value(*value));
                let scalar = self.kernel.locals[id.0 as usize].scalar;
                let is_everyone = self.is_whole && self.active == self.alive && !self.analysis.returns_diverge();
                if is_everyone || !self.analysis.is_local_varying(*id) || self.analysis.is_whole_store(statement) {
                    self.compute(Operations::copy(scalar), to, &[value]);
                } else {
                    self.compute(Operations::merge(scalar), to, &[value, self.active]);
                }
            }
            Statement::StoreLocal { id, index: Some(index), value } => {
                let place = self.private(*id, *index);
                let run = Memory::store(Self::held(self.kernel.scalar(*value)));
                self.steps.push(Step::Store { run, from: self.value(*value), mask: self.active, place });
            }
            Statement::StoreShared { id, index, value } => {
                let place = self.shared(*id, *index, self.kernel.scalar(*value));
                self.store(place, *value);
            }
            Statement::If { condition, then, otherwise } => {
                let next = self.branch(*condition, then, otherwise)?;
                return Ok(self.after(statement, next));
            }
            Statement::For { index, start, end, body } => {
                self.count(statement, [*index, *start, *end], body, expiring)?;
                return Ok(self.after(statement, Next::Statement));
            }
            Statement::While { head, condition, body } => {
                self.repeat(statement, head, *condition, body)?;
                return Ok(self.after(statement, Next::Statement));
            }
            Statement::Break | Statement::Continue => self.leave_loop(matches!(statement, Statement::Break)),
            Statement::Return => self.leave_kernel(),
            Statement::Barrier => self.steps.push(Step::Barrier),
            Statement::Texture(..) | Statement::StoreTexture { .. } | Statement::Discard => {
                return Err("textures are memory for this backend, and shaders are parts of kernels".to_owned());
            }
            Statement::TileZero(tile) => {
                let kind = &self.kernel.tiles[tile.0 as usize];
                let elements = kind.rows() * kind.columns();
                self.steps.push(Step::ClearTile { tile: self.tiles[tile.0 as usize], elements });
            }
            Statement::TileLoad { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, true);
            }
            Statement::TileStore { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, false);
            }
            Statement::TileMultiply { accumulator, a, b } => {
                let run = ProcessorTile::multiply(&self.kernel.tiles[accumulator.0 as usize].shape);
                let tiles = [accumulator, a, b].map(|tile| self.tiles[tile.0 as usize]);
                self.steps.push(Step::MultiplyTiles { run, tiles });
            }
        }
        let leaves = matches!(statement, Statement::Break | Statement::Continue | Statement::Return);
        Ok(if leaves { Next::Nowhere } else { Next::Statement })
    }

    fn move_tile(&mut self, id: TileID, place: &MemoryPlace, stride: ValueID, transposed: bool, is_load: bool) {
        let kind = &self.kernel.tiles[id.0 as usize];
        let place = match place {
            MemoryPlace::Buffer(address) => self.address(address, kind.scalar()),
            MemoryPlace::Shared { id, index } => self.shared(*id, *index, kind.scalar()),
        };
        let run = ProcessorTile::transfer(kind, is_load, transposed);
        self.steps.push(Step::MoveTile { run, tile: self.tiles[id.0 as usize], place, stride: self.value(stride) });
    }

    // Lanes that go different ways.

    fn leave_loop(&mut self, is_break: bool) {
        let Some(Loop { next, exit, masks }) = self.loops.last().copied() else { return };
        let Some([running, round]) = masks else {
            return self.steps.push(Step::Jump(if is_break { exit } else { next }.0));
        };
        let masks = [round, running];
        self.retire(&masks[..if is_break { 2 } else { 1 }]);
        self.leave_block();
    }

    fn leave_kernel(&mut self) {
        if !self.analysis.returns_diverge() {
            return self.steps.push(Step::End);
        }
        let masks: Vec<_> = self.loops.iter().filter_map(|l| l.masks).flatten().chain([self.alive]).collect();
        self.retire(&masks);
        self.leave_block();
    }

    fn leave_block(&mut self) {
        if let Some(end) = self.ends.last() {
            self.steps.push(Step::Jump(end.0));
        }
    }

    /// Takes the active lanes out of masks. The mask of the active lanes, which
    /// may be one of them, is the last.
    fn retire(&mut self, masks: &[Slot]) {
        let is_active = |mask: &&Slot| **mask == self.active;
        let others: Vec<_> =
            masks.iter().filter(|mask| !is_active(mask)).chain(masks.iter().filter(is_active)).collect();
        for mask in others {
            // (No row may be read and written at once.)
            let rest = self.slot(1);
            self.compute(Operations::without(), rest, &[*mask, self.active]);
            self.compute(Operations::copy(Scalar::Bool), *mask, &[rest]);
            self.give(1, rest);
        }
    }

    /// Keeps the lanes of the active ones that are in `others`, too.
    fn keep(&mut self, mask: Slot, others: Slot) {
        if mask != others {
            let both = self.slot(1);
            self.compute(Operations::both(), both, &[mask, others]);
            self.compute(Operations::copy(Scalar::Bool), mask, &[both]);
            self.give(1, both);
        }
    }

    /// Finds out which lanes are still there after a statement that some may
    /// have left the block in.
    fn after(&mut self, statement: &Statement, next: Next) -> Next {
        if next == Next::Nowhere {
            return next;
        }
        let staying = match self.loops.last() {
            Some(innermost) => innermost.masks.map(|[_, round]| round),
            None => self.analysis.returns_diverge().then_some(self.alive),
        };
        if let Some(staying) = staying.filter(|_| Analysis::leaves(statement, false)) {
            // Who left is gone for all blocks up to the loop, so they can share
            // the mask.
            self.keep(self.active, staying);
            if let Some(end) = self.ends.last() {
                self.steps.push(Step::JumpIfNone(self.active, end.0));
            }
        }
        Next::Statement
    }

    /// Writes a block for the lanes in `active`, which ends before `end`.
    fn nested(&mut self, block: &Block, active: Slot, end: Label) -> Result<Next, String> {
        let before = std::mem::replace(&mut self.active, active);
        self.ends.push(end);
        let next = self.block(block);
        self.ends.pop();
        self.active = before;
        next
    }

    fn branch(&mut self, condition: ValueID, then: &Block, otherwise: &Block) -> Result<Next, String> {
        let (second, merge) = (self.label(), self.label());
        let test = self.value(condition);
        if self.analysis.shape(condition) == Shape::Uniform {
            self.steps.push(Step::JumpUnless(test, second.0));
            let first = self.nested(then, self.active, if otherwise.is_empty() { second } else { merge })?;
            // (Also if nobody comes to the end: that of a block inside may be here.)
            if !otherwise.is_empty() {
                self.steps.push(Step::Jump(merge.0));
            }
            self.place(second);
            let last = self.nested(otherwise, self.active, merge)?;
            self.place(merge);
            let is_left = first == Next::Nowhere && last == Next::Nowhere;
            return Ok(if is_left { Next::Nowhere } else { Next::Statement });
        }
        let yes = self.slot(1);
        self.compute(Operations::both(), yes, &[self.active, test]);
        let no = (!otherwise.is_empty()).then(|| self.slot(1));
        if let Some(no) = no {
            self.compute(Operations::without(), no, &[self.active, test]);
        }
        self.steps.push(Step::JumpIfNone(yes, second.0));
        self.nested(then, yes, second)?;
        self.place(second);
        if let Some(no) = no {
            self.steps.push(Step::JumpIfNone(no, merge.0));
            self.nested(otherwise, no, merge)?;
            self.give(1, no);
        }
        self.place(merge);
        self.give(1, yes);
        Ok(Next::Statement)
    }

    /// Masks for the lanes of a loop that they leave one by one.
    fn loop_masks(&mut self, statement: &Statement) -> Option<[Slot; 2]> {
        self.analysis.is_divergent(statement).then(|| {
            let masks = [self.slot(1), self.slot(1)];
            self.compute(Operations::copy(Scalar::Bool), masks[0], &[self.active]);
            masks
        })
    }

    fn count(
        &mut self,
        statement: &Statement,
        [index, start, end]: [ValueID; 3],
        body: &Block,
        expiring: &mut Expiring,
    ) -> Result<(), String> {
        let scalar = self.kernel.scalar(index);
        let size = Operations::held_size(scalar);
        let masks = self.loop_masks(statement);
        let (first, limit) = (self.value(start), self.value(end));
        // It is counted up at the end of each round, so it lives as long as
        // the loop.
        let counter = self.slot(size);
        self.values[index.0 as usize] = Some(counter);
        self.compute(Operations::copy(scalar), counter, &[first]);
        let [head, next, exit] = [(); 3].map(|()| self.label());
        self.place(head);
        let test = self.slot(1);
        self.compute(Operations::compare(CompareOp::Lt, scalar, false), test, &[counter, limit]);
        match masks {
            None => self.steps.push(Step::JumpUnless(test, exit.0)),
            Some([running, round]) => {
                self.compute(Operations::both(), round, &[running, test]);
                self.compute(Operations::copy(Scalar::Bool), running, &[round]);
                self.steps.push(Step::JumpIfNone(round, exit.0));
            }
        }
        self.give(1, test);
        self.loops.push(Loop { next, exit, masks });
        let active = masks.map_or(self.active, |[_, round]| round);
        self.nested(body, active, next)?;
        self.loops.pop();
        self.place(next);
        let (one, raised) = (self.number(size, 1), self.slot(size));
        self.compute(Operations::binary(BinaryOp::Add, scalar, false), raised, &[counter, one]);
        self.compute(Operations::copy(scalar), counter, &[raised]);
        self.give(size, raised);
        self.steps.push(Step::Jump(head.0));
        self.place(exit);
        expiring.push(Reverse((self.position, size, counter.0)));
        masks.into_iter().flatten().for_each(|mask| self.give(1, mask));
        Ok(())
    }

    fn repeat(&mut self, statement: &Statement, head: &Block, condition: ValueID, body: &Block) -> Result<(), String> {
        let masks = self.loop_masks(statement);
        let [start, exit] = [(); 2].map(|()| self.label());
        self.place(start);
        let before = self.active;
        if let Some([running, round]) = masks {
            self.compute(Operations::copy(Scalar::Bool), round, &[running]);
            self.steps.push(Step::JumpIfNone(round, exit.0));
            self.active = round;
        }
        self.loops.push(Loop { next: start, exit, masks });
        self.ends.push(start);
        let mut expiring = Expiring::new();
        let next = self.statements(head, &mut expiring)?;
        self.position += 1;
        if next == Next::Statement {
            let test = self.value(condition);
            match masks {
                Some([running, round]) => {
                    self.keep(round, test);
                    self.keep(running, test);
                    self.steps.push(Step::JumpIfNone(round, start.0));
                }
                None => self.steps.push(Step::JumpUnless(test, exit.0)),
            }
            self.statements(body, &mut expiring)?;
        } else {
            body.iter().for_each(|statement| self.position += Self::length(statement));
        }
        self.steps.push(Step::Jump(start.0));
        self.expire(&mut expiring, u32::MAX);
        self.ends.pop();
        self.loops.pop();
        self.active = before;
        self.place(exit);
        masks.into_iter().flatten().for_each(|mask| self.give(1, mask));
        Ok(())
    }

    // Memory.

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
        })
    }

    fn shared(&mut self, id: SharedID, index: ValueID, scalar: Scalar) -> Box<Place> {
        let reach = match self.analysis.shape(index) {
            Shape::Uniform => Reach::Same,
            Shape::Linear(1) => Reach::Row,
            _ => Reach::Lanes,
        };
        let (root, index) = (self.shared[id.0 as usize], self.value(index));
        Box::new(Place { root, base: None, index, bound: None, stride: scalar.size(), offset: 0, apart: 0, reach })
    }

    /// An element of a private array: a row of them for each index.
    fn private(&mut self, id: LocalID, index: ValueID) -> Box<Place> {
        let size = Operations::held_size(self.kernel.locals[id.0 as usize].scalar);
        let reach = if self.analysis.shape(index) == Shape::Uniform { Reach::WholeRow } else { Reach::Lanes };
        let (root, index) = (self.locals[id.0 as usize], self.value(index));
        let stride = size * Interpreter::LANES as u32;
        Box::new(Place { root, base: None, index, bound: None, stride, offset: 0, apart: size, reach })
    }

    fn store(&mut self, place: Box<Place>, value: ValueID) {
        let run = Memory::store(self.kernel.scalar(value));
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

    // Operations.

    fn operation(&mut self, id: ValueID, op: &Op, expiring: &mut Expiring) -> Result<(), String> {
        let scalar = self.kernel.scalar(id);
        let same = self.analysis.shape(id) == Shape::Uniform;
        // What is there already.
        let known = match op {
            Op::Constant(constant) => {
                Some(self.number(Operations::held_size(scalar), Operations::held_bits(*constant)))
            }
            Op::Builtin(builtin) => self.builtin(*builtin),
            Op::AddressOf(index) => Some(self.parameter(*index)),
            Op::LoadLocal { id: local, index: None } if self.lifetimes.keeps(*local, id, self.position) => {
                Some(self.locals[local.0 as usize])
            }
            _ => None,
        };
        if known.is_some() {
            self.values[id.0 as usize] = known;
            return Ok(());
        }
        let to = self.define(id, expiring);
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
                self.steps.push(Step::Load { run: Memory::load(scalar), to, mask, place });
                return Ok(());
            }
            Op::Argument(offset) => {
                let place = self.argument(*offset);
                self.steps.push(Step::Load { run: Memory::load(scalar), to, mask, place });
                return Ok(());
            }
            Op::LoadLocal { id, index: Some(index) } => {
                let place = self.private(*id, *index);
                self.steps.push(Step::Load { run: Memory::load(Self::held(scalar)), to, mask, place });
                return Ok(());
            }
            Op::LoadShared { id, index } => {
                let place = self.shared(*id, *index, scalar);
                self.steps.push(Step::Load { run: Memory::load(scalar), to, mask, place });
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
            Op::Constant(_) | Op::AddressOf(_) => unreachable!("these are there already"),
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
        Some(to)
    }
}
