//! Statements, and the ways that lanes take through them.

use super::super::super::analysis::{Analysis, Shape};
use super::super::super::tile::ProcessorTile;
use super::super::memory::Memory;
use super::super::operations::Operations;
use super::super::{Slot, Step};
use super::{Expiring, Label, Loop, Next, Writer};
use crate::ir::*;
use std::cmp::Reverse;

impl<'a> Writer<'a> {
    /// Writes a block.
    pub(super) fn block(&mut self, block: &Block) -> Result<Next, String> {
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

    pub(super) fn statements(&mut self, block: &Block, expiring: &mut Expiring) -> Result<Next, String> {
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
    pub(super) fn length(statement: &Statement) -> u32 {
        let own = if matches!(statement, Statement::While { .. }) { 2 } else { 1 };
        own + statement.blocks().into_iter().flatten().flatten().map(Self::length).sum::<u32>()
    }

    /// A slot for a value until its last use.
    pub(super) fn define(&mut self, id: ValueID, expiring: &mut Expiring) -> Slot {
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
}
