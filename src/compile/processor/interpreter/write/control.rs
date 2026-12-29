//! Statements, and the ways that lanes take through them.

use super::{Label, Loop, Writer};
use crate::compile::processor::analysis::{Divergence, Uses};
use crate::compile::processor::interpreter::operations::Operations;
use crate::compile::processor::interpreter::{Slot, Step};
use crate::compile::processor::tiles::ProcessorTile;
use crate::ir::*;

/// What is written after a statement.
#[derive(Clone, Copy, PartialEq)]
pub enum Next {
    /// The statement after it.
    Statement,
    /// Something else: all lanes that were here have jumped away.
    Elsewhere,
}

impl Writer<'_> {
    pub(super) fn block(&mut self, block: &Block) -> Result<Next, String> {
        for (index, statement) in block.iter().enumerate() {
            self.position += 1;
            if self.statement(statement)? == Next::Elsewhere {
                self.skip(&block[index + 1..]);
                return Ok(Next::Elsewhere);
            }
            self.slots.expire(self.position);
        }
        Ok(Next::Statement)
    }

    /// Goes on behind statements that are left out.
    fn skip(&mut self, statements: &[Statement]) {
        self.position += statements.iter().map(Uses::length).sum::<u32>();
    }

    fn statement(&mut self, statement: &Statement) -> Result<Next, String> {
        match statement {
            Statement::Let(id, op) => self.operation(*id, op)?,
            Statement::Store { address, value } => {
                let scalar = self.kernel.scalar(*value);
                let address = self.buffer(address, scalar);
                self.store(*value, scalar, address);
            }
            Statement::StoreShared { id, index, value } => {
                let scalar = self.kernel.scalar(*value);
                self.store(*value, scalar, self.shared(*id, *index, scalar));
            }
            Statement::StoreLocal { id, index: Some(index), value } => {
                let scalar = Operations::held(self.kernel.scalar(*value));
                self.store(*value, scalar, self.private(*id, *index));
            }
            Statement::StoreLocal { id, index: None, value } => self.store_variable(statement, *id, *value),
            Statement::If { condition, then, otherwise } => {
                let next = self.branch(*condition, then, otherwise)?;
                return Ok(self.after(statement, next));
            }
            Statement::For { index, start, end, body } => {
                self.count(statement, *index, [*start, *end], body)?;
                return Ok(self.after(statement, Next::Statement));
            }
            Statement::While { head, condition, body } => {
                self.repeat(statement, head, *condition, body)?;
                return Ok(self.after(statement, Next::Statement));
            }
            Statement::Break | Statement::Continue => {
                self.leave_loop(matches!(statement, Statement::Break));
                return Ok(Next::Elsewhere);
            }
            Statement::Return => {
                self.leave_kernel();
                return Ok(Next::Elsewhere);
            }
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
        Ok(Next::Statement)
    }

    fn store_variable(&mut self, statement: &Statement, id: LocalID, value: ValueID) {
        let (to, value) = (self.locals[id.0 as usize], self.value(value));
        let scalar = self.kernel.locals[id.0 as usize].scalar;
        let is_everyone = self.is_whole && self.active == self.alive && !self.divergence.returns_diverge();
        if is_everyone || !self.divergence.is_local_varying(id) || self.divergence.is_whole_store(statement) {
            self.compute(Operations::copy(scalar), to, &[value]);
        } else {
            self.compute(Operations::merge(scalar), to, &[value, self.active]);
        }
    }

    fn leave_loop(&mut self, is_break: bool) {
        let Some(Loop { next, exit, masks }) = self.loops.last().copied() else { return };
        let Some([running, round]) = masks else {
            return self.steps.push(Step::Jump(if is_break { exit } else { next }.0));
        };
        if is_break {
            self.retire(&[round, running]);
        } else {
            self.retire(&[round]);
        }
        self.leave_block();
    }

    fn leave_kernel(&mut self) {
        if !self.divergence.returns_diverge() {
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

    /// Takes the active lanes out of masks.
    fn retire(&mut self, masks: &[Slot]) {
        for mask in masks.iter().filter(|mask| **mask != self.active) {
            self.steps.push(Step::Compute { run: Operations::take(true), to: *mask, from: [self.active; 3] });
        }
        // The mask of the active lanes is the last, as the others need it. (And no row may be read
        // and written at once.)
        if masks.contains(&self.active) {
            self.steps.push(Step::Fill { to: self.active, size: 1, bits: 0 });
        }
    }

    /// Keeps the lanes of a mask that are in `others`, too.
    fn keep(&mut self, mask: Slot, others: Slot) {
        if mask != others {
            self.compute(Operations::take(false), mask, &[others]);
        }
    }

    /// Finds out which lanes are still there after a statement that some may
    /// have left the block in.
    fn after(&mut self, statement: &Statement, next: Next) -> Next {
        if next == Next::Elsewhere {
            return next;
        }
        let staying = match self.loops.last() {
            Some(innermost) => innermost.masks.map(|[_, round]| round),
            None => self.divergence.returns_diverge().then_some(self.alive),
        };
        if let Some(staying) = staying.filter(|_| Divergence::leaves_block(statement)) {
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
        let test = self.value(condition);
        if self.divergence.is_uniform(condition) {
            self.branch_together(test, then, otherwise)
        } else {
            self.branch_apart(test, then, otherwise)?;
            Ok(Next::Statement)
        }
    }

    /// A branch where all lanes go the same way.
    fn branch_together(&mut self, test: Slot, then: &Block, otherwise: &Block) -> Result<Next, String> {
        let (second, merge) = (self.label(), self.label());
        self.steps.push(Step::JumpUnless(test, second.0));
        let first = self.nested(then, self.active, if otherwise.is_empty() { second } else { merge })?;
        // (Also if nobody comes to the end: that of a block inside may be here.)
        if !otherwise.is_empty() {
            self.steps.push(Step::Jump(merge.0));
        }
        self.place(second);
        let last = self.nested(otherwise, self.active, merge)?;
        self.place(merge);
        let is_left = first == Next::Elsewhere && last == Next::Elsewhere;
        Ok(if is_left { Next::Elsewhere } else { Next::Statement })
    }

    /// A branch where some lanes may go one way and some the other: both are gone, one after
    /// the other, each with a mask.
    fn branch_apart(&mut self, test: Slot, then: &Block, otherwise: &Block) -> Result<(), String> {
        let (second, merge) = (self.label(), self.label());
        let yes = self.slots.take(1);
        self.compute(Operations::both(), yes, &[self.active, test]);
        let no = (!otherwise.is_empty()).then(|| self.slots.take(1));
        if let Some(no) = no {
            self.compute(Operations::without(), no, &[self.active, test]);
        }
        self.steps.push(Step::JumpIfNone(yes, second.0));
        self.nested(then, yes, second)?;
        self.place(second);
        if let Some(no) = no {
            self.steps.push(Step::JumpIfNone(no, merge.0));
            self.nested(otherwise, no, merge)?;
            self.slots.give(1, no);
        }
        self.place(merge);
        self.slots.give(1, yes);
        Ok(())
    }

    /// Masks for the lanes of a loop that they leave one by one.
    fn loop_masks(&mut self, statement: &Statement) -> Option<[Slot; 2]> {
        self.divergence.is_divergent(statement).then(|| {
            let masks = [self.slots.take(1), self.slots.take(1)];
            self.compute(Operations::copy(Scalar::Bool), masks[0], &[self.active]);
            masks
        })
    }

    fn give_masks(&mut self, masks: Option<[Slot; 2]>) {
        masks.into_iter().flatten().for_each(|mask| self.slots.give(1, mask));
    }

    /// Writes a `for`.
    fn count(
        &mut self,
        statement: &Statement,
        index: ValueID,
        [start, end]: [ValueID; 2],
        body: &Block,
    ) -> Result<(), String> {
        let scalar = self.kernel.scalar(index);
        let masks = self.loop_masks(statement);
        let (first, limit) = (self.value(start), self.value(end));
        let counter = self.define(index);
        self.compute(Operations::copy(scalar), counter, &[first]);
        let [head, next, exit] = [(); 3].map(|()| self.label());
        self.place(head);
        let test = self.slots.take(1);
        self.compute(Operations::compare(CompareOp::Lt, scalar, false), test, &[counter, limit]);
        match masks {
            None => self.steps.push(Step::JumpUnless(test, exit.0)),
            Some([running, round]) => {
                self.compute(Operations::both(), round, &[running, test]);
                self.compute(Operations::copy(Scalar::Bool), running, &[round]);
                self.steps.push(Step::JumpIfNone(round, exit.0));
            }
        }
        self.slots.give(1, test);
        self.loops.push(Loop { next, exit, masks });
        let active = masks.map_or(self.active, |[_, round]| round);
        self.nested(body, active, next)?;
        self.loops.pop();
        self.position += 1;
        self.place(next);
        self.compute(Operations::increase(scalar), counter, &[counter]);
        self.steps.push(Step::Jump(head.0));
        self.place(exit);
        self.give_masks(masks);
        Ok(())
    }

    /// Writes a `while`. Its body sees the values of its head, so both are one block.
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
        let next = self.block(head)?;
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
            self.block(body)?;
        } else {
            self.skip(body);
        }
        self.position += 1;
        self.steps.push(Step::Jump(start.0));
        self.ends.pop();
        self.loops.pop();
        self.active = before;
        self.place(exit);
        self.give_masks(masks);
        Ok(())
    }
}
