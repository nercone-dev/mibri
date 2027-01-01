use super::grammar::{Op, Word};
use super::{Loop, Writer};
use crate::error::Result;
use crate::ir::{Block, Scalar, Statement, Value};

/// Statements, as structured control flow: every branch and loop names the block
/// where its ways meet again.
impl Writer<'_> {
    /// Writes the statements of a block, up to the first one that leaves it. Gives
    /// whether its end can be reached; if not, the last block that was written
    /// ends with a jump already.
    pub(super) fn block(&mut self, block: &Block) -> Result<bool> {
        for statement in block {
            if !self.statement(statement)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Writes a statement, and gives whether what follows it can be reached.
    fn statement(&mut self, statement: &Statement) -> Result<bool> {
        match statement {
            Statement::Compute(value, operation) => {
                let id = self.operation(*value, operation)?;
                self.define(*value, id)?;
            }
            Statement::StoreLocal(local, value) => self.store_local(*local, *value)?,
            Statement::StoreElement { array, index, value, checked } => {
                self.store_element(*array, *index, *value, *checked)?
            }
            Statement::Store { access, value } => self.store(access, *value)?,
            Statement::If(condition, then, otherwise) => return self.branch(*condition, then, otherwise),
            Statement::Loop(body) => return self.repeat(body),
            Statement::For { counter, start, end, body } => self.counted(*counter, *start, *end, body)?,
            Statement::Break | Statement::Continue => {
                let Some(around) = self.loops.last_mut() else {
                    return Self::refuse("`break` and `continue` stand in loops");
                };
                let target = if *statement == Statement::Break { around.merge } else { around.next };
                around.left |= *statement == Statement::Break;
                self.code.push(Op::Branch, &[target]);
                return Ok(false);
            }
            Statement::Return => {
                self.code.push(Op::Return, &[]);
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn define(&mut self, value: Value, id: u32) -> Result<()> {
        match self.values.get_mut(value.index()) {
            Some(place) => *place = id,
            None => return Self::refuse("a value has no type"),
        }
        Ok(())
    }

    fn branch(&mut self, condition: Value, then: &Block, otherwise: &Block) -> Result<bool> {
        let condition = self.value(condition)?;
        let (first, second, merge) = (self.module.id(), self.module.id(), self.module.id());
        let other = if otherwise.is_empty() { merge } else { second };
        self.code.push(Op::SelectionMerge, &[merge, Word::CONTROL_NONE]);
        self.code.push(Op::BranchConditional, &[condition, first, other]);
        let mut meets = otherwise.is_empty();
        for (label, block) in [(first, then), (second, otherwise)] {
            if label == second && otherwise.is_empty() {
                break;
            }
            self.label(label);
            if self.block(block)? {
                self.code.push(Op::Branch, &[merge]);
                meets = true;
            }
        }
        self.label(merge);
        if !meets {
            self.code.push(Op::Unreachable, &[]);
        }
        Ok(meets)
    }

    /// A `Loop`: it runs until something leaves it.
    fn repeat(&mut self, body: &Block) -> Result<bool> {
        let (head, first, next, merge) = (self.module.id(), self.module.id(), self.module.id(), self.module.id());
        self.code.push(Op::Branch, &[head]);
        self.label(head);
        self.code.push(Op::LoopMerge, &[merge, next, Word::CONTROL_NONE]);
        self.code.push(Op::Branch, &[first]);
        self.label(first);
        let left = self.body(body, Loop { merge, next, left: false })?;
        self.label(next);
        self.code.push(Op::Branch, &[head]);
        self.label(merge);
        if !left {
            self.code.push(Op::Unreachable, &[]);
        }
        Ok(left)
    }

    /// Writes the body of a loop, which goes on with the block `next` at its end.
    /// Gives whether something leaves the loop.
    fn body(&mut self, body: &Block, around: Loop) -> Result<bool> {
        self.loops.push(around);
        if self.block(body)? {
            self.code.push(Op::Branch, &[around.next]);
        }
        Ok(self.loops.pop().is_some_and(|around| around.left))
    }

    /// A `For`: the counter lives in a variable, and is read once in each round.
    fn counted(&mut self, counter: Value, start: Value, end: Value, body: &Block) -> Result<()> {
        let scalar = self.kernel.scalar(counter);
        if !scalar.is_integer() || self.kernel.scalar(start) != scalar || self.kernel.scalar(end) != scalar {
            return Self::refuse("a loop counts with integers of one type");
        }
        let (ty, bool) = (self.scalar(scalar), self.scalar(Scalar::Bool));
        let (start, end) = (self.value(start)?, self.value(end)?);
        let variable = self.variable(ty, None);
        let (head, test, first, next, merge) =
            (self.module.id(), self.module.id(), self.module.id(), self.module.id(), self.module.id());
        self.code.push(Op::Store, &[variable, start]);
        self.code.push(Op::Branch, &[head]);
        self.label(head);
        self.code.push(Op::LoopMerge, &[merge, next, Word::CONTROL_NONE]);
        self.code.push(Op::Branch, &[test]);
        self.label(test);
        let current = self.result(Op::Load, ty, &[variable]);
        self.define(counter, current)?;
        let less = if scalar.is_signed() { Op::SLessThan } else { Op::ULessThan };
        let goes_on = self.result(less, bool, &[current, end]);
        self.code.push(Op::BranchConditional, &[goes_on, first, merge]);
        self.label(first);
        self.body(body, Loop { merge, next, left: true })?;
        self.label(next);
        let one = self.constant(scalar, 1);
        let following = self.result(Op::IAdd, ty, &[current, one]);
        self.code.push(Op::Store, &[variable, following]);
        self.code.push(Op::Branch, &[head]);
        self.label(merge);
        Ok(())
    }
}
