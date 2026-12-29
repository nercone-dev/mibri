//! Copies of statements with new values, as each value is computed only once.

use super::line::Line;
use super::middle::{Fact, Middle};
use super::{Index, Values};
use crate::ir::*;
use std::collections::HashMap;

/// What values became in a copy. Those from outside of what is copied stay as they are.
type Names = HashMap<ValueID, ValueID>;

impl Values {
    fn renamed(names: &Names, id: ValueID) -> ValueID {
        names.get(&id).copied().unwrap_or(id)
    }

    /// Copies statements with new values for all that they compute, which are added to `names`.
    /// A copy for the `middle` of a loop, whose number is given with it, makes use of what is known
    /// there.
    pub(crate) fn copy(
        &mut self,
        block: &Block,
        names: &mut Names,
        middle: Option<(&Middle, ValueID)>,
        out: &mut Block,
    ) {
        let fact = |id: &ValueID| middle.and_then(|(middle, _)| middle.facts.get(id)).copied();
        for statement in block {
            match statement {
                Statement::Let(id, _) if let Some(fact) = fact(id) => {
                    let value = match fact {
                        Fact::Flag(flag) => self.bool(out, flag),
                        Fact::Same(same) => Self::renamed(names, same),
                    };
                    names.insert(*id, value);
                }
                Statement::If { condition, then, otherwise } if let Some(Fact::Flag(flag)) = fact(condition) => {
                    self.copy(if flag { then } else { otherwise }, names, middle, out);
                }
                _ => {
                    let new = self.copy_statement(statement, names, middle, out);
                    out.push(new);
                }
            }
            // (What comes after these is never reached.)
            if matches!(out.last(), Some(Statement::Continue | Statement::Break)) {
                return;
            }
        }
    }

    /// The copy of a statement. What has to be computed before it is added to `out`.
    fn copy_statement(
        &mut self,
        statement: &Statement,
        names: &mut Names,
        middle: Option<(&Middle, ValueID)>,
        out: &mut Block,
    ) -> Statement {
        let inner = |values: &mut Self, names: &mut Names, block: &Block| {
            let mut out = Block::new();
            values.copy(block, names, middle, &mut out);
            out
        };
        let mut new = match statement {
            Statement::If { condition, then, otherwise } => {
                let [then, otherwise] = [then, otherwise].map(|block| inner(self, names, block));
                Statement::If { condition: *condition, then, otherwise }
            }
            Statement::For { index, start, end, body } => {
                let new = self.rename(*index, None, names);
                Statement::For { index: new, start: *start, end: *end, body: inner(self, names, body) }
            }
            Statement::While { head, condition, body } => {
                let [head, body] = [head, body].map(|block| inner(self, names, block));
                Statement::While { head, condition: Self::renamed(names, *condition), body }
            }
            Statement::Texture(ids, op) => Statement::Texture(ids.map(|id| self.rename(id, None, names)), *op),
            other => other.clone(),
        };
        let index = match &new {
            Statement::Let(_, Op::Load(address)) | Statement::Store { address, .. } => Some(Index::of(address)),
            _ => None,
        };
        new.operands(&mut |id| *id = Self::renamed(names, *id));
        if let Statement::Let(_, Op::Load(address)) | Statement::Store { address, .. } = &mut new
            && let (Some(index), Some((middle, round))) = (index, middle)
            && let Some(line) = middle.indices.get(&index)
        {
            address.bound = None;
            self.follow(address, line, round, out);
        }
        if let Statement::Let(id, op) = &mut new {
            *id = self.rename(*id, Some(*op), names);
        }
        new
    }

    /// Makes a new value in place of another one.
    fn rename(&mut self, id: ValueID, op: Option<Op>, names: &mut Names) -> ValueID {
        let new = self.new_value(self.scalar(id), op, self.is_varying(id));
        names.insert(id, new);
        new
    }

    /// Computes an address in the middle of a loop from the line that its index is. That is done
    /// with 64 bits, which cannot wrap, so that compilers see how far the rounds and lanes are
    /// apart.
    fn follow(&mut self, address: &mut Address, line: &Line, round: ValueID, out: &mut Block) {
        let constant = line.constant as i64;
        let mut base = line.sum_of_terms(self, out).map(|terms| self.cast(out, terms, Scalar::U64));
        if line.step != 0 {
            let round = self.cast(out, round, Scalar::U64);
            let far = self.with(out, BinaryOp::Mul, round, line.step as i64);
            base = Some(match base {
                Some(base) => self.binary(out, BinaryOp::Add, base, far),
                None => far,
            });
        }
        // The constant becomes a part of the offset if that has room for it.
        match u32::try_from(address.offset as i64 + constant.saturating_mul(address.stride as i64)) {
            Ok(offset) => address.offset = offset,
            Err(_) => {
                let before = match base {
                    Some(base) => base,
                    None => self.integer(out, Scalar::U64, 0),
                };
                base = Some(self.with(out, BinaryOp::Add, before, constant));
            }
        }
        if let Some(first) = address.base {
            base = Some(match base {
                Some(base) => self.binary(out, BinaryOp::Add, first, base),
                None => first,
            });
        }
        address.base = base;
        address.index = if line.lane == 0 {
            self.integer(out, Scalar::U32, 0)
        } else {
            let lane = self.emit(out, Scalar::U32, Op::Builtin(Builtin::Lane));
            self.with(out, BinaryOp::Mul, lane, line.lane as i64)
        };
    }
}
