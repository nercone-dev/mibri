//! The values of a kernel that is being changed.

use super::line::{Line, Term};
use super::middle::{Known, Middle};
use crate::ir::*;
use std::collections::HashMap;

/// Adds values to a kernel.
pub(crate) struct Values {
    pub(crate) scalars: Vec<Scalar>,
    pub(crate) definitions: Vec<Option<Op>>,
    /// Whether lanes may have different ones.
    pub(crate) varying: Vec<bool>,
}

impl Values {
    pub(crate) fn of(kernel: &Kernel, varying: Vec<bool>) -> Self {
        fn define(block: &Block, definitions: &mut Vec<Option<Op>>) {
            for statement in block {
                if let Statement::Let(id, op) = statement {
                    definitions[id.0 as usize] = Some(*op);
                }
                statement.blocks().into_iter().flatten().for_each(|block| define(block, definitions));
            }
        }
        let mut definitions = vec![None; kernel.values.len()];
        define(&kernel.body, &mut definitions);
        Self { scalars: kernel.values.clone(), definitions, varying }
    }

    pub(crate) fn scalar(&self, id: ValueID) -> Scalar {
        self.scalars[id.0 as usize]
    }

    pub(crate) fn definition(&self, id: ValueID) -> Option<Op> {
        self.definitions[id.0 as usize]
    }

    pub(crate) fn constant_of(&self, id: ValueID) -> Option<Constant> {
        match self.definition(id) {
            Some(Op::Constant(constant)) => Some(constant),
            _ => None,
        }
    }

    pub(crate) fn is_varying(&self, id: ValueID) -> bool {
        self.varying[id.0 as usize]
    }

    pub(crate) fn new_value(&mut self, scalar: Scalar, op: Option<Op>, varying: bool) -> ValueID {
        self.scalars.push(scalar);
        self.definitions.push(op);
        self.varying.push(varying);
        ValueID(self.scalars.len() as u32 - 1)
    }

    /// Computes something at the end of a block. (The optimizer finds what is computed twice.)
    pub(crate) fn emit(&mut self, out: &mut Block, scalar: Scalar, op: Op) -> ValueID {
        let mut varying = matches!(op, Op::Builtin(Builtin::Lane));
        let mut operands = op;
        operands.operands(&mut |id| varying |= self.is_varying(*id));
        let id = self.new_value(scalar, Some(op), varying);
        out.push(Statement::Let(id, op));
        id
    }

    pub(crate) fn integer(&mut self, out: &mut Block, scalar: Scalar, value: i64) -> ValueID {
        self.emit(out, scalar, Op::Constant(Constant::integer(scalar, value as i128)))
    }

    pub(crate) fn binary(&mut self, out: &mut Block, op: BinaryOp, a: ValueID, b: ValueID) -> ValueID {
        let scalar = self.scalar(a);
        self.emit(out, scalar, Op::Binary(op, a, b))
    }

    /// An operation with a number.
    pub(crate) fn with(&mut self, out: &mut Block, op: BinaryOp, a: ValueID, b: i64) -> ValueID {
        let is_nothing = match op {
            BinaryOp::Add | BinaryOp::Sub => b == 0,
            BinaryOp::Mul | BinaryOp::Div => b == 1,
            _ => false,
        };
        if is_nothing {
            return a;
        }
        let b = self.integer(out, self.scalar(a), b);
        self.binary(out, op, a, b)
    }

    /// A value that is seen at the end of this block. A constant may have been written inside of a
    /// loop that comes later, so it is written again.
    pub(crate) fn before(&mut self, out: &mut Block, id: ValueID) -> ValueID {
        match self.constant_of(id) {
            Some(constant) => self.emit(out, constant.scalar, Op::Constant(constant)),
            None => id,
        }
    }

    pub(crate) fn cast(&mut self, out: &mut Block, a: ValueID, to: Scalar) -> ValueID {
        if self.scalar(a) == to { a } else { self.emit(out, to, Op::Cast(a)) }
    }

    /// The terms of a line as a number of 64 bits.
    pub(crate) fn terms(&mut self, line: &Line, out: &mut Block) -> Option<ValueID> {
        let mut sum = None;
        for (Term { value, bits }, factor) in &line.terms {
            let mut word = *value;
            if *bits > 0 {
                word = self.cast(out, word, Scalar::I32);
                word = self.with(out, BinaryOp::Shr, word, *bits as i64);
            }
            let word = self.cast(out, word, Scalar::U32);
            let part = self.with(out, BinaryOp::Mul, word, *factor as i64);
            sum = Some(match sum {
                Some(sum) => self.binary(out, BinaryOp::Add, sum, part),
                None => part,
            });
        }
        // A sum that wrapped is most likely one below zero. Any number with the same 32 bits is
        // right: if it is inside of the limits, it is the index.
        sum.map(|sum| {
            let signed = self.cast(out, sum, Scalar::I32);
            self.cast(out, signed, Scalar::I64)
        })
    }

    /// Copies statements with new values for all that they compute. `names` says what values
    /// became, and `middle` what is known where the copy is for, and the number of its rounds.
    pub(crate) fn copy(
        &mut self,
        block: &Block,
        names: &mut HashMap<ValueID, ValueID>,
        middle: Option<(&Middle, ValueID)>,
        out: &mut Block,
    ) {
        for statement in block {
            if let (Statement::Let(id, _), Some((middle, _))) = (statement, middle)
                && let Some(known) = middle.known.get(id)
            {
                let value = match known {
                    Known::Flag(flag) => self.emit(out, Scalar::Bool, Op::Constant(Constant::bool(*flag))),
                    Known::Same(same) => names.get(same).copied().unwrap_or(*same),
                };
                names.insert(*id, value);
                continue;
            }
            if let (Statement::If { condition, then, otherwise }, Some((known, _))) = (statement, middle)
                && let Some(Known::Flag(flag)) = known.known.get(condition)
            {
                let chosen = if *flag { then } else { otherwise };
                self.copy(chosen, names, middle, out);
                if matches!(out.last(), Some(Statement::Continue | Statement::Break)) {
                    return;
                }
                continue;
            }
            let inner = |this: &mut Self, names: &mut HashMap<ValueID, ValueID>, block: &Block| {
                let mut out = Block::new();
                this.copy(block, names, middle, &mut out);
                out
            };
            let mut new = match statement {
                Statement::If { condition, then, otherwise } => {
                    let [then, otherwise] = [then, otherwise].map(|block| inner(self, names, block));
                    Statement::If { condition: *condition, then, otherwise }
                }
                Statement::For { index, start, end, body } => {
                    let varying = self.is_varying(*index);
                    let new = self.new_value(self.scalar(*index), None, varying);
                    names.insert(*index, new);
                    let body = inner(self, names, body);
                    Statement::For { index: new, start: *start, end: *end, body }
                }
                Statement::While { head, condition, body } => {
                    let [head, body] = [head, body].map(|block| inner(self, names, block));
                    let condition = names.get(condition).copied().unwrap_or(*condition);
                    Statement::While { head, condition, body }
                }
                Statement::Texture(ids, op) => {
                    let new = ids.map(|id| {
                        let new = self.new_value(self.scalar(id), None, self.is_varying(id));
                        names.insert(id, new);
                        new
                    });
                    Statement::Texture(new, *op)
                }
                other => other.clone(),
            };
            let address = match &mut new {
                Statement::Let(_, Op::Load(address)) | Statement::Store { address, .. } => Some(address),
                _ => None,
            };
            let mut line = None;
            if let (Some(address), Some((middle, round))) = (address, middle)
                && let Some(known) = middle.indices.get(&(address.index, address.bound))
            {
                address.bound = None;
                line = Some((known, round));
            }
            new.operands(&mut |id| *id = names.get(id).copied().unwrap_or(*id));
            if let Some((line, round)) = line
                && let Statement::Let(_, Op::Load(address)) | Statement::Store { address, .. } = &mut new
            {
                self.place(address, line, round, out);
            }
            if let Statement::Let(id, op) = &mut new {
                let varying = self.is_varying(*id);
                let copy = self.new_value(self.scalar(*id), Some(*op), varying);
                names.insert(*id, copy);
                *id = copy;
            }
            let is_end = matches!(new, Statement::Continue | Statement::Break);
            out.push(new);
            if is_end {
                return;
            }
        }
    }

    /// Counts the elements of an address with 64 bits, which cannot wrap, so that compilers
    /// see how far the rounds and lanes are apart.
    pub(crate) fn place(&mut self, address: &mut Address, line: &Line, round: ValueID, out: &mut Block) {
        let constant = line.constant as i32 as i64;
        let offset = address.offset as i64 + constant.saturating_mul(address.stride as i64);
        let mut base = self.terms(line, out).map(|terms| self.cast(out, terms, Scalar::U64));
        if line.step != 0 {
            let round = self.cast(out, round, Scalar::U64);
            let far = self.with(out, BinaryOp::Mul, round, line.step as i32 as i64);
            base = Some(match base {
                Some(base) => self.binary(out, BinaryOp::Add, base, far),
                None => far,
            });
        }
        match u32::try_from(offset) {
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
