//! Several rounds of a loop at once.

use super::Divider;
use crate::ir::*;
use std::collections::HashMap;

impl Divider {
    /// Rounds that become one, and the statements that these may have together. A GPU starts many
    /// loads at a time, but not every driver goes on before the one of this round is there.
    const TOGETHER: [(u32, usize); 2] = [(8, 128), (4, 160)];

    /// Whether a loop does nothing but compute, read and write.
    fn is_plain(body: &Block) -> bool {
        body.iter().all(|statement| match statement {
            Statement::Let(_, op) => !matches!(op, Op::Subgroup(..) | Op::Shuffle(..) | Op::Any(_) | Op::All(_)),
            Statement::Store { .. } | Statement::StoreLocal { .. } => true,
            Statement::If { then, otherwise, .. } => Self::is_plain(then) && Self::is_plain(otherwise),
            _ => false,
        })
    }

    /// Whether a loop reads buffers, all of them without a question.
    fn streams(body: &Block) -> bool {
        let loads = |s: &Statement, is_asked: bool| match s {
            Statement::Let(_, Op::Load(address)) => address.bound.is_some() == is_asked,
            _ => false,
        };
        let has = |is_asked: bool| body.iter().any(|s| s.contains(&|s| loads(s, is_asked)));
        has(false) && !has(true)
    }

    /// Writes a loop with several rounds in each of its own, and one for those that are left, if
    /// that lets loads run side by side. Gives the loop back otherwise.
    pub(super) fn unroll(
        &mut self,
        index: ValueID,
        [start, end]: [ValueID; 2],
        body: Block,
        out: &mut Block,
    ) -> Option<Block> {
        let known = [start, end].map(|id| self.values.constant_of(id).map(|constant| constant.bits as u32));
        let is_short = matches!(known, [Some(start), Some(end)] if end.wrapping_sub(start) < Self::LONG);
        let size = Self::size(&body);
        let together = Self::TOGETHER.into_iter().find(|(rounds, most)| size * *rounds as usize <= *most);
        let scalar = self.values.scalar(index);
        let (Some((together, _)), true) = (together, matches!(scalar, Scalar::U32 | Scalar::I32)) else {
            return Some(body);
        };
        if is_short || size * together as usize > self.room || !Self::is_plain(&body) || !Self::streams(&body) {
            return Some(body);
        }
        self.room -= size * together as usize;
        let v = &mut self.values;
        let runs = v.emit(out, Scalar::Bool, Op::Compare(CompareOp::Lt, start, end));
        let [first, last] = [start, end].map(|id| v.cast(out, id, Scalar::U32));
        let zero = v.integer(out, Scalar::U32, 0);
        let count = v.binary(out, BinaryOp::Sub, last, first);
        let count = v.emit(out, Scalar::U32, Op::Select(runs, count, zero));
        let rows = v.with(out, BinaryOp::Div, count, together as i64);
        let done = v.with(out, BinaryOp::Mul, rows, together as i64);
        let rest = v.binary(out, BinaryOp::Add, first, done);
        let rest = v.cast(out, rest, scalar);

        let row = v.new_value(Scalar::U32, None, false);
        let mut inner = Block::new();
        let before = v.with(&mut inner, BinaryOp::Mul, row, together as i64);
        let before = v.binary(&mut inner, BinaryOp::Add, first, before);
        for round in 0..together {
            let place = v.with(&mut inner, BinaryOp::Add, before, round as i64);
            let place = v.cast(&mut inner, place, scalar);
            v.copy(&body, &mut HashMap::from([(index, place)]), None, &mut inner);
        }
        out.push(Statement::For { index: row, start: zero, end: rows, body: inner });
        out.push(Statement::For { index, start: rest, end, body });
        None
    }

    /// Unrolls the innermost loops of a nest without questions.
    pub(super) fn unroll_all(&mut self, block: Block) -> Block {
        let mut out = Block::new();
        for statement in block {
            match statement {
                Statement::For { index, start, end, body } => {
                    let body = self.unroll_all(body);
                    if let Some(body) = self.unroll(index, [start, end], body, &mut out) {
                        out.push(Statement::For { index, start, end, body });
                    }
                }
                Statement::If { condition, then, otherwise } => {
                    let [then, otherwise] = [then, otherwise].map(|block| self.unroll_all(block));
                    out.push(Statement::If { condition, then, otherwise });
                }
                other => out.push(other),
            }
        }
        out
    }
}
