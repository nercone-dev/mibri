//! Several rounds of a loop at once, for GPUs.

use super::Divider;
use crate::ir::*;
use std::collections::HashMap;

impl Divider {
    /// Rounds that become one, and the statements that these may have together. A GPU starts many
    /// loads at a time, but not every driver goes on before the one of this round is there.
    const TOGETHER: [(u32, usize); 2] = [(8, 128), (4, 160)];

    /// Writes a loop with several rounds in each of its own, and one for those that are left, if
    /// that lets loads run side by side, and otherwise as it is.
    pub(super) fn unroll(&mut self, index: ValueID, ends: [ValueID; 2], body: Block, out: &mut Block) {
        let [start, end] = ends;
        let Some(together) = self.rounds_together(index, ends, &body) else {
            out.push(Statement::For { index, start, end, body });
            return;
        };
        self.room -= Self::size(&body) * together as usize;
        let scalar = self.values.scalar(index);
        let v = &mut self.values;
        let runs = v.compare(out, CompareOp::Lt, start, end);
        let [first, last] = ends.map(|id| v.cast(out, id, Scalar::U32));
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
    }

    /// Unrolls the innermost loops of a nest without comparisons.
    pub(super) fn unroll_all(&mut self, block: Block) -> Block {
        let mut out = Block::new();
        for mut statement in block {
            for inner in statement.blocks_mut().into_iter().flatten() {
                *inner = self.unroll_all(std::mem::take(inner));
            }
            match statement {
                Statement::For { index, start, end, body } => self.unroll(index, [start, end], body, &mut out),
                other => out.push(other),
            }
        }
        out
    }

    /// How many rounds of a loop are to become one. `None` if it is not worth it.
    fn rounds_together(&self, index: ValueID, ends: [ValueID; 2], body: &Block) -> Option<u32> {
        let size = Self::size(body);
        let (together, _) = Self::TOGETHER.into_iter().find(|(rounds, most)| size * *rounds as usize <= *most)?;
        let ends = ends.map(|id| self.values.constant_of(id).map(|constant| constant.bits as u32));
        let is_short = matches!(ends, [Some(start), Some(end)] if end.wrapping_sub(start) < Self::LONG);
        let is_possible = self.values.scalar(index).is_integer32()
            && !is_short
            && size * together as usize <= self.room
            && Self::is_plain(body)
            && Self::streams(body);
        is_possible.then_some(together)
    }

    /// Whether a loop does nothing but compute, read and write.
    fn is_plain(body: &Block) -> bool {
        body.iter().all(|statement| match statement {
            Statement::Let(_, op) => !op.is_collective(),
            Statement::Store { .. } | Statement::StoreLocal { .. } => true,
            Statement::If { then, otherwise, .. } => Self::is_plain(then) && Self::is_plain(otherwise),
            _ => false,
        })
    }

    /// Whether a loop reads buffers, all of them without a comparison.
    fn streams(body: &Block) -> bool {
        let (mut reads, mut compares) = (false, false);
        Statement::walk(body, &mut |statement| {
            if let Statement::Let(_, Op::Load(address)) = statement {
                reads = true;
                compares |= address.bound.is_some();
            }
        });
        reads && !compares
    }
}
