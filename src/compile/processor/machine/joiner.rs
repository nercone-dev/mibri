//! One loop over the invocations of all workgroups in a row.

use crate::compile::processor::analysis::Divergence;
use crate::ir::loops::{Divider, Values};
use crate::ir::*;
use std::collections::{HashMap, HashSet};

/// Puts the workgroups of a row into one, whose body is a loop over all of their invocations.
pub struct Joiner<'a> {
    kernel: &'a Kernel,
    lanes: u32,
    /// Invocations that each lane does in a round, one after the other.
    together: u32,
    values: Values,
    /// Variables that need no zero at the start of an invocation.
    written_first: HashSet<LocalID>,
}

/// The loop, and what is computed before it.
struct Row {
    /// The first workgroup, and the position of its first invocation among all.
    group: ValueID,
    first: ValueID,
    /// Invocations in the row.
    span: ValueID,
    zero: ValueID,
    round: ValueID,
    rounds: ValueID,
    /// The counters of the loops along y and z, where workgroups have more than one invocation.
    y: Option<ValueID>,
    z: Option<ValueID>,
}

impl<'a> Joiner<'a> {
    /// Statements of a kernel that is not written several times for neighbours.
    const LARGE: usize = 1000;

    /// How many neighbours reach the same place because they divide their position: a pixel
    /// has its colour together with the next one in most videos. One round for all of them
    /// has the same distance to the next one everywhere.
    pub fn together(kernel: &Kernel) -> u32 {
        const MOST: u32 = 4;
        let returns = kernel.contains(&|s| matches!(s, Statement::Return));
        // (Everything is written as often.)
        if returns || Divider::size(&kernel.body) > Self::LARGE {
            return 1;
        }
        let values = Values::of(kernel, vec![false; kernel.values.len()]);
        let width = kernel.workgroup[0];
        let divided_by = |op: &Op| match *op {
            Op::Binary(op, a, by) if Position::is_global(&values, a, width) => {
                let by = values.constant_of(by).map_or(0, |by| by.bits as u32);
                match op {
                    BinaryOp::Div | BinaryOp::Rem => by,
                    BinaryOp::Shr => 1 << (by & 31),
                    BinaryOp::And => by.wrapping_add(1),
                    _ => 1,
                }
            }
            _ => 1,
        };
        let sizes = values.definitions.iter().flatten().map(divided_by);
        let sizes = sizes.filter(|size| size.is_power_of_two() && *size <= MOST && width.is_multiple_of(*size));
        sizes.max().unwrap_or(1)
    }

    /// A kernel that goes through all invocations of as many workgroups as
    /// [`Builtin::GroupsInRow`] says, `lanes` at a time, or `together` one after the other in
    /// each round.
    pub fn join(kernel: &'a Kernel, lanes: u32, together: u32) -> Kernel {
        let [_, height, depth] = kernel.workgroup;
        let values = Values::of(kernel, vec![false; kernel.values.len()]);
        let written_first = Divergence::homes(&kernel.body).into_values().flatten().collect();
        let mut joiner = Self { kernel, lanes, together, values, written_first };
        let mut start = Block::new();
        let row = joiner.begin(&mut start);
        let mut body = Block::new();
        (0..together).for_each(|number| joiner.invocation(&row, number, &mut body));
        let mut whole = Statement::For { index: row.round, start: row.zero, end: row.rounds, body };
        for (index, size) in [(row.y, height), (row.z, depth)] {
            if let Some(index) = index {
                let end = joiner.values.integer(&mut start, Scalar::U32, size as i64);
                whole = Statement::For { index, start: row.zero, end, body: vec![whole] };
            }
        }
        start.push(whole);
        let mut joined = Kernel { workgroup: [lanes, 1, 1], body: start, ..kernel.clone() };
        joined.values = joiner.values.scalars;
        Optimizer::run(&mut joined);
        joined
    }

    /// Invocations of a round, in all lanes.
    fn in_round(&self) -> u32 {
        self.lanes * self.together
    }

    /// Writes what is before the loop.
    fn begin(&mut self, out: &mut Block) -> Row {
        let [width, height, depth] = self.kernel.workgroup;
        let in_round = self.in_round() as i64;
        let v = &mut self.values;
        let group = v.emit(out, Scalar::U32, Op::Builtin(Builtin::GroupID(0)));
        let groups = v.emit(out, Scalar::U32, Op::Builtin(Builtin::GroupsInRow));
        let first = v.with(out, BinaryOp::Mul, group, width as i64);
        let span = v.with(out, BinaryOp::Mul, groups, width as i64);
        let zero = v.integer(out, Scalar::U32, 0);
        let round = v.new_value(Scalar::U32, None, false);
        let rounded_up = v.with(out, BinaryOp::Add, span, in_round - 1);
        let rounds = v.with(out, BinaryOp::Div, rounded_up, in_round);
        let [y, z] = [height, depth].map(|size| (size > 1).then(|| v.new_value(Scalar::U32, None, false)));
        Row { group, first, span, zero, round, rounds, y, z }
    }

    /// Writes the kernel for one invocation in each lane: those with this `number` in the round.
    fn invocation(&mut self, row: &Row, number: u32, body: &mut Block) {
        let v = &mut self.values;
        // Where the invocation is in the row.
        let before = v.with(body, BinaryOp::Mul, row.round, self.lanes as i64 * self.together as i64);
        let place = if self.lanes > 1 {
            let lane = v.emit(body, Scalar::U32, Op::Builtin(Builtin::Lane));
            v.binary(body, BinaryOp::Add, before, lane)
        } else {
            v.with(body, BinaryOp::Add, before, number as i64)
        };
        let global = v.binary(body, BinaryOp::Add, row.first, place);
        for (id, local) in (0..).zip(&self.kernel.locals) {
            if local.length.is_none() && !self.written_first.contains(&LocalID(id)) {
                let zero = Op::Constant(Constant { scalar: local.scalar, bits: 0 });
                let value = v.emit(body, local.scalar, zero);
                body.push(Statement::StoreLocal { id: LocalID(id), index: None, value });
            }
        }
        let mut own = Block::new();
        v.copy(&self.kernel.body, &mut HashMap::new(), None, &mut own);
        let (groups_before, x) = self.split_place(row, place, body);
        let group = self.values.binary(body, BinaryOp::Add, row.group, groups_before);
        let local = [x, row.y.unwrap_or(row.zero), row.z.unwrap_or(row.zero)];
        let position = Position { width: self.kernel.workgroup[0], global, group, local, zero: row.zero };
        let mut inside = position.rewrite(&mut self.values, &own);
        // (A workgroup is made of whole rounds, or the last one has less to do.)
        if self.kernel.workgroup[0].is_multiple_of(self.in_round()) {
            body.append(&mut inside);
        } else {
            let condition = self.values.emit(body, Scalar::Bool, Op::Compare(CompareOp::Lt, place, row.span));
            body.push(Statement::If { condition, then: inside, otherwise: Block::new() });
        }
    }

    /// Workgroups before a place in the row, and the position in its own workgroup.
    fn split_place(&mut self, row: &Row, place: ValueID, body: &mut Block) -> (ValueID, ValueID) {
        let (width, lanes) = (self.kernel.workgroup[0], self.lanes);
        let v = &mut self.values;
        if width == 1 {
            return (place, row.zero);
        }
        // Lanes of one workgroup only differ by their numbers, which nobody could see in a
        // quotient of their sum.
        if lanes > 1 && width.is_multiple_of(lanes) {
            let rounds = (width / lanes) as i64;
            let groups = v.with(body, BinaryOp::Div, row.round, rounds);
            let inner = v.integer(body, Scalar::U32, rounds);
            let inner = v.binary(body, BinaryOp::Rem, row.round, inner);
            let first = v.with(body, BinaryOp::Mul, inner, lanes as i64);
            let lane = v.emit(body, Scalar::U32, Op::Builtin(Builtin::Lane));
            return (groups, v.binary(body, BinaryOp::Add, first, lane));
        }
        let size = v.integer(body, Scalar::U32, width as i64);
        let groups = v.binary(body, BinaryOp::Div, place, size);
        (groups, v.binary(body, BinaryOp::Rem, place, size))
    }
}

/// Where an invocation is, now that its workgroup is a part of a row.
struct Position {
    width: u32,
    /// Among all invocations, along x.
    global: ValueID,
    /// The workgroup along x.
    group: ValueID,
    /// In the workgroup.
    local: [ValueID; 3],
    zero: ValueID,
}

impl Position {
    /// The body of an invocation that finds this position wherever it asks for its own, and
    /// goes on with the next round instead of returning.
    fn rewrite(&self, values: &mut Values, block: &Block) -> Block {
        let mut out = Block::new();
        for statement in block {
            out.push(match statement {
                Statement::Let(id, op) => Statement::Let(*id, self.operation(values, *id, *op)),
                Statement::Return => Statement::Continue,
                Statement::If { condition, then, otherwise } => {
                    let [then, otherwise] = [then, otherwise].map(|block| self.rewrite(values, block));
                    Statement::If { condition: *condition, then, otherwise }
                }
                Statement::For { index, start, end, body } => {
                    let body = self.rewrite(values, body);
                    Statement::For { index: *index, start: *start, end: *end, body }
                }
                Statement::While { head, condition, body } => {
                    let [head, body] = [head, body].map(|block| self.rewrite(values, block));
                    Statement::While { head, condition: *condition, body }
                }
                other => other.clone(),
            });
        }
        out
    }

    fn operation(&self, values: &Values, id: ValueID, op: Op) -> Op {
        // (An addition of zero is a copy, which the optimizer cannot see through, but every
        // compiler can.)
        let copy = |of: ValueID| Op::Binary(BinaryOp::Add, of, self.zero);
        match op {
            Op::Builtin(Builtin::GroupID(0)) => copy(self.group),
            Op::Builtin(Builtin::LocalID(axis)) => copy(self.local[axis as usize]),
            _ if Self::is_global(values, id, self.width) => copy(self.global),
            other => other,
        }
    }

    /// Whether a value is the position among all invocations, as [`Global::id`] computes it for
    /// workgroups of more than one.
    ///
    /// [`Global::id`]: crate::kernel::Global::id
    fn is_global(values: &Values, id: ValueID, width: u32) -> bool {
        let is = |id: ValueID, builtin: Builtin| values.definition(id) == Some(Op::Builtin(builtin));
        let is_first = |id: ValueID| match values.definition(id) {
            Some(Op::Binary(BinaryOp::Mul, a, b)) => [(a, b), (b, a)].into_iter().any(|(group, size)| {
                is(group, Builtin::GroupID(0)) && values.constant_of(size) == Some(Constant::u32(width))
            }),
            _ => false,
        };
        match values.definition(id) {
            Some(Op::Binary(BinaryOp::Add, a, b)) => {
                (is_first(a) && is(b, Builtin::LocalID(0))) || (is_first(b) && is(a, Builtin::LocalID(0)))
            }
            _ => false,
        }
    }
}
