//! Kernels as loops over many invocations.
//!
//! A processor is at its best in a long loop that does nothing but compute. Two things
//! make one of a kernel before it becomes machine code:
//!
//! - Invocations that need nothing of each other are not called one subgroup at a time. One
//!   run goes through all workgroups of a row ([`Builtin::GroupsInRow`]).
//! - Loops, this one among them, are divided, so that most of their rounds have nothing to ask
//!   ([`Divider`]).

mod bundler;

use super::analysis::{Analysis, Shape};
use crate::ir::loops::{Divider, Form, Values};
use crate::ir::*;
use bundler::Bundler;
use std::collections::HashMap;

/// A kernel as machine code goes through it.
pub(super) struct Rows {
    pub(super) kernel: Kernel,
    /// Lanes that a subgroup has now. One where the compiler finds vectors in a loop over
    /// invocations by itself.
    pub(super) lanes: u32,
}

impl Rows {
    /// Lanes for operations that wait for each other: a processor could start several registers of
    /// them until the first one is done.
    const FOR_CHAINS: u32 = 16;

    /// Whether one run goes through all workgroups of a row: no invocation can tell which
    /// others run beside it.
    pub(super) fn are_joined(kernel: &Kernel) -> bool {
        let is_together = |s: &Statement| {
            matches!(s, Statement::Barrier | Statement::StoreShared { .. })
                || matches!(
                    s,
                    Statement::TileZero(_)
                        | Statement::TileLoad { .. }
                        | Statement::TileStore { .. }
                        | Statement::TileMultiply { .. }
                )
                || matches!(
                    s,
                    Statement::Let(
                        _,
                        Op::Subgroup(..)
                            | Op::Shuffle(..)
                            | Op::Any(_)
                            | Op::All(_)
                            | Op::LoadShared { .. }
                            | Op::Builtin(
                                Builtin::Lane
                                    | Builtin::SubgroupID
                                    | Builtin::SubgroupSize
                                    | Builtin::SubgroupCount
                                    | Builtin::GroupsInRow
                            )
                    )
                )
        };
        // (The end of an invocation becomes the end of a round, which only the loop itself has.)
        let returns_from_loop = |s: &Statement| {
            matches!(s, Statement::For { .. } | Statement::While { .. })
                && s.contains(&|s| matches!(s, Statement::Return))
        };
        kernel.stage == Stage::Compute
            && !kernel.collective
            && kernel.shared.is_empty()
            && kernel.tiles.is_empty()
            && !kernel.contains(&is_together)
            && !kernel.contains(&returns_from_loop)
    }

    /// [`Divider::run`] with what is known about the lanes.
    fn divide(kernel: Kernel, lanes: u32, is_joined: bool) -> (Kernel, Form) {
        let analysis = Analysis::new(&kernel, lanes);
        let varying = (0..kernel.values.len() as u32).map(|id| analysis.shape(ValueID(id)) != Shape::Uniform);
        let varying = varying.collect();
        Divider::run(kernel, varying, lanes, is_joined)
    }

    /// Prepares a kernel for subgroups of `lanes`. `finds_vectors` says whether the compiler
    /// that comes next makes vectors of plain loops.
    pub(super) fn of(kernel: &Kernel, lanes: u32, finds_vectors: bool) -> Self {
        if !Self::are_joined(kernel) {
            return Self { kernel: Self::divide(kernel.clone(), lanes, false).0, lanes };
        }
        let (single, form) = Self::divide(Joiner::join(kernel, 1, Joiner::together(kernel)), 1, true);
        let is_plain = form == Form::Plain || kernel.workgroup[0] == 1;
        // Compilers know no products of four bytes that they could make of plain code.
        let has_products = single.uses(&|op| matches!(op, Op::Dot4 { .. }));
        if is_plain
            && (!finds_vectors || has_products)
            && let Some(kernel) = Bundler::run(&single)
        {
            return Self { kernel, lanes: Bundler::LANES };
        }
        if finds_vectors && is_plain {
            return Self { kernel: single, lanes: 1 };
        }
        // Nobody sees how many lanes there are.
        let lanes = if form == Form::Chains { lanes.max(Self::FOR_CHAINS) } else { lanes };
        Self { kernel: Self::divide(Joiner::join(kernel, lanes, 1), lanes, true).0, lanes }
    }
}

/// Puts the workgroups of a row into one.
struct Joiner;

impl Joiner {
    /// Statements of a kernel that is not written several times for neighbours.
    const LARGE: usize = 1000;

    /// How many neighbours reach the same place because they divide their position: a pixel
    /// has its colour together with the next one in most videos. One round for all of them
    /// has the same distance to the next one everywhere.
    fn together(kernel: &Kernel) -> u32 {
        const MOST: u32 = 4;
        let values = Values::of(kernel, vec![false; kernel.values.len()]);
        let width = kernel.workgroup[0];
        let returns = kernel.contains(&|s| matches!(s, Statement::Return));
        let divided = |op: &Op| match *op {
            Op::Binary(op @ (BinaryOp::Div | BinaryOp::Shr | BinaryOp::Rem | BinaryOp::And), a, by)
                if Own::is_position(&values, a, width) =>
            {
                let by = values.constant_of(by).map_or(0, |by| by.bits as u32);
                match op {
                    BinaryOp::Shr => 1 << (by & 31),
                    BinaryOp::And => by.wrapping_add(1),
                    _ => by,
                }
            }
            _ => 1,
        };
        let sizes = values.definitions.iter().flatten().map(divided);
        let sizes = sizes.filter(|size| size.is_power_of_two() && *size <= MOST && width.is_multiple_of(*size));
        // (Everything is written as often.)
        let is_large = Divider::size(&kernel.body) > Self::LARGE;
        if returns || is_large { 1 } else { sizes.max().unwrap_or(1) }
    }

    /// A kernel that goes through all invocations of as many workgroups as
    /// [`Builtin::GroupsInRow`] says, `lanes` at a time, or `together` one after the other in
    /// each round.
    fn join(kernel: &Kernel, lanes: u32, together: u32) -> Kernel {
        let [width, height, depth] = kernel.workgroup;
        // A workgroup of one invocation is one that keeps a processor busy: lanes do not share
        // it.
        let lanes = if width == 1 { 1 } else { lanes };
        let mut values = Values::of(kernel, vec![false; kernel.values.len()]);
        let mut body = Block::new();
        let mut start = Block::new();
        let v = &mut values;
        let group = v.emit(&mut start, Scalar::U32, Op::Builtin(Builtin::GroupID(0)));
        let groups = v.emit(&mut start, Scalar::U32, Op::Builtin(Builtin::GroupsInRow));
        let first = v.with(&mut start, BinaryOp::Mul, group, width as i64);
        let span = v.with(&mut start, BinaryOp::Mul, groups, width as i64);
        let zero = v.integer(&mut start, Scalar::U32, 0);

        let round = v.new_value(Scalar::U32, None, false);
        let in_round = lanes * together;
        let whole = v.with(&mut start, BinaryOp::Add, span, in_round as i64 - 1);
        let end = v.with(&mut start, BinaryOp::Div, whole, in_round as i64);
        let [y, z] = [height, depth].map(|size| (size > 1).then(|| v.new_value(Scalar::U32, None, false)));
        for number in 0..together {
            // Where the invocation is in the row.
            let before = v.with(&mut body, BinaryOp::Mul, round, in_round as i64);
            let place = if lanes > 1 {
                let lane = v.emit(&mut body, Scalar::U32, Op::Builtin(Builtin::Lane));
                v.binary(&mut body, BinaryOp::Add, before, lane)
            } else {
                v.with(&mut body, BinaryOp::Add, before, number as i64)
            };
            let position = v.binary(&mut body, BinaryOp::Add, first, place);
            for (id, local) in (0..).zip(&kernel.locals) {
                if local.length.is_none() {
                    let zero = Op::Constant(Constant { scalar: local.scalar, bits: 0 });
                    let value = v.emit(&mut body, local.scalar, zero);
                    body.push(Statement::StoreLocal { id: LocalID(id), index: None, value });
                }
            }
            let mut own = Block::new();
            v.copy(&kernel.body, &mut HashMap::new(), None, &mut own);
            let mut inside = Block::new();
            // Lanes of one workgroup only differ by their numbers, which nobody could see in a
            // quotient of their sum.
            let (before, local) = if width == 1 {
                (place, zero)
            } else if lanes > 1 && width.is_multiple_of(lanes) {
                let rounds = (width / lanes) as i64;
                let before = v.with(&mut body, BinaryOp::Div, round, rounds);
                let inner = v.integer(&mut body, Scalar::U32, rounds);
                let inner = v.binary(&mut body, BinaryOp::Rem, round, inner);
                let first = v.with(&mut body, BinaryOp::Mul, inner, lanes as i64);
                let lane = v.emit(&mut body, Scalar::U32, Op::Builtin(Builtin::Lane));
                (before, v.binary(&mut body, BinaryOp::Add, first, lane))
            } else {
                let size = v.integer(&mut body, Scalar::U32, width as i64);
                let before = v.binary(&mut body, BinaryOp::Div, place, size);
                (before, v.binary(&mut body, BinaryOp::Rem, place, size))
            };
            let group = v.binary(&mut body, BinaryOp::Add, group, before);
            Own { width, position, group, local, zero, y, z }.block(v, &own, &mut inside);
            // (A workgroup is made of whole rounds, or the last one has less to do.)
            if width.is_multiple_of(in_round) {
                body.append(&mut inside);
            } else {
                let condition = v.emit(&mut body, Scalar::Bool, Op::Compare(CompareOp::Lt, place, span));
                body.push(Statement::If { condition, then: inside, otherwise: Block::new() });
            }
        }
        let mut whole = Statement::For { index: round, start: zero, end, body };
        for (index, size) in [(y, height), (z, depth)] {
            if let Some(index) = index {
                let end = v.integer(&mut start, Scalar::U32, size as i64);
                whole = Statement::For { index, start: zero, end, body: vec![whole] };
            }
        }
        start.push(whole);
        let mut joined = Kernel { workgroup: [lanes, 1, 1], body: start, ..kernel.clone() };
        joined.values = values.scalars;
        Optimizer::run(&mut joined);
        joined
    }
}

/// What an invocation finds in place of its position in a workgroup.
struct Own {
    width: u32,
    /// Among all invocations.
    position: ValueID,
    /// The workgroup, and the place in it, along x.
    group: ValueID,
    local: ValueID,
    zero: ValueID,
    y: Option<ValueID>,
    z: Option<ValueID>,
}

impl Own {
    fn block(&self, values: &mut Values, block: &Block, out: &mut Block) {
        for statement in block {
            match statement {
                Statement::Let(id, op) => self.operation(values, *id, *op, out),
                Statement::Return => out.push(Statement::Continue),
                Statement::If { condition, then, otherwise } => {
                    let [then, otherwise] = [then, otherwise].map(|block| self.inner(values, block));
                    out.push(Statement::If { condition: *condition, then, otherwise });
                }
                Statement::For { index, start, end, body } => {
                    let body = self.inner(values, body);
                    out.push(Statement::For { index: *index, start: *start, end: *end, body });
                }
                Statement::While { head, condition, body } => {
                    let [head, body] = [head, body].map(|block| self.inner(values, block));
                    out.push(Statement::While { head, condition: *condition, body });
                }
                other => out.push(other.clone()),
            }
        }
    }

    fn inner(&self, values: &mut Values, block: &Block) -> Block {
        let mut out = Block::new();
        self.block(values, block, &mut out);
        out
    }

    /// Whether a value is the position among all invocations, as [`Global::id`] computes it for
    /// workgroups of more than one.
    ///
    /// [`Global::id`]: crate::kernel::Global::id
    fn is_position(values: &Values, id: ValueID, width: u32) -> bool {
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

    fn operation(&self, values: &mut Values, id: ValueID, op: Op, out: &mut Block) {
        // (An addition of zero is a copy, which the optimizer cannot see through, but every
        // compiler can.)
        let copy = |of: ValueID| Op::Binary(BinaryOp::Add, of, self.zero);
        let op = match op {
            Op::Builtin(Builtin::GroupID(0)) => copy(self.group),
            Op::Builtin(Builtin::LocalID(0)) => copy(self.local),
            Op::Builtin(Builtin::LocalID(axis)) => copy(if axis == 1 { self.y } else { self.z }.unwrap_or(self.zero)),
            _ if Self::is_position(values, id, self.width) => copy(self.position),
            other => other,
        };
        out.push(Statement::Let(id, op));
    }
}
