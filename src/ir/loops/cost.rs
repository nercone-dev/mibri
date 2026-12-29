//! What a loop through invocations costs a processor: one invocation after the other, or one in
//! each lane.
//!
//! No result of a kernel depends on these numbers. They only have to tell apart what differs by a
//! factor of two. They were found with some 30 kernels from pictures, language models, games and
//! compression, each written in all ways and measured on an M5 and a Ryzen 9 5900XT.

use super::form::Survey;
use super::{Loop, Values};
use crate::ir::*;
use std::collections::{HashMap, HashSet};

/// Cycles that an invocation takes, about.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Cost {
    /// If they run one after the other.
    pub(super) single: f64,
    /// If each has a lane of its own.
    pub(super) lanes: f64,
}

/// How far it is from the number or place of one invocation to that of the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Distance {
    /// This far, or nothing if all have the same.
    Known(i64),
    /// Always the same, but not known.
    Even,
    /// Any.
    Scattered,
}

/// Instructions in a block, without the loops inside of it.
#[derive(Clone, Copy, Debug, Default)]
struct Work {
    /// For one invocation.
    single: f64,
    /// For a row of them.
    row: f64,
}

/// Computes the costs of a loop through invocations.
pub(super) struct Estimate<'a> {
    values: &'a Values,
    locals: &'a [Local],
    invocations: &'a Loop<'a>,
    /// Whether the compiler makes vectors of loops where that is possible.
    finds_vectors: bool,
    /// The values that were looked at.
    distances: HashMap<ValueID, Distance>,
    /// Variables that do not hold the same in all invocations.
    varying: HashSet<LocalID>,
    /// Whether invocations read from places far from each other in a loop.
    is_far: bool,
}

impl Distance {
    const NONE: Self = Self::Known(0);

    fn plus(self, other: Self, times: i64) -> Self {
        match (self, other) {
            (Self::Known(a), Self::Known(b)) => Self::Known(a.wrapping_add(b.wrapping_mul(times))),
            (Self::Scattered, _) | (_, Self::Scattered) => Self::Scattered,
            _ => Self::Even,
        }
    }

    fn times(self, by: Option<i64>) -> Self {
        match (self, by) {
            (Self::Known(0), _) => Self::NONE,
            (Self::Known(step), Some(by)) => Self::Known(step.wrapping_mul(by)),
            (Self::Known(_) | Self::Even, _) => Self::Even,
            (Self::Scattered, _) => Self::Scattered,
        }
    }
}

impl Work {
    /// The same instruction for one invocation and for a row.
    fn add(&mut self, count: f64) {
        self.single += count;
        self.row += count * Estimate::REGISTERS;
    }

    /// One for each lane, and so many `more` of them.
    fn add_by_lane(&mut self, count: f64, more: f64) {
        self.single += count;
        self.row += (count + more) * Estimate::LANES;
    }
}

impl<'a> Estimate<'a> {
    /// Instructions that start in a cycle, for one invocation and for rows.
    const PORTS: f64 = 4.0;
    const ROW_PORTS: f64 = 3.0;
    const LANES: f64 = 8.0;
    /// Registers that a row takes: one or two.
    const REGISTERS: f64 = 1.5;
    /// How many times as fast a loop gets that the compiler makes vectors of.
    const VECTORS: f64 = 4.0;
    /// How much longer a compiler that finds no vectors takes for one invocation.
    const PLAIN_COMPILER: f64 = 1.5;
    /// Instructions that a processor could do meanwhile if it takes a branch that depends on data, and
    /// finds out now and then that it was the wrong one. Rows go both ways.
    const BRANCH: f64 = 20.0;
    /// Rounds of a loop, where nobody knows.
    const ROUNDS: f64 = 64.0;
    /// How much longer rows are in a loop that lanes leave at different times.
    const WAITING: f64 = 1.5;
    /// What an access takes for each lane beside itself: at even distances that are small or large
    /// (where many are in the same set of a cache), and where each place has to be computed.
    const NEAR: f64 = 0.5;
    const FAR_LOAD: f64 = 1.5;
    const FAR_STORE: f64 = 6.0;
    const SCATTERED: f64 = 4.0;
    /// Bytes from lane to lane that are near.
    const NEAR_BYTES: i64 = 256;

    /// The costs, and whether there is room for more lanes: loops where they only compute, and wait
    /// for the round before.
    pub(super) fn of(
        values: &'a Values,
        locals: &'a [Local],
        invocations: &'a Loop<'a>,
        finds_vectors: bool,
    ) -> (Cost, bool) {
        let (distances, varying) = (HashMap::new(), HashSet::new());
        let mut estimate = Self { values, locals, invocations, finds_vectors, distances, varying, is_far: false };
        loop {
            let known = estimate.varying.len();
            estimate.find_distances(invocations.body, false);
            if known == estimate.varying.len() {
                break;
            }
        }
        let mut around = Work::default();
        let mut loops = Cost::default();
        estimate.statements(invocations.body, false, &mut around, &mut loops);
        let around = estimate.cost_of(&around, 0.0);
        let has_room = loops.lanes > around.lanes && !estimate.is_far;
        (Cost { single: around.single + loops.single, lanes: around.lanes + loops.lanes }, has_room)
    }

    /// Notes the distances of all values, in the order in which they are computed, and the variables that
    /// invocations write different numbers to, or not all of them.
    fn find_distances(&mut self, block: &Block, is_split: bool) {
        for statement in block {
            let mut is_split = is_split;
            match statement {
                Statement::Let(id, op) => {
                    let distance = self.distance_of(op);
                    self.distances.insert(*id, distance);
                }
                Statement::StoreLocal { id, index: None, value } => {
                    if is_split || self.distance(*value) != Distance::NONE {
                        self.varying.insert(*id);
                    }
                }
                Statement::If { condition, .. } => is_split |= self.distance(*condition) != Distance::NONE,
                Statement::For { index, start, end, .. } => {
                    let distance = self.distance(*start);
                    self.distances.insert(*index, distance);
                    is_split |= self.differs([*start, *end]);
                }
                Statement::While { head, condition, body } => {
                    self.find_distances(head, is_split);
                    let is_split = is_split || self.distance(*condition) != Distance::NONE;
                    self.find_distances(body, is_split);
                    continue;
                }
                _ => {}
            }
            statement.blocks().into_iter().flatten().for_each(|block| self.find_distances(block, is_split));
        }
    }

    fn differs(&self, values: [ValueID; 2]) -> bool {
        values.into_iter().any(|id| self.distance(id) != Distance::NONE)
    }

    /// The distance of a value that was looked at. Those from outside of the loop are the same.
    fn distance(&self, id: ValueID) -> Distance {
        if id == self.invocations.index {
            return Distance::Known(1);
        }
        self.distances.get(&id).copied().unwrap_or(Distance::NONE)
    }

    /// The distance of what an operation gives, from those of its operands.
    fn distance_of(&self, op: &Op) -> Distance {
        let of = |id: ValueID| self.distance(id);
        let number = |id: ValueID| self.values.constant_of(id).map(|constant| constant.bits as i64);
        match *op {
            Op::Cast(a) | Op::Bitcast(a) if self.values.scalar(a).is_integer() => of(a),
            Op::Binary(BinaryOp::Add, a, b) => of(a).plus(of(b), 1),
            Op::Binary(BinaryOp::Sub, a, b) => of(a).plus(of(b), -1),
            Op::Binary(BinaryOp::Mul, a, b) => match (of(a), of(b)) {
                (Distance::NONE, other) => other.times(number(a)),
                (other, Distance::NONE) => other.times(number(b)),
                _ => Distance::Scattered,
            },
            Op::Binary(BinaryOp::Shl, a, by) => of(a).times(number(by).map(|by| 1i64.wrapping_shl(by as u32))),
            // (Mostly so, except where a row or a picture ends.)
            Op::Binary(BinaryOp::Min | BinaryOp::Max | BinaryOp::Rem | BinaryOp::And, a, b) => match (of(a), of(b)) {
                (Distance::NONE, other) | (other, Distance::NONE) => other,
                _ => Distance::Scattered,
            },
            Op::Binary(BinaryOp::Div | BinaryOp::Shr, a, b) if of(b) == Distance::NONE => match of(a) {
                Distance::Known(0) => Distance::NONE,
                Distance::Known(_) => Distance::Known(1),
                other => other,
            },
            Op::LoadLocal { id, index: None } if !self.varying.contains(&id) => Distance::NONE,
            Op::LoadLocal { .. } | Op::Atomic { .. } | Op::CompareExchange { .. } => Distance::Scattered,
            // The same if all is that it is made of.
            mut op => {
                let mut is_same = true;
                op.operands(&mut |id| is_same &= of(*id) == Distance::NONE);
                if is_same { Distance::NONE } else { Distance::Scattered }
            }
        }
    }

    /// What a block of a loop takes, with the loops in it.
    fn block(&mut self, block: &Block, around: &Statement) -> Cost {
        let (mut work, mut loops) = (Work::default(), Cost::default());
        self.statements(block, true, &mut work, &mut loops);
        let mut own = self.cost_of(&work, Chain::longest(self.values, block));
        // (Sums get lanes of their own, whatever the compiler does.)
        let is_sum = |block: &Block| !block.iter().any(|s| s.contains(&|s| matches!(s, Statement::Store { .. })));
        if (self.finds_vectors || is_sum(block)) && self.is_vector(around) {
            own.single = work.single / Self::PORTS / Self::VECTORS;
        }
        Cost { single: own.single + loops.single, lanes: own.lanes + loops.lanes }
    }

    /// What instructions take of which so many cycles have to come one after the other.
    fn cost_of(&self, work: &Work, chain: f64) -> Cost {
        let more = if self.finds_vectors { 1.0 } else { Self::PLAIN_COMPILER };
        let single = (work.single / Self::PORTS * more).max(chain);
        Cost { single, lanes: work.row / Self::ROW_PORTS / Self::LANES }
    }

    fn is_vector(&self, statement: &Statement) -> bool {
        let mut survey = Survey::new(self.values, self.locals, self.invocations, true);
        survey.block(std::slice::from_ref(statement), None);
        survey.is_vector_along()
    }

    fn statements(&mut self, block: &Block, is_in_loop: bool, work: &mut Work, loops: &mut Cost) {
        for statement in block {
            match statement {
                Statement::Let(id, op) => self.operation(*id, op, is_in_loop, work),
                Statement::Store { address, value } => {
                    self.access(address, self.values.scalar(*value), true, is_in_loop, work);
                }
                Statement::StoreLocal { index: Some(index), .. } => self.array(*index, work),
                Statement::If { condition, then, otherwise } => {
                    work.add(1.0);
                    let is_store = |s: &Statement| matches!(s, Statement::StoreLocal { index: None, .. });
                    let is_small = [then, otherwise].into_iter().flatten().all(is_store);
                    // (Compilers write small ones without a branch.)
                    if !is_small && self.distance(*condition) != Distance::NONE {
                        work.single += Self::BRANCH;
                    }
                    for block in [then, otherwise] {
                        self.statements(block, is_in_loop, work, loops);
                    }
                }
                Statement::For { start, end, body, .. } => {
                    let ends = [*start, *end];
                    let rounds = match ends.map(|id| self.values.constant_of(id).and_then(Constant::as_integer)) {
                        [Some(start), Some(end)] => (end - start).max(0) as f64,
                        _ => Self::ROUNDS,
                    };
                    let inside = self.block(body, statement);
                    Self::add_loop(loops, inside, rounds, self.differs(ends));
                }
                Statement::While { head, condition, body } => {
                    let [head, body] = [head, body].map(|block| self.block(block, statement));
                    let inside = Cost { single: head.single + body.single, lanes: head.lanes + body.lanes };
                    Self::add_loop(loops, inside, Self::ROUNDS, self.distance(*condition) != Distance::NONE);
                }
                _ => {}
            }
        }
    }

    fn add_loop(loops: &mut Cost, inside: Cost, rounds: f64, waits: bool) {
        loops.single += inside.single * rounds;
        loops.lanes += inside.lanes * rounds * if waits { Self::WAITING } else { 1.0 };
    }

    fn operation(&mut self, id: ValueID, op: &Op, is_in_loop: bool, work: &mut Work) {
        let scalar = self.values.scalar(id);
        match op {
            Op::Load(address) => self.access(address, scalar, false, is_in_loop, work),
            Op::LoadLocal { index: Some(index), .. } => self.array(*index, work),
            Op::Atomic { .. } | Op::CompareExchange { .. } => work.add_by_lane(5.0, Self::SCATTERED),
            Op::Constant(_) | Op::Builtin(_) | Op::Argument(_) | Op::LoadLocal { .. } => {}
            // Mostly parts of addresses, for which there is no instruction.
            Op::Binary(BinaryOp::Add | BinaryOp::Mul, ..) | Op::Cast(_)
                if matches!(scalar, Scalar::I64 | Scalar::U64) => {}
            Op::Binary(BinaryOp::Div | BinaryOp::Rem, _, by) if scalar.is_integer() => {
                if self.values.constant_of(*by).is_some() { work.add(3.0) } else { work.add_by_lane(12.0, 0.0) }
            }
            // (Calls of functions.)
            Op::Binary(BinaryOp::Rem | BinaryOp::Atan2, ..) => work.add_by_lane(40.0, 0.0),
            Op::Unary(op, _) if op.is_transcendental() => work.add_by_lane(40.0, 0.0),
            Op::Binary(BinaryOp::Div, ..) | Op::Unary(UnaryOp::Sqrt | UnaryOp::Rsqrt, _) => work.add(8.0),
            Op::Cast(a) if scalar == Scalar::F16 || self.values.scalar(*a) == Scalar::F16 => {
                (work.single, work.row) = (work.single + 10.0, work.row + 2.0 * Self::REGISTERS);
            }
            Op::Dot4 { .. } => (work.single, work.row) = (work.single + 12.0, work.row + 4.0),
            _ => work.add(1.0),
        }
    }

    /// An element of a private array, which has a row for each.
    fn array(&self, index: ValueID, work: &mut Work) {
        if self.distance(index) == Distance::NONE { work.add(1.0) } else { work.add_by_lane(1.0, Self::SCATTERED) }
    }

    fn access(&mut self, address: &Address, scalar: Scalar, is_store: bool, is_in_loop: bool, work: &mut Work) {
        let mut place = self.distance(address.index);
        if let Some(base) = address.base {
            place = place.plus(self.distance(base), 1);
        }
        place = place.times(Some(address.stride as i64));
        if let Root::Pointer(pointer) = address.root
            && self.distance(pointer) != Distance::NONE
        {
            place = Distance::Scattered;
        }
        if address.bound.is_some() {
            work.add(1.0);
        }
        if scalar == Scalar::F16 {
            (work.single, work.row) = (work.single + 10.0, work.row + 2.0);
        }
        let more = match place {
            Distance::Known(0) => {
                work.single += 1.0;
                work.row += 1.0;
                return;
            }
            Distance::Known(bytes) if bytes == scalar.size() as i64 => return work.add(1.0),
            Distance::Known(bytes) if bytes.abs() <= Self::NEAR_BYTES => Self::NEAR,
            Distance::Known(_) | Distance::Even if is_store => Self::FAR_STORE,
            Distance::Known(_) | Distance::Even => Self::FAR_LOAD,
            Distance::Scattered => Self::SCATTERED,
        };
        self.is_far |= is_in_loop && more != Self::NEAR;
        work.add_by_lane(1.0, more);
    }
}

/// Operations in a loop each of which waits for the one before, from round to round.
struct Chain<'a> {
    values: &'a Values,
    /// Cycles from the start of a round until something is there, if it waits for the round before.
    known: HashMap<ValueID, f64>,
    held: HashMap<LocalID, f64>,
}

impl<'a> Chain<'a> {
    /// Cycles that a round has to wait at least.
    fn longest(values: &'a Values, body: &Block) -> f64 {
        let mut held = HashMap::new();
        Statement::walk(body, &mut |statement| {
            if let Statement::StoreLocal { id, index: None, .. } = statement {
                held.insert(*id, 0.0);
            }
        });
        let mut chain = Self { values, known: HashMap::new(), held };
        chain.block(body, None);
        chain.held.into_values().fold(0.0, f64::max)
    }

    /// `asked` is when it is known whether the block is for this round.
    fn block(&mut self, block: &Block, asked: Option<f64>) {
        for statement in block {
            match statement {
                Statement::Let(id, Op::LoadLocal { id: local, index: None }) => {
                    if let Some(since) = self.held.get(local) {
                        self.known.insert(*id, *since);
                    }
                }
                Statement::Let(id, op) => {
                    let mut since: Option<f64> = None;
                    let mut operands = *op;
                    operands.operands(&mut |id| {
                        if let Some(known) = self.known.get(id) {
                            since = Some(since.map_or(*known, |since| since.max(*known)));
                        }
                    });
                    if let Some(since) = since {
                        self.known.insert(*id, since + self.latency(*id, op));
                    }
                }
                Statement::StoreLocal { id, index: None, value } => {
                    let since = [self.known.get(value).copied(), asked].into_iter().flatten().reduce(f64::max);
                    if let Some(held) = self.held.get_mut(id) {
                        // (Where nothing waits, the variable is new in each round.)
                        *held = since.unwrap_or(0.0);
                    }
                }
                Statement::If { condition, then, otherwise } => {
                    let own = self.known.get(condition).map(|since| since + 1.0);
                    let asked = [own, asked].into_iter().flatten().reduce(f64::max);
                    self.block(then, asked);
                    self.block(otherwise, asked);
                }
                // (Loops inside have a chain of their own.)
                _ => {}
            }
        }
    }

    fn latency(&self, id: ValueID, op: &Op) -> f64 {
        let is_float = self.values.scalar(id).is_float();
        match op {
            Op::Load(_) | Op::LoadLocal { .. } => 5.0,
            Op::Unary(UnaryOp::Sqrt | UnaryOp::Rsqrt, _) => 14.0,
            Op::Binary(BinaryOp::Div | BinaryOp::Rem, _, by) if self.values.constant_of(*by).is_none() => 10.0,
            Op::Binary(BinaryOp::Mul | BinaryOp::MulHigh, ..) => 3.0,
            Op::Binary(..) | Op::Fma(..) | Op::Unary(..) if is_float => 4.0,
            Op::Cast(a) if is_float || self.values.scalar(*a).is_float() => 3.0,
            Op::Cast(_) | Op::Bitcast(_) => 0.0,
            _ => 1.0,
        }
    }
}
