//! Loops that add up numbers whose order does not matter, with a round in each lane.
//!
//! These are integers, and floats of which the kernel says so ([`Local::any_order`]).

use crate::ir::loops::{Divider, Values};
use crate::ir::*;
use std::collections::{HashMap, HashSet};

/// Gives the rounds of loops that add up numbers to lanes, in a kernel that has only one.
/// Everything else is the same in all lanes, and done once.
pub struct SumVectorizer {
    values: Values,
    locals: Vec<Local>,
    has_changed: bool,
    /// Whether loops count that read memory in any way, before anyone took their questions out.
    takes_any_load: bool,
}

/// How much a kernel does, in statements that run.
#[derive(Clone, Copy, Default)]
struct Work {
    /// In loops that add up numbers.
    summing: u64,
    other: u64,
}

/// What a loop adds up: the variable, and how two sums become one.
struct Sum {
    id: LocalID,
    op: BinaryOp,
    /// The value that the variable is read as.
    before: ValueID,
    /// The value it becomes.
    after: ValueID,
}

/// A loop that adds up numbers.
struct SumLoop<'a> {
    index: ValueID,
    start: ValueID,
    end: ValueID,
    body: &'a Block,
    /// The values that are computed in the loop.
    inside: HashSet<ValueID>,
    /// By how much numbers of 64 bits grow from one round to the next.
    steps: HashMap<ValueID, i64>,
    sums: Vec<Sum>,
}

impl Sum {
    /// The same between lanes.
    fn reduction(&self) -> SubgroupOp {
        match self.op {
            BinaryOp::Min => SubgroupOp::Min,
            BinaryOp::Max => SubgroupOp::Max,
            BinaryOp::And => SubgroupOp::And,
            BinaryOp::Or => SubgroupOp::Or,
            BinaryOp::Xor => SubgroupOp::Xor,
            BinaryOp::Mul => SubgroupOp::Mul,
            _ => SubgroupOp::Add,
        }
    }
}

impl SumVectorizer {
    /// Enough to fill several registers, as products and sums take some time each.
    pub const LANES: u32 = 16;

    /// Rounds of a loop, where nobody knows how many there are.
    const USUAL_ROUNDS: u64 = 64;
    /// How many times as much a kernel has to do in such loops as beside them. There it loses its
    /// lanes, which costs more than those of a sum are worth: they read from places of their own
    /// otherwise, one after the other.
    const WORTH: u64 = 2;

    fn of(kernel: &Kernel, takes_any_load: bool) -> Self {
        let values = Values::of(kernel, vec![false; kernel.values.len()]);
        Self { values, locals: kernel.locals.clone(), has_changed: false, takes_any_load }
    }

    /// Whether a kernel has sums that no compiler makes vectors of by itself: of products of four
    /// bytes, for which it knows no instruction, and the largest or smallest of floats, among which
    /// may be a NaN.
    pub fn is_needed(kernel: &Kernel) -> bool {
        let has_products = kernel.uses(&|op| matches!(op, Op::Dot4 { .. }));
        let is_extreme = |op: &Op| match op {
            Op::Binary(BinaryOp::Min | BinaryOp::Max, a, _) => kernel.scalar(*a) == Scalar::F32,
            _ => false,
        };
        has_products || kernel.locals.iter().any(|local| local.any_order) && kernel.uses(&is_extreme)
    }

    /// Whether a kernel, before its loops were divided, mostly adds up numbers in loops.
    pub fn is_worth_it(kernel: &Kernel) -> bool {
        let Work { summing, other } = Self::of(kernel, true).work(&kernel.body);
        summing >= other.saturating_mul(Self::WORTH)
    }

    fn work(&self, block: &Block) -> Work {
        let mut all = Work::default();
        for statement in block {
            let times = match statement {
                Statement::For { index, start, end, body } => {
                    let rounds = self.rounds([*start, *end]);
                    if self.sum_loop(*index, [*start, *end], body).is_some() {
                        all.summing = all.summing.saturating_add(rounds.saturating_mul(body.len() as u64));
                        continue;
                    }
                    rounds
                }
                Statement::While { .. } => Self::USUAL_ROUNDS,
                _ => 1,
            };
            all.other = all.other.saturating_add(1);
            for block in statement.blocks().into_iter().flatten() {
                let inside = self.work(block);
                all.summing = all.summing.saturating_add(inside.summing.saturating_mul(times));
                all.other = all.other.saturating_add(inside.other.saturating_mul(times));
            }
        }
        all
    }

    fn rounds(&self, ends: [ValueID; 2]) -> u64 {
        let [start, end] = ends.map(|id| self.values.constant_of(id).and_then(Constant::as_integer));
        match (start, end) {
            (Some(start), Some(end)) => (end - start).clamp(0, u64::MAX as i128) as u64,
            _ => Self::USUAL_ROUNDS,
        }
    }

    /// `None` if there is no such loop.
    pub fn run(kernel: &Kernel) -> Option<Kernel> {
        // (All lanes would do these, or have an array of their own.)
        let is_atomic = |op: &Op| matches!(op, Op::Atomic { .. } | Op::CompareExchange { .. });
        if kernel.uses(&is_atomic) || kernel.locals.iter().any(|local| local.length.is_some()) {
            return None;
        }
        let mut vectorizer = Self::of(kernel, false);
        let body = vectorizer.block(&kernel.body);
        if !vectorizer.has_changed {
            return None;
        }
        let mut changed = Kernel { workgroup: [Self::LANES, 1, 1], body, ..kernel.clone() };
        (changed.values, changed.locals) = (vectorizer.values.scalars, vectorizer.locals);
        Optimizer::run(&mut changed);
        debug_assert_eq!(Validator::check(&changed), Ok(()));
        Some(changed)
    }

    fn block(&mut self, block: &Block) -> Block {
        let mut out = Block::new();
        for statement in block {
            match statement {
                Statement::For { index, start, end, body } => {
                    if let Some(sum_loop) = self.sum_loop(*index, [*start, *end], body) {
                        self.vectorize(&sum_loop, &mut out);
                        self.has_changed = true;
                    } else {
                        let body = self.block(body);
                        out.push(Statement::For { index: *index, start: *start, end: *end, body });
                    }
                }
                Statement::If { condition, then, otherwise } => {
                    let [then, otherwise] = [then, otherwise].map(|block| self.block(block));
                    out.push(Statement::If { condition: *condition, then, otherwise });
                }
                Statement::While { head, condition, body } => {
                    let [head, body] = [head, body].map(|block| self.block(block));
                    out.push(Statement::While { head, condition: *condition, body });
                }
                other => out.push(other.clone()),
            }
        }
        out
    }

    /// What a loop adds up, if it does nothing else, and reads memory at even distances without
    /// a question.
    fn sum_loop<'a>(&self, index: ValueID, [start, end]: [ValueID; 2], body: &'a Block) -> Option<SumLoop<'a>> {
        // (Rounds are counted with 32 bits.)
        if !self.values.scalar(index).is_integer32() {
            return None;
        }
        let mut inside = HashSet::from([index]);
        Divider::assigned(body, &mut inside);
        let steps = self.steps(index, body, &inside);
        let mut found = SumLoop { index, start, end, body, inside, steps, sums: Vec::new() };
        let mut read: HashMap<LocalID, ValueID> = HashMap::new();
        for statement in body {
            match statement {
                Statement::Let(_, Op::Load(address)) if self.takes_any_load || self.is_even(address, &found) => {}
                Statement::Let(_, Op::Load(_)) => return None,
                Statement::Let(id, Op::LoadLocal { id: local, index: None }) => {
                    if read.insert(*local, *id).is_some() {
                        return None;
                    }
                }
                Statement::Let(_, op) if op.is_pure() => {}
                Statement::StoreLocal { id, index: None, value } => {
                    let sum = self.sum(*id, *read.get(id)?, *value)?;
                    if found.sums.iter().any(|other| other.id == sum.id) {
                        return None;
                    }
                    found.sums.push(sum);
                }
                _ => return None,
            }
        }
        // Nobody else may see what a sum is on the way.
        let mut operands = Vec::new();
        body.iter().for_each(|statement| statement.collect_operands(&mut operands));
        let is_used_once = |value: ValueID| operands.iter().filter(|operand| **operand == value).count() == 1;
        let is_alone = |sum: &Sum| is_used_once(sum.before) && is_used_once(sum.after);
        let is_complete = !found.sums.is_empty() && found.sums.len() == read.len();
        (is_complete && found.sums.iter().all(is_alone)).then_some(found)
    }

    /// Whether a load without a question goes on by the same distance in each round.
    fn is_even(&self, address: &Address, around: &SumLoop<'_>) -> bool {
        let is_first = self.values.constant_of(address.index).is_some_and(|index| index.bits == 0);
        let is_root_fixed = match address.root {
            Root::Parameter(_) => true,
            Root::Pointer(pointer) => !around.inside.contains(&pointer),
        };
        let step = match address.base {
            Some(base) if around.inside.contains(&base) => around.steps.get(&base).copied(),
            _ => Some(0),
        };
        address.bound.is_none()
            && is_first
            && is_root_fixed
            && step.is_some_and(|step| (0..=Divider::MOST_STEP).contains(&step))
    }

    /// The sum that a variable becomes, if it is one whose parts can be added in any order.
    fn sum(&self, id: LocalID, before: ValueID, after: ValueID) -> Option<Sum> {
        let scalar = self.values.scalar(after);
        let has_any_order = scalar.is_integer32() || scalar == Scalar::F32 && self.locals[id.0 as usize].any_order;
        let op = match self.values.definition(after)? {
            Op::Binary(BinaryOp::Sub, a, b) if a == before && b != before => BinaryOp::Add,
            Op::Binary(op, a, b) if (a == before) != (b == before) => op,
            Op::Fma(a, b, c) if c == before && a != before && b != before => BinaryOp::Add,
            _ => return None,
        };
        let is_known = match op {
            BinaryOp::Add | BinaryOp::Mul | BinaryOp::Min | BinaryOp::Max => true,
            BinaryOp::And | BinaryOp::Or | BinaryOp::Xor => scalar.is_integer(),
            _ => false,
        };
        (has_any_order && is_known).then_some(Sum { id, op, before, after })
    }

    /// By how much numbers of 64 bits grow from one round to the next, as far as that is always
    /// the same. (Those from outside of the loop do not, and are not listed.)
    fn steps(&self, index: ValueID, body: &Block, inside: &HashSet<ValueID>) -> HashMap<ValueID, i64> {
        let mut steps: HashMap<ValueID, i64> = HashMap::new();
        for statement in body {
            let Statement::Let(id, op) = statement else { continue };
            if self.values.scalar(*id) != Scalar::U64 {
                continue;
            }
            let of = |id: ValueID| if inside.contains(&id) { steps.get(&id).copied() } else { Some(0) };
            let step = match *op {
                Op::Constant(_) => Some(0),
                Op::Cast(a) if a == index => Some(1),
                Op::Binary(BinaryOp::Add, a, b) => of(a).zip(of(b)).and_then(|(a, b)| a.checked_add(b)),
                Op::Binary(BinaryOp::Sub, a, b) => of(a).zip(of(b)).and_then(|(a, b)| a.checked_sub(b)),
                Op::Binary(BinaryOp::Mul, a, by) => {
                    let by = self.values.constant_of(by).map(|by| by.bits as i64);
                    of(a).zip(by).and_then(|(a, by)| a.checked_mul(by))
                }
                _ => None,
            };
            steps.extend(step.map(|step| (*id, step)));
        }
        steps
    }

    /// Writes a loop whose rounds do as many of the old ones as there are lanes, the sums of all
    /// lanes together, and the old loop for the rounds that are left.
    fn vectorize(&mut self, old: &SumLoop<'_>, out: &mut Block) {
        let v = &mut self.values;
        let [first, last] = [old.start, old.end].map(|id| v.cast(out, id, Scalar::I64));
        let count = v.binary(out, BinaryOp::Sub, last, first);
        let count = v.with(out, BinaryOp::Max, count, 0);
        let rounds = v.with(out, BinaryOp::Div, count, Self::LANES as i64);
        let done = v.with(out, BinaryOp::Mul, rounds, Self::LANES as i64);
        let rest = v.binary(out, BinaryOp::Add, first, done);
        let (rounds, rest) = (v.cast(out, rounds, Scalar::U32), v.cast(out, rest, v.scalar(old.index)));
        let zero = v.integer(out, Scalar::U32, 0);

        // What each lane adds up.
        let mut parts = Vec::new();
        for sum in &old.sums {
            let scalar = v.scalar(sum.after);
            self.locals.push(Local::variable(scalar));
            let part = LocalID(self.locals.len() as u32 - 1);
            let value = v.emit(out, scalar, Op::Constant(sum.reduction().identity(scalar)));
            out.push(Statement::StoreLocal { id: part, index: None, value });
            parts.push(part);
        }
        let round = v.new_value(Scalar::U32, None, false);
        let body = self.lanes_body(old, &parts, round, zero);
        out.push(Statement::For { index: round, start: zero, end: rounds, body });

        let v = &mut self.values;
        for (sum, part) in old.sums.iter().zip(&parts) {
            let scalar = v.scalar(sum.after);
            let all = v.emit(out, scalar, Op::LoadLocal { id: *part, index: None });
            let all = v.emit(out, scalar, Op::Subgroup(sum.reduction(), all));
            let before = v.emit(out, scalar, Op::LoadLocal { id: sum.id, index: None });
            let value = v.binary(out, sum.op, before, all);
            out.push(Statement::StoreLocal { id: sum.id, index: None, value });
        }
        out.push(Statement::For { index: old.index, start: rest, end: old.end, body: old.body.clone() });
    }

    /// The body of the old loop with one of its rounds in each lane, which adds to `parts`.
    fn lanes_body(&mut self, old: &SumLoop<'_>, parts: &[LocalID], round: ValueID, zero: ValueID) -> Block {
        let mut out = Block::new();
        let v = &mut self.values;
        let scalar = v.scalar(old.index);
        let before = v.with(&mut out, BinaryOp::Mul, round, Self::LANES as i64);
        let before = v.cast(&mut out, before, scalar);
        let first = v.binary(&mut out, BinaryOp::Add, old.start, before);
        let lane = v.emit(&mut out, Scalar::U32, Op::Builtin(Builtin::Lane));
        let own = v.cast(&mut out, lane, scalar);
        let place = v.binary(&mut out, BinaryOp::Add, first, own);
        // What the old values are called for the first lane, if they are made of the index alone,
        // and in each lane.
        let mut in_first = HashMap::from([(old.index, first)]);
        let mut in_each = HashMap::from([(old.index, place)]);
        for statement in old.body {
            let Statement::Let(id, op) = statement else { continue };
            // (What was made of memory is no part of an index.)
            let mut is_index = op.is_pure();
            let mut operands = *op;
            operands.operands(&mut |id| is_index &= !old.inside.contains(id) || in_first.contains_key(id));
            if is_index {
                v.copy(&vec![statement.clone()], &mut in_first, None, &mut out);
            }
            if let Some(at) = old.sums.iter().position(|sum| sum.before == *id) {
                let part = Op::LoadLocal { id: parts[at], index: None };
                in_each.insert(*id, v.emit(&mut out, v.scalar(*id), part));
                continue;
            }
            let Op::Load(address) = op else {
                v.copy(&vec![statement.clone()], &mut in_each, None, &mut out);
                continue;
            };
            // From where the first lane reads, the others are at even distances.
            let mut address = *address;
            if let Some(base) = address.base {
                address.base = Some(in_first.get(&base).copied().unwrap_or(base));
                let step = old.steps.get(&base).copied().unwrap_or(0);
                address.index = if step == 0 { zero } else { v.with(&mut out, BinaryOp::Mul, lane, step) };
            }
            in_each.insert(*id, v.emit(&mut out, v.scalar(*id), Op::Load(address)));
        }
        for (sum, part) in old.sums.iter().zip(parts) {
            let value = in_each.get(&sum.after).copied().unwrap_or(sum.after);
            out.push(Statement::StoreLocal { id: *part, index: None, value });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::processor::Processor;
    use crate::kernel::{Expr, Flow, Global, Integer, Variable, View};

    /// The largest number of a loop with an index of type `T`.
    fn largest<T: Integer>() -> Kernel {
        let target = Processor::of_host().target(Processor::LANES, true);
        let body = || {
            let out = View::<u32>::parameter(Access::ReadWrite);
            let most = Flow::variable(0u32);
            Flow::for_each(Flow::range::<T>(T::from_f64(0.0), T::from_f64(1048576.0)), |i: Expr<T>| {
                most.set(most.get().max(i.cast::<u32>()));
            });
            out.at(Global::id().x()).set(most.get());
        };
        Builder::build("largest", Stage::Compute, [1; 3], &target, body).unwrap()
    }

    /// Rounds are counted with 32 bits, which more than 2^36 of 16 lanes each do not fit into.
    #[test]
    fn long_indices_are_left_alone() {
        assert!(SumVectorizer::run(&largest::<u32>()).is_some());
        assert!(SumVectorizer::run(&largest::<u64>()).is_none());
    }
}
