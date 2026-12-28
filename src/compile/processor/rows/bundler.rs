//! Loops that add up integers, with a round in each lane.

use crate::ir::loops::{Divider, Values};
use crate::ir::*;
use std::collections::{HashMap, HashSet};

/// Gives the rounds of loops that add up integers to lanes, in a kernel that has only one.
/// Everything else is the same in all lanes, and done once.
pub(super) struct Bundler {
    values: Values,
    locals: Vec<Local>,
    is_found: bool,
}

/// What a loop adds up: the variable, and how.
struct Sum {
    id: LocalID,
    op: BinaryOp,
    /// The value that the variable is read as.
    before: ValueID,
    /// The value it becomes.
    after: ValueID,
}

impl Bundler {
    /// Enough to fill several registers, as products and sums take some time each.
    pub(super) const LANES: u32 = 16;

    /// `None` if there is no such loop.
    pub(super) fn run(kernel: &Kernel) -> Option<Kernel> {
        // (All lanes would do these, or have an array of their own.)
        let is_atomic = |op: &Op| matches!(op, Op::Atomic { .. } | Op::CompareExchange { .. });
        if kernel.uses(&is_atomic) || kernel.locals.iter().any(|local| local.length.is_some()) {
            return None;
        }
        let values = Values::of(kernel, vec![false; kernel.values.len()]);
        let mut bundler = Self { values, locals: kernel.locals.clone(), is_found: false };
        let body = bundler.block(&kernel.body);
        if !bundler.is_found {
            return None;
        }
        let mut bundled = Kernel { workgroup: [Self::LANES, 1, 1], body, ..kernel.clone() };
        (bundled.values, bundled.locals) = (bundler.values.scalars, bundler.locals);
        Optimizer::run(&mut bundled);
        debug_assert_eq!(Validator::check(&bundled), Ok(()));
        Some(bundled)
    }

    fn block(&mut self, block: &Block) -> Block {
        let mut out = Block::new();
        for statement in block {
            match statement {
                Statement::For { index, start, end, body } => {
                    if let Some(sums) = self.sums(*index, body) {
                        self.bundle(*index, [*start, *end], body, &sums, &mut out);
                        self.is_found = true;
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
    fn sums(&self, index: ValueID, body: &Block) -> Option<Vec<Sum>> {
        let mut inside = HashSet::from([index]);
        Divider::assigned(body, &mut inside);
        let steps = self.steps(index, body, &inside);
        let mut sums: Vec<Sum> = Vec::new();
        let mut read: HashMap<LocalID, ValueID> = HashMap::new();
        for statement in body {
            match statement {
                Statement::Let(_, Op::Load(address)) => {
                    let is_first = self.values.constant_of(address.index).is_some_and(|index| index.bits == 0);
                    let is_root_fixed = match address.root {
                        Root::Parameter(_) => true,
                        Root::Pointer(pointer) => !inside.contains(&pointer),
                    };
                    let step = match address.base {
                        Some(base) if inside.contains(&base) => *steps.get(&base)?,
                        _ => 0,
                    };
                    if address.bound.is_some()
                        || !is_first
                        || !is_root_fixed
                        || !(0..=Divider::MOST_STEP).contains(&step)
                    {
                        return None;
                    }
                }
                Statement::Let(id, Op::LoadLocal { id: local, index: None }) => {
                    if read.insert(*local, *id).is_some() {
                        return None;
                    }
                }
                Statement::Let(_, op) if op.is_pure() => {}
                Statement::StoreLocal { id, index: None, value } => {
                    let before = *read.get(id)?;
                    let Some(Op::Binary(op, a, b)) = self.values.definition(*value) else { return None };
                    if (a == before) == (b == before) {
                        return None;
                    }
                    let can_wait = matches!(
                        op,
                        BinaryOp::Add | BinaryOp::Min | BinaryOp::Max | BinaryOp::And | BinaryOp::Or | BinaryOp::Xor
                    );
                    if !can_wait
                        || !matches!(self.values.scalar(*value), Scalar::U32 | Scalar::I32)
                        || sums.iter().any(|sum| sum.id == *id)
                    {
                        return None;
                    }
                    sums.push(Sum { id: *id, op, before, after: *value });
                }
                _ => return None,
            }
        }
        // Nobody else may see what a sum is on the way.
        let mut uses: HashMap<ValueID, u32> = HashMap::new();
        for statement in body {
            let mut operands = Vec::new();
            statement.collect_operands(&mut operands);
            operands.into_iter().for_each(|id| *uses.entry(id).or_default() += 1);
        }
        let is_alone = |sum: &Sum| uses.get(&sum.before) == Some(&1) && uses.get(&sum.after) == Some(&1);
        (!sums.is_empty() && sums.len() == read.len() && sums.iter().all(is_alone)).then_some(sums)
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

    fn bundle(&mut self, index: ValueID, [start, end]: [ValueID; 2], body: &Block, sums: &[Sum], out: &mut Block) {
        let v = &mut self.values;
        let scalar = v.scalar(index);
        let mut inside = HashSet::from([index]);
        Divider::assigned(body, &mut inside);
        // Whole rows of rounds, and where the others start.
        let [first, last] = [start, end].map(|id| v.cast(out, id, Scalar::I64));
        let count = v.binary(out, BinaryOp::Sub, last, first);
        let count = v.with(out, BinaryOp::Max, count, 0);
        let rows = v.with(out, BinaryOp::Div, count, Self::LANES as i64);
        let done = v.with(out, BinaryOp::Mul, rows, Self::LANES as i64);
        let rest = v.binary(out, BinaryOp::Add, first, done);
        let (rows, rest) = (v.cast(out, rows, Scalar::U32), v.cast(out, rest, scalar));
        let zero = v.integer(out, Scalar::U32, 0);

        let mut parts = Vec::new();
        for sum in sums {
            let scalar = v.scalar(sum.after);
            self.locals.push(Local { scalar, length: None });
            let part = LocalID(self.locals.len() as u32 - 1);
            let value = v.emit(out, scalar, Op::Constant(Self::reduction(sum.op).identity(scalar)));
            out.push(Statement::StoreLocal { id: part, index: None, value });
            parts.push(part);
        }

        let row = v.new_value(Scalar::U32, None, false);
        let mut inner = Block::new();
        let before = v.with(&mut inner, BinaryOp::Mul, row, Self::LANES as i64);
        let before = v.cast(&mut inner, before, scalar);
        let head = v.binary(&mut inner, BinaryOp::Add, start, before);
        let lane = v.emit(&mut inner, Scalar::U32, Op::Builtin(Builtin::Lane));
        let own = v.cast(&mut inner, lane, scalar);
        let place = v.binary(&mut inner, BinaryOp::Add, head, own);
        // The indices are computed for the first lane, and all others for each.
        let steps = self.steps(index, body, &inside);
        let (mut firsts, mut names) = (HashMap::from([(index, head)]), HashMap::from([(index, place)]));
        for statement in body {
            let Statement::Let(id, op) = statement else { continue };
            // (What was made of memory is no part of an index.)
            let mut is_index = op.is_pure();
            let mut operands = *op;
            operands.operands(&mut |id| is_index &= !inside.contains(id) || firsts.contains_key(id));
            if is_index {
                self.values.copy(&vec![statement.clone()], &mut firsts, None, &mut inner);
            }
            if let Some(at) = sums.iter().position(|sum| sum.before == *id) {
                let scalar = self.values.scalar(*id);
                let new = self.values.emit(&mut inner, scalar, Op::LoadLocal { id: parts[at], index: None });
                names.insert(*id, new);
                continue;
            }
            let Op::Load(address) = op else {
                self.values.copy(&vec![statement.clone()], &mut names, None, &mut inner);
                continue;
            };
            let mut address = *address;
            if let Some(base) = address.base {
                address.base = Some(firsts.get(&base).copied().unwrap_or(base));
                let step = steps.get(&base).copied().unwrap_or(0);
                address.index = if step == 0 { zero } else { self.values.with(&mut inner, BinaryOp::Mul, lane, step) };
            }
            let new = self.values.emit(&mut inner, self.values.scalar(*id), Op::Load(address));
            names.insert(*id, new);
        }
        for (sum, part) in sums.iter().zip(&parts) {
            let value = names.get(&sum.after).copied().unwrap_or(sum.after);
            inner.push(Statement::StoreLocal { id: *part, index: None, value });
        }
        out.push(Statement::For { index: row, start: zero, end: rows, body: inner });

        let v = &mut self.values;
        for (sum, part) in sums.iter().zip(&parts) {
            let scalar = v.scalar(sum.after);
            let all = v.emit(out, scalar, Op::LoadLocal { id: *part, index: None });
            let all = v.emit(out, scalar, Op::Subgroup(Self::reduction(sum.op), all));
            let before = v.emit(out, scalar, Op::LoadLocal { id: sum.id, index: None });
            let value = v.binary(out, sum.op, before, all);
            out.push(Statement::StoreLocal { id: sum.id, index: None, value });
        }
        out.push(Statement::For { index, start: rest, end, body: body.clone() });
    }

    fn reduction(op: BinaryOp) -> SubgroupOp {
        match op {
            BinaryOp::Min => SubgroupOp::Min,
            BinaryOp::Max => SubgroupOp::Max,
            BinaryOp::And => SubgroupOp::And,
            BinaryOp::Or => SubgroupOp::Or,
            BinaryOp::Xor => SubgroupOp::Xor,
            _ => SubgroupOp::Add,
        }
    }
}
