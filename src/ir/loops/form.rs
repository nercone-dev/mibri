//! How the loop through the invocations of a kernel is best written.

use super::cost::{Cost, Estimate};
use super::middle::MiddleFinder;
use super::{Loop, Values};
use crate::ir::*;
use std::collections::HashMap;

/// How the loop through the invocations of a kernel is best written for a processor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// As it is: compilers find the vectors.
    Plain,
    /// As it is, one invocation after the other: there are no vectors, or rows of invocations would
    /// mostly be busy with putting together what each reads from a place of its own.
    Single,
    /// With an invocation in each lane of a vector.
    Lanes,
    /// The same with many lanes, as most operations wait for the one before.
    Chains,
}

impl Form {
    /// How many times as fast lanes have to be by the [`Estimate`], which is none too precise.
    const GAIN: f64 = 1.5;

    /// Whether a compiler makes vectors of a loop through invocations, or of the loops inside of
    /// it, that are better than a vector with one invocation in each lane.
    pub(super) fn is_plain(values: &Values, locals: &[Local], invocations: &Loop<'_>) -> bool {
        let has_loops = invocations.body.iter().any(Survey::has_loop);
        let mut survey = Survey::new(values, locals, invocations, has_loops);
        survey.block(invocations.body, None);
        (has_loops || !Self::is_chain(values, invocations.body)) && survey.finds_vectors()
    }

    /// What suits a loop through invocations of which the compiler makes no vectors. `finds_vectors`
    /// says whether it does of others.
    pub(super) fn without_vectors(
        values: &Values,
        locals: &[Local],
        invocations: &Loop<'_>,
        finds_vectors: bool,
    ) -> Self {
        let has_loops = invocations.body.iter().any(Survey::has_loop);
        if !has_loops && Self::is_chain(values, invocations.body) {
            return Self::Chains;
        }
        match Estimate::of(values, locals, invocations, finds_vectors) {
            (Cost { single, lanes }, _) if lanes * Self::GAIN >= single => Self::Single,
            // (More lanes than Cranelift has registers for on x86-64 would be kept in memory.)
            (_, true) if finds_vectors || cfg!(target_arch = "aarch64") => Self::Chains,
            _ => Self::Lanes,
        }
    }

    /// Whether most operations of a long block need the result of the one before. A processor
    /// looks ahead, but not over as many of them to the next round.
    fn is_chain(values: &Values, body: &Block) -> bool {
        const LONG: u32 = 100;
        const SIDE_BY_SIDE: u32 = 3;
        // How many operations come one after the other until a value is there, or what a variable
        // holds.
        let mut depths: HashMap<ValueID, u32> = HashMap::new();
        let mut held: HashMap<LocalID, u32> = HashMap::new();
        let (mut count, mut deepest) = (0, 0);
        for statement in body {
            match statement {
                Statement::Let(id, Op::LoadLocal { id: local, index: None }) => {
                    depths.insert(*id, held.get(local).copied().unwrap_or(0));
                }
                Statement::Let(id, op) => {
                    let mut depth = 0;
                    let mut operands = *op;
                    operands.operands(&mut |id| depth = depth.max(depths.get(id).copied().unwrap_or(0)));
                    if matches!(op, Op::Fma(..) | Op::Binary(..) | Op::Unary(..)) && values.scalar(*id).is_float() {
                        count += 1;
                        depth += 1;
                    }
                    deepest = deepest.max(depth);
                    depths.insert(*id, depth);
                }
                Statement::StoreLocal { id, index: None, value } => {
                    held.insert(*id, depths.get(value).copied().unwrap_or(0));
                }
                _ => {}
            }
        }
        count >= LONG && count <= deepest * SIDE_BY_SIDE
    }
}

/// Looks for what keeps a compiler from making vectors of a loop through invocations, and if
/// there are loops inside of it, for the direction in which memory is read.
pub(super) struct Survey<'a> {
    values: &'a Values,
    locals: &'a [Local],
    invocations: &'a Loop<'a>,
    has_loops: bool,
    is_refused: bool,
    /// Accesses that go from one element to the next with the innermost loop.
    along: usize,
    /// The same from one invocation to the next.
    across: usize,
    read: Vec<Root>,
    written: Vec<Root>,
}

impl<'a> Survey<'a> {
    /// Compilers compare the ends of what is read and written before they enter a loop with
    /// vectors. LLVM gives up when there are more than these.
    const COMPARISONS: usize = 8;

    pub(super) fn new(values: &'a Values, locals: &'a [Local], invocations: &'a Loop<'a>, has_loops: bool) -> Self {
        let (read, written) = (Vec::new(), Vec::new());
        Self { values, locals, invocations, has_loops, is_refused: false, along: 0, across: 0, read, written }
    }

    /// Whether a statement is a loop or has one in it.
    pub(super) fn has_loop(statement: &Statement) -> bool {
        statement.contains(&|s| matches!(s, Statement::For { .. } | Statement::While { .. }))
    }

    /// Whether the compiler makes vectors of the loops that were looked at, whatever would be
    /// better.
    pub(super) fn is_vector_along(&self) -> bool {
        self.along > 0 && !self.is_refused
    }

    fn finds_vectors(&self) -> bool {
        let is_suitable =
            if self.has_loops { self.along > 0 && self.across == 0 } else { self.comparisons() <= Self::COMPARISONS };
        is_suitable && !self.is_refused
    }

    /// The pairs of buffers of which one is written to.
    fn comparisons(&self) -> usize {
        let others = self.read.iter().filter(|root| !self.written.contains(root)).count();
        let written = self.written.len();
        written * others + written * written.saturating_sub(1) / 2
    }

    /// Goes through a block. `innermost` is the loop around it inside of the one through the
    /// invocations.
    pub(super) fn block(&mut self, block: &[Statement], innermost: Option<&Loop<'_>>) {
        for statement in block {
            match statement {
                Statement::Let(id, Op::Load(address)) => {
                    self.address(address, self.values.scalar(*id), false, innermost);
                }
                Statement::Store { address, value } => {
                    self.address(address, self.values.scalar(*value), true, innermost);
                }
                Statement::Let(id, op) => self.is_refused |= self.is_no_vector(*id, op, innermost.is_some()),
                Statement::StoreLocal { index: Some(_), .. } | Statement::While { .. } | Statement::Break => {
                    self.is_refused = true;
                }
                Statement::If { then, otherwise, .. } => {
                    let is_no_vector = |s: &Statement| {
                        matches!(
                            s,
                            Statement::Let(_, Op::Load(_))
                                | Statement::Store { .. }
                                | Statement::For { .. }
                                | Statement::Continue
                        )
                    };
                    self.is_refused |= statement.contains(&is_no_vector);
                    self.block(then, innermost);
                    self.block(otherwise, innermost);
                }
                Statement::For { index, start, end, body } => {
                    self.is_refused |= Carried::is_in(body);
                    let ends = [*start, *end];
                    self.is_refused |= !ends.into_iter().all(|id| self.invocations.is_fixed(self.values, id));
                    self.block(body, Some(&Loop::new(*index, ends, body)));
                }
                _ => {}
            }
        }
    }

    /// Whether compilers have no vectors for an operation.
    fn is_no_vector(&self, id: ValueID, op: &Op, is_in_loop: bool) -> bool {
        let scalar = self.values.scalar(id);
        match op {
            Op::Atomic { .. } | Op::CompareExchange { .. } | Op::LoadLocal { index: Some(_), .. } => true,
            // (A sum of floats has an order, which has to be kept unless the kernel says otherwise.)
            Op::LoadLocal { id, .. } => is_in_loop && scalar.is_float() && !self.locals[id.0 as usize].any_order,
            Op::Unary(op, _) => op.is_transcendental(),
            Op::Binary(BinaryOp::Atan2, ..) => true,
            Op::Binary(BinaryOp::Rem, ..) if scalar.is_float() => true,
            Op::Binary(BinaryOp::Div | BinaryOp::Rem, _, by) if !scalar.is_float() => {
                self.values.constant_of(*by).is_none()
            }
            _ => scalar == Scalar::F16,
        }
    }

    fn address(&mut self, address: &Address, scalar: Scalar, is_store: bool, innermost: Option<&Loop<'_>>) {
        self.is_refused |= scalar == Scalar::F16;
        let Some(innermost) = innermost else {
            // In the middle of the loop it was found to be a line.
            self.is_refused |=
                !self.has_loops && (address.bound.is_some() || self.values.constant_of(address.index).is_none());
            let roots = if is_store { &mut self.written } else { &mut self.read };
            if !roots.contains(&address.root) {
                roots.push(address.root);
            }
            return;
        };
        // From one invocation to the next, the number of the other loop stays as it is.
        let mut inside = self.invocations.inside.clone();
        inside.remove(&innermost.index);
        let invocations = Loop { inside, ..*self.invocations };
        let [along, across] = [innermost, &invocations].map(|direction| {
            let line = MiddleFinder::new(self.values, direction).line(address.index)?;
            Some(Self::elements(address, scalar.size(), line.step))
        });
        let is_near = |step: Option<i64>| step.is_some_and(|step| (1..=4).contains(&step));
        self.along += usize::from(is_near(along));
        self.across += usize::from(is_near(across));
        // (What does not move along costs nothing there.)
        self.is_refused |= !is_near(along) && along != Some(0);
    }

    /// How many elements of its own size an address moves on with each step.
    fn elements(address: &Address, size: u32, step: i32) -> i64 {
        let bytes = step as i64 * address.stride as i64;
        if bytes % size as i64 == 0 { bytes / size as i64 } else { i64::MAX }
    }
}

/// How a value depends on what a variable held at the start of a round.
#[derive(Clone, Copy, PartialEq)]
enum Carried {
    No,
    /// It is that and something added to it: compilers know how to do many rounds at once then.
    Sum,
    /// In another way, so that each round has to wait for the one before.
    Yes,
}

impl Carried {
    /// Whether a loop has a variable whose rounds have to wait for each other.
    fn is_in(body: &Block) -> bool {
        let mut variables = Vec::new();
        Statement::walk(body, &mut |statement| {
            if let Statement::StoreLocal { id, index: None, .. } = statement
                && !variables.contains(id)
            {
                variables.push(*id);
            }
        });
        variables.into_iter().any(|variable| Self::has_chain(body, variable))
    }

    /// Whether what is written to a variable depends on what it held before in another way than a sum.
    fn has_chain(body: &Block, variable: LocalID) -> bool {
        // The values that depend on it, in the order in which they are computed.
        let mut known: HashMap<ValueID, Self> = HashMap::new();
        let mut has_chain = false;
        Statement::walk(body, &mut |statement| match statement {
            Statement::Let(id, Op::LoadLocal { id: local, index: None }) if *local == variable => {
                known.insert(*id, Self::Sum);
            }
            Statement::Let(id, op) => {
                let carried = Self::of(op, &known);
                if carried != Self::No {
                    known.insert(*id, carried);
                }
            }
            Statement::StoreLocal { id, index: None, value } if *id == variable => {
                has_chain |= known.get(value) == Some(&Self::Yes);
            }
            _ => {}
        });
        has_chain
    }

    fn of(op: &Op, known: &HashMap<ValueID, Self>) -> Self {
        let mut parts = [Self::No; 3];
        let (mut count, mut depends) = (0, false);
        let mut operands = *op;
        operands.operands(&mut |id| {
            let part = known.get(id).copied().unwrap_or(Self::No);
            depends |= part != Self::No;
            if let Some(slot) = parts.get_mut(count) {
                *slot = part;
            }
            count += 1;
        });
        let is_sum = match op {
            Op::Binary(BinaryOp::Sub, ..) => parts[..2] == [Self::Sum, Self::No],
            Op::Binary(op, ..) => {
                !matches!(op, BinaryOp::Div | BinaryOp::Rem | BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Atan2)
                    && matches!(parts[..2], [Self::Sum, Self::No] | [Self::No, Self::Sum])
            }
            Op::Fma(..) => parts == [Self::No, Self::No, Self::Sum],
            _ => false,
        };
        match (is_sum, depends) {
            (true, _) => Self::Sum,
            (_, false) => Self::No,
            _ => Self::Yes,
        }
    }
}
