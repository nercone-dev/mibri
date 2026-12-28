//! Whether a compiler finds vectors in a loop.

use super::middle::Middle;
use super::{Divider, Form, Round};
use crate::ir::*;
use std::collections::{HashMap, HashSet};

impl Divider {
    /// What suits a loop through invocations: whether a compiler makes vectors of it, or of the
    /// loops inside of it, that are better than a vector with one invocation in each lane.
    pub(super) fn form(&self, index: ValueID, body: &Block) -> Form {
        let mut inside = HashSet::from([index]);
        Self::assigned(body, &mut inside);
        let is_loop = |s: &Statement| matches!(s, Statement::For { .. } | Statement::While { .. });
        let has_loops = body.iter().any(|s| s.contains(&is_loop));
        let mut found = Found::default();
        self.survey(body, &Round { index, inside: &inside }, None, has_loops, &mut found);
        let is_plain = !found.is_refused
            && if has_loops { found.along > 0 && found.across == 0 } else { found.comparisons() <= Found::COMPARISONS };
        if !has_loops && self.waits(body) {
            Form::Chains
        } else if is_plain {
            Form::Plain
        } else {
            Form::Lanes
        }
    }

    /// Whether most operations of a long block need the result of the one before. A processor
    /// looks ahead, but not over as many of them to the next round.
    fn waits(&self, body: &Block) -> bool {
        const LONG: u32 = 100;
        const SIDE_BY_SIDE: u32 = 3;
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
                    if matches!(op, Op::Fma(..) | Op::Binary(..) | Op::Unary(..)) && self.values.scalar(*id).is_float()
                    {
                        (count, depth) = (count + 1, depth + 1);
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

    /// How many elements of its own size an address moves on with each step.
    pub(super) fn elements(address: &Address, size: u32, step: u32) -> i64 {
        let bytes = step as i32 as i64 * address.stride as i64;
        if bytes % size as i64 == 0 { bytes / size as i64 } else { i64::MAX }
    }

    /// Looks for what keeps a compiler from making vectors, and in loops inside of the one
    /// through the invocations for the direction in which memory is read. `within` is the
    /// innermost of them.
    pub(super) fn survey(
        &self,
        block: &Block,
        round: &Round<'_>,
        within: Option<&Round<'_>>,
        has_loops: bool,
        found: &mut Found,
    ) {
        for statement in block {
            match statement {
                Statement::Let(id, Op::Load(address)) => {
                    self.survey_address(address, self.values.scalar(*id), false, round, within, has_loops, found);
                }
                Statement::Store { address, value } => {
                    self.survey_address(address, self.values.scalar(*value), true, round, within, has_loops, found);
                }
                Statement::Let(id, op) => {
                    let scalar = self.values.scalar(*id);
                    found.is_refused |= match op {
                        Op::Atomic { .. } | Op::CompareExchange { .. } | Op::LoadLocal { index: Some(_), .. } => true,
                        // (A sum of floats has an order, which has to be kept.)
                        Op::LoadLocal { .. } => within.is_some() && scalar.is_float(),
                        Op::Unary(op, _) => op.is_transcendental(),
                        Op::Binary(BinaryOp::Atan2, ..) => true,
                        Op::Binary(BinaryOp::Rem, ..) if scalar.is_float() => true,
                        Op::Binary(BinaryOp::Div | BinaryOp::Rem, _, by) if !scalar.is_float() => {
                            self.values.constant_of(*by).is_none()
                        }
                        _ => scalar == Scalar::F16,
                    };
                }
                Statement::StoreLocal { index: Some(_), .. } | Statement::While { .. } | Statement::Break => {
                    found.is_refused = true;
                }
                Statement::If { then, otherwise, .. } => {
                    let is_asked = |s: &Statement| {
                        matches!(
                            s,
                            Statement::Let(_, Op::Load(_))
                                | Statement::Store { .. }
                                | Statement::For { .. }
                                | Statement::Continue
                        )
                    };
                    found.is_refused |= statement.contains(&is_asked);
                    [then, otherwise].into_iter().for_each(|block| self.survey(block, round, within, has_loops, found));
                }
                Statement::For { index, start, end, body } => {
                    found.is_refused |= [start, end].into_iter().any(|id| !self.fixed(*id, round));
                    let mut inside = HashSet::from([*index]);
                    Self::assigned(body, &mut inside);
                    self.survey(body, round, Some(&Round { index: *index, inside: &inside }), has_loops, found);
                }
                _ => {}
            }
        }
    }

    pub(super) fn survey_address(
        &self,
        address: &Address,
        scalar: Scalar,
        is_store: bool,
        round: &Round<'_>,
        within: Option<&Round<'_>>,
        has_loops: bool,
        found: &mut Found,
    ) {
        if scalar == Scalar::F16 {
            found.is_refused = true;
        }
        let Some(along) = within else {
            // In the middle of the loop it was found to be a line.
            found.is_refused |=
                !has_loops && (address.bound.is_some() || self.values.constant_of(address.index).is_none());
            let places = if is_store { &mut found.written } else { &mut found.read };
            if !places.contains(&address.root) {
                places.push(address.root);
            }
            return;
        };
        // What the numbers of the other loop are is of no interest: they stay for a while.
        let mut others = round.inside.clone();
        others.remove(&along.index);
        let across = Round { index: round.index, inside: &others };
        let [along, across] = [along, &across].map(|round| {
            let line = {
                let mut middle = Middle::default();
                middle.start();
                self.line(address.index, round, &mut middle)?
            };
            Some(Self::elements(address, scalar.size(), line.step))
        });
        let is_near = |step: Option<i64>| step.is_some_and(|step| (1..=4).contains(&step));
        found.along += usize::from(is_near(along));
        found.across += usize::from(is_near(across));
        // (What does not move along costs nothing there.)
        found.is_refused |= !is_near(along) && along != Some(0);
    }
}

/// What a loop through invocations does with memory.
#[derive(Default)]
pub(super) struct Found {
    pub(super) is_refused: bool,
    /// Accesses that go from one element to the next with the innermost loop.
    pub(super) along: usize,
    /// The same from one invocation to the next.
    pub(super) across: usize,
    pub(super) read: Vec<Root>,
    pub(super) written: Vec<Root>,
}

impl Found {
    /// Compilers compare the ends of what is read and written before they enter a loop with
    /// vectors. LLVM gives up when there are more than these.
    const COMPARISONS: usize = 8;

    fn comparisons(&self) -> usize {
        let others = self.read.iter().filter(|root| !self.written.contains(root)).count();
        let written = self.written.len();
        written * others + written * written.saturating_sub(1) / 2
    }
}
