//! Loops that ask less.
//!
//! What a kernel reads and writes is compared with the end of its buffer, and a question in
//! each round costs a processor its vectors, and a GPU a good part of its time. But in most
//! loops the answer is known before: a [`Divider`] finds out where.
//!
//! - A loop is divided into a middle, where every index is inside of its buffer, and the rounds
//!   before and after it, which stay as they were ([`middle`]).
//! - A loop with others inside of it is written twice, and the one without questions is taken if
//!   all of its indices are inside ([`nest`]).
//! - For a GPU, several rounds that only wait for memory become one ([`unroll`]).
//!
//! What a kernel computes stays the same, and so does what is safe: the middle is computed
//! from the same numbers that say where memory is reached.

mod line;
mod middle;
mod nest;
mod survey;
mod unroll;
mod values;

pub(crate) use values::Values;

use super::*;
use middle::Middle;
use std::collections::{HashMap, HashSet};

/// A loop that may be divided.
pub(crate) struct Round<'a> {
    pub(crate) index: ValueID,
    /// The values that are computed in the loop.
    pub(crate) inside: &'a HashSet<ValueID>,
}

/// How the loop through the invocations of a kernel is best written for a processor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// As it is: compilers find the vectors.
    Plain,
    /// With an invocation in each lane of a vector.
    Lanes,
    /// The same with many lanes, as most operations wait for the one before.
    Chains,
}

/// Divides loops into a middle, where nothing has to be compared, and what is around it.
pub(crate) struct Divider {
    pub(crate) values: Values,
    pub(crate) locals: Vec<Local>,
    pub(crate) lanes: u32,
    /// Statements that may still be added.
    pub(crate) room: usize,
    /// What suits the loop over the invocations. `None` until it was looked at.
    pub(crate) form: Option<Form>,
    /// Whether what comes next is a compiler for a processor, which looks for vectors.
    pub(crate) is_vectors: bool,
}

impl Divider {
    /// Loops with a known number of rounds below this stay whole.
    const FEW: u64 = 8;
    /// Comparisons with a smaller number are taken for a question about the start.
    const START: u64 = 64;
    /// Statements that a kernel may grow by, times that it may, and statements in all: what is
    /// larger gains little and takes long to compile.
    const ROOM: (usize, usize, usize) = (400, 4, 8000);
    /// Values that an index in a nest is made of at most, each counted as often as it is used.
    const MOST_VALUES: u32 = 32;
    /// Statements for the range of an index, about.
    const PER_INDEX: usize = 16;
    /// Limits that are computed for one loop at most.
    const LIMITS: usize = 48;
    /// Steps between lanes or rounds that are taken for such, and not for numbers below zero.
    pub(crate) const MOST_STEP: i64 = 1 << 20;
    /// Rounds from which on it pays for a GPU to ask before a loop and not in it.
    const LONG: u32 = 32;

    /// The kernel of a processor with divided loops, and what suits it. `varying` says of each value whether it differs between the `lanes`, and
    /// `is_joined` that the outermost loop goes through invocations.
    pub(crate) fn run(kernel: Kernel, varying: Vec<bool>, lanes: u32, is_joined: bool) -> (Kernel, Form) {
        let room = (Self::ROOM.0 + Self::size(&kernel.body) * Self::ROOM.1).min(Self::ROOM.2);
        let mut divider = Self {
            values: Values::of(&kernel, varying),
            locals: kernel.locals.clone(),
            lanes,
            room,
            form: (!is_joined).then_some(Form::Lanes),
            is_vectors: true,
        };
        let kernel = divider.change(kernel);
        (kernel, divider.form.unwrap_or(Form::Lanes))
    }

    /// The kernel of a GPU, where long loops ask before they start whether all of their indices
    /// are inside.
    pub(crate) fn open_nests(kernel: Kernel) -> Kernel {
        let values = Values::of(&kernel, vec![false; kernel.values.len()]);
        let (locals, room) = (kernel.locals.clone(), (Self::ROOM.0 + Self::size(&kernel.body)).min(Self::ROOM.2));
        Self { values, locals, lanes: 1, room, form: Some(Form::Lanes), is_vectors: false }.change(kernel)
    }

    fn change(&mut self, mut kernel: Kernel) -> Kernel {
        kernel.body = self.block(std::mem::take(&mut kernel.body));
        kernel.values.clone_from(&self.values.scalars);
        kernel.locals.clone_from(&self.locals);
        Optimizer::run(&mut kernel);
        debug_assert_eq!(Validator::check(&kernel), Ok(()));
        kernel
    }

    pub(crate) fn size(block: &Block) -> usize {
        block.iter().map(|s| 1 + s.blocks().into_iter().flatten().map(Self::size).sum::<usize>()).sum()
    }

    pub(crate) fn block(&mut self, block: Block) -> Block {
        let mut out = Block::new();
        for statement in block {
            match statement {
                Statement::For { index, start, end, body } => self.divide(index, start, end, body, &mut out),
                Statement::If { condition, then, otherwise } => {
                    let [then, otherwise] = [then, otherwise].map(|block| self.block(block));
                    out.push(Statement::If { condition, then, otherwise });
                }
                Statement::While { head, condition, body } => {
                    let [head, body] = [head, body].map(|block| self.block(block));
                    out.push(Statement::While { head, condition, body });
                }
                other => out.push(other),
            }
        }
        out
    }

    /// Whether a loop goes through all of its rounds, one after the other, without a stop
    /// that others have to wait at.
    pub(crate) fn runs_through(body: &Block) -> bool {
        fn ends(block: &Block, in_loop: bool) -> bool {
            block.iter().any(|statement| match statement {
                Statement::Break => !in_loop,
                Statement::Return | Statement::Barrier => true,
                _ => {
                    let in_loop = in_loop || matches!(statement, Statement::For { .. } | Statement::While { .. });
                    statement.blocks().into_iter().flatten().any(|block| ends(block, in_loop))
                }
            })
        }
        !ends(body, false)
    }

    /// Whether a loop only fills bytes, for which the engines of processors know a better way.
    pub(crate) fn is_byte_fill(&self, index: ValueID, body: &Block) -> bool {
        match body.as_slice() {
            [Statement::Store { address, value }] => {
                address.index == index && address.stride == 1 && self.values.scalar(*value) == Scalar::U8
            }
            _ => false,
        }
    }

    pub(crate) fn divide(&mut self, index: ValueID, start: ValueID, end: ValueID, body: Block, out: &mut Block) {
        // (The loops around it are those through the rows of a workgroup.)
        let is_around = matches!(body.as_slice(), [Statement::For { .. }]);
        let is_first = self.form.is_none() && !is_around;
        let size = Self::size(&body);
        let number = |id: ValueID| self.values.constant_of(id).map(|c| c.bits);
        let few = matches!((number(start), number(end)), (Some(a), Some(b)) if b.saturating_sub(a) < Self::FEW);
        let is_possible = matches!(self.values.scalar(index), Scalar::U32 | Scalar::I32)
            && ![index, start, end].into_iter().any(|id| self.values.is_varying(id))
            && !(few && !is_around)
            && !(self.form.is_none() && is_around)
            && !self.is_byte_fill(index, &body)
            && size * 3 <= self.room
            && Self::runs_through(&body);
        let mut inside = HashSet::from([index]);
        Self::assigned(&body, &mut inside);
        let round = Round { index, inside: &inside };
        // (Of the loop through invocations only a part may be inside, but that is most of it.)
        if is_possible && !is_first && self.enter(&round, [start, end], &body, out) {
            return;
        }
        let mut middle = Middle::default();
        if is_possible && self.is_vectors {
            self.look(&body, &round, &mut middle);
        }
        if is_possible && middle.is_worth_it && middle.limits.len() <= Self::LIMITS {
            self.room -= size * 3;
            let (from, to, rest) = self.limits(&middle, index, [start, end], out);
            // A new number of the round for each part, as every value is computed only once.
            if from != start {
                let (index, body) = self.copy_loop(index, &body);
                out.push(Statement::For { index, start, end: from, body });
            }
            let mut names = HashMap::new();
            let new = self.values.new_value(self.values.scalar(index), None, false);
            names.insert(index, new);
            let mut fast = Block::new();
            self.values.copy(&body, &mut names, Some((&middle, new)), &mut fast);
            if is_first {
                self.form = Some(self.form(new, &fast));
            }
            let fast = self.block(fast);
            out.push(Statement::For { index: new, start: from, end: to, body: fast });
            out.push(Statement::For { index, start: rest, end, body });
            return;
        }
        if is_first {
            self.form = Some(self.form(index, &body));
        }
        let mut body = self.block(body);
        if !self.is_vectors {
            match self.unroll(index, [start, end], body, out) {
                Some(whole) => body = whole,
                None => return,
            }
        }
        out.push(Statement::For { index, start, end, body });
    }

    pub(crate) fn assigned(block: &Block, out: &mut HashSet<ValueID>) {
        for statement in block {
            match statement {
                Statement::Let(id, _) | Statement::For { index: id, .. } => {
                    out.insert(*id);
                }
                Statement::Texture(ids, _) => out.extend(ids),
                _ => {}
            }
            statement.blocks().into_iter().flatten().for_each(|block| Self::assigned(block, out));
        }
    }

    /// Whether a value is the same in all rounds and lanes.
    pub(crate) fn fixed(&self, id: ValueID, round: &Round<'_>) -> bool {
        self.values.constant_of(id).is_some() || (!round.inside.contains(&id) && !self.values.is_varying(id))
    }

    /// The body of a loop with new values, for another loop.
    pub(crate) fn copy_loop(&mut self, index: ValueID, body: &Block) -> (ValueID, Block) {
        let new = self.values.new_value(self.values.scalar(index), None, self.values.is_varying(index));
        let mut names = HashMap::from([(index, new)]);
        let mut out = Block::new();
        self.values.copy(body, &mut names, None, &mut out);
        (new, out)
    }
}
