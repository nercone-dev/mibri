//! Loops that compare fewer indices with the ends of buffers.
//!
//! A checked kernel compares the index of each load and store with the length of its buffer. In a
//! loop that costs a processor its vectors, and a GPU a good part of its time, although the
//! answer can mostly be told before the loop starts. The [`Divider`] goes through the loops of a
//! kernel, the outer ones first, and writes each in the first of these ways that is possible:
//!
//! - As a **nest** ([`nest`]), for processors and GPUs: if all indices in the loop and the loops
//!   inside of it are inside of their buffers, a copy without comparisons runs, and otherwise the
//!   loop as it was. The loop through the invocations of a kernel is left out, as only a part of
//!   them may be inside.
//! - With a **middle** ([`middle`]), for processors: one loop becomes three. In the one in the
//!   middle nothing is compared, and the rounds before and after it are as they were.
//! - With several rounds in one ([`unroll`]), for GPUs, if a loop reads without comparisons.
//!
//! For GPUs, a [`block`] without loops through memory is written like a nest, too.
//!
//! How the middle is found: an index is a [`Line`](line::Line), if it moves by the same distance
//! in each round. Each comparison with a line holds on one side of a [`Limit`](middle::Limit), and
//! the limits together say in which rounds the middle starts and ends. For a nest, a
//! [`Span`](span::Span) is computed instead, the least and the largest number that an index has.
//!
//! What a kernel computes stays the same. For it to be safe, these have to hold:
//!
//! - Indices wrap at 32 bits. Limits and spans are computed with 64 bits, where nothing wraps, and
//!   ask in addition whether the number is one that has not wrapped.
//! - The comparison before the loop and the access inside of it work on the same values: memory
//!   that is read twice could have changed.
//! - What is computed before a loop only uses what is visible there. Constants may be written
//!   inside of the loop, so they are written again ([`Values::before`]).
//! - Lanes that work together never part.
//!
//! Compiled kernels are found by a hash of their contents, so nothing here may depend on the
//! order of a hash table.

mod block;
mod copy;
mod cost;
mod form;
mod line;
mod middle;
mod nest;
mod parts;
mod span;
mod unroll;
mod values;

pub(crate) use form::Form;
pub(crate) use values::Values;

use super::*;
use middle::{Middle, MiddleFinder};
use std::collections::{HashMap, HashSet};

/// Writes the loops of a kernel so that they compare fewer indices.
pub(crate) struct Divider {
    values: Values,
    locals: Vec<Local>,
    lanes: u32,
    /// Statements that may still be added.
    room: usize,
    /// What suits the loop through the invocations. `None` until that loop is reached.
    form: Option<Form>,
    /// Whether a compiler that finds vectors would find the best ones in that loop.
    is_plain: bool,
    /// Whether the kernel is for a processor, and not for a GPU.
    is_for_processor: bool,
    /// Whether the compiler that comes next makes vectors of plain loops.
    finds_vectors: bool,
}

/// A kernel whose loops were divided.
pub(crate) struct Divided {
    pub(crate) kernel: Kernel,
    /// What suits the loop through the invocations.
    pub(crate) form: Form,
    /// Whether a compiler that finds vectors would find the best ones in that loop.
    pub(crate) is_plain: bool,
}

impl Divider {
    /// Loops with a known number of rounds below this stay whole.
    const FEW_ROUNDS: i128 = 8;
    /// Statements that every kernel may grow by.
    const ROOM: usize = 400;
    /// Statements that a kernel for a processor may grow by in addition, for each that it has.
    const GROWTH: usize = 4;
    /// Statements that are added at most: what is larger gains little and takes long to compile.
    const MOST_ROOM: usize = 8000;
    /// Steps between lanes or rounds that are taken for such, and not for numbers below zero.
    pub(crate) const MOST_STEP: i64 = 1 << 20;

    /// The kernel of a processor with divided loops, and what suits it. `varying` says of each
    /// value whether it differs between the `lanes`, and `is_joined` that the outermost loop goes
    /// through invocations. `finds_vectors` says whether the compiler that comes next makes vectors
    /// of plain loops.
    pub(crate) fn run(kernel: Kernel, varying: Vec<bool>, lanes: u32, is_joined: bool, finds_vectors: bool) -> Divided {
        let room = Self::ROOM + Self::size(&kernel.body) * Self::GROWTH;
        let mut divider = Self {
            values: Values::of(&kernel, varying),
            locals: kernel.locals.clone(),
            lanes,
            room: room.min(Self::MOST_ROOM),
            form: (!is_joined).then_some(Form::Lanes),
            is_plain: false,
            is_for_processor: true,
            finds_vectors,
        };
        let kernel = divider.change(kernel);
        Divided { kernel, form: divider.form.unwrap_or(Form::Lanes), is_plain: divider.is_plain }
    }

    /// The kernel of a GPU, where long loops and blocks ask before they start whether all of their
    /// indices are inside.
    pub(crate) fn open_nests(kernel: Kernel) -> Kernel {
        let room = Self::ROOM + Self::size(&kernel.body);
        let mut divider = Self {
            values: Values::of(&kernel, vec![false; kernel.values.len()]),
            locals: kernel.locals.clone(),
            lanes: 1,
            room: room.min(Self::MOST_ROOM),
            form: Some(Form::Lanes),
            is_plain: false,
            is_for_processor: false,
            finds_vectors: false,
        };
        let mut kernel = divider.change(kernel);
        // Lanes that get different answers would not come together any more.
        if kernel.is_independent() {
            divider.values = Values::of(&kernel, vec![false; kernel.values.len()]);
            divider.open_blocks(&mut kernel.body);
            kernel.values.clone_from(&divider.values.scalars);
            Optimizer::run(&mut kernel);
            debug_assert_eq!(Validator::check(&kernel), Ok(()));
        }
        kernel
    }

    fn change(&mut self, mut kernel: Kernel) -> Kernel {
        kernel.body = self.block(std::mem::take(&mut kernel.body));
        kernel.values.clone_from(&self.values.scalars);
        kernel.locals.clone_from(&self.locals);
        Optimizer::run(&mut kernel);
        debug_assert_eq!(Validator::check(&kernel), Ok(()));
        kernel
    }

    /// The statements in a block and all blocks inside of it.
    pub(crate) fn size(block: &Block) -> usize {
        let mut count = 0;
        Statement::walk(block, &mut |_| count += 1);
        count
    }

    /// Adds the values that a block computes to `out`.
    pub(crate) fn assigned(block: &Block, out: &mut HashSet<ValueID>) {
        Statement::walk(block, &mut |statement| out.extend(statement.results()));
    }

    fn block(&mut self, block: Block) -> Block {
        let mut out = Block::new();
        for mut statement in block {
            if let Statement::For { index, start, end, body } = statement {
                self.divide(index, [start, end], body, &mut out);
                continue;
            }
            for inner in statement.blocks_mut().into_iter().flatten() {
                *inner = self.block(std::mem::take(inner));
            }
            out.push(statement);
        }
        out
    }

    /// Writes a loop in the first way that is possible.
    fn divide(&mut self, index: ValueID, ends: [ValueID; 2], body: Block, out: &mut Block) {
        let this = Loop::new(index, ends, &body);
        let is_through_invocations = self.form.is_none() && !this.is_around_another();
        if self.can_change(&this) {
            if !is_through_invocations && self.open_nest(&this, out) {
                return;
            }
            if self.is_for_processor
                && let Some(middle) = MiddleFinder::find(&self.values, &this)
            {
                self.split(&this, &middle, is_through_invocations, out);
                return;
            }
        }
        if is_through_invocations {
            self.choose_form(&this);
        }
        let body = self.block(body);
        if self.is_for_processor {
            let [start, end] = ends;
            out.push(Statement::For { index, start, end, body });
        } else {
            self.unroll(index, ends, body, out);
        }
    }

    /// Whether a loop may be written in another way at all, and is worth it.
    fn can_change(&self, this: &Loop<'_>) -> bool {
        let is_worth_it = if this.is_around_another() {
            // The loops around the one through the invocations go through the rows of a workgroup.
            self.form.is_some()
        } else {
            let [start, end] = this.ends.map(|id| self.values.constant_of(id).and_then(Constant::as_integer));
            !matches!((start, end), (Some(start), Some(end)) if end - start < Self::FEW_ROUNDS)
        };
        let [start, end] = this.ends;
        is_worth_it
            && self.values.scalar(this.index).is_integer32()
            && ![this.index, start, end].into_iter().any(|id| self.values.is_varying(id))
            && !Loop::is_byte_fill(&self.values, this.index, this.body)
            && Self::size(this.body) * if self.is_for_processor { 3 } else { 1 } <= self.room
            && this.runs_through()
    }

    /// Writes a loop as three: what is before its middle, the middle, and what is after it.
    fn split(&mut self, this: &Loop<'_>, middle: &Middle, is_through_invocations: bool, out: &mut Block) {
        self.room -= Self::size(this.body) * 3;
        let [start, end] = this.ends;
        let parts = middle.parts(&mut self.values, this, self.lanes, out);
        if parts.has_before {
            let (index, mut body) = self.copy_loop(this, None);
            if is_through_invocations {
                self.rename_variables(&mut body);
            }
            out.push(Statement::For { index, start, end: parts.start, body });
        }
        let (index, mut body) = self.copy_loop(this, Some(middle));
        if is_through_invocations {
            self.rename_variables(&mut body);
            self.choose_form(&Loop::new(index, [parts.start, parts.end], &body));
        }
        let body = self.block(body);
        out.push(Statement::For { index, start: parts.start, end: parts.end, body });
        out.push(Statement::For { index: this.index, start: parts.rest, end, body: this.body.clone() });
    }

    /// Finds out what suits the loop through the invocations.
    fn choose_form(&mut self, invocations: &Loop<'_>) {
        self.is_plain = Form::is_plain(&self.values, &self.locals, invocations);
        self.form = Some(if self.is_plain && self.finds_vectors {
            Form::Plain
        } else {
            Form::without_vectors(&self.values, &self.locals, invocations, self.finds_vectors)
        });
    }

    /// Gives an invocation variables of its own, which it always writes before it reads them. With
    /// those of the loop it is a copy of, what is known about one would have to hold for both.
    fn rename_variables(&mut self, body: &mut Block) {
        fn rename(this: &mut Divider, block: &mut Block, names: &mut HashMap<LocalID, LocalID>) {
            for statement in block {
                if let Statement::StoreLocal { id, index: None, .. }
                | Statement::Let(_, Op::LoadLocal { id, index: None }) = statement
                {
                    *id = *names.entry(*id).or_insert_with(|| {
                        this.locals.push(this.locals[id.0 as usize]);
                        LocalID(this.locals.len() as u32 - 1)
                    });
                }
                if let Statement::Let(value, op @ Op::LoadLocal { .. }) = statement {
                    this.values.definitions[value.0 as usize] = Some(*op);
                }
                statement.blocks_mut().into_iter().flatten().for_each(|block| rename(this, block, names));
            }
        }
        rename(self, body, &mut HashMap::new());
    }

    /// The number and body of a loop for another one, with new values, as each is computed only
    /// once. `middle` is given if the copy is for that.
    fn copy_loop(&mut self, this: &Loop<'_>, middle: Option<&Middle>) -> (ValueID, Block) {
        let index = self.values.new_value(self.values.scalar(this.index), None, false);
        let mut body = Block::new();
        let mut names = HashMap::from([(this.index, index)]);
        self.values.copy(this.body, &mut names, middle.map(|middle| (middle, index)), &mut body);
        (index, body)
    }
}

/// A loop that is looked at.
struct Loop<'a> {
    index: ValueID,
    /// Where it starts and ends.
    ends: [ValueID; 2],
    body: &'a Block,
    /// The values that are computed in it, its own number among them.
    inside: HashSet<ValueID>,
}

impl<'a> Loop<'a> {
    fn new(index: ValueID, ends: [ValueID; 2], body: &'a Block) -> Self {
        let mut inside = HashSet::from([index]);
        Divider::assigned(body, &mut inside);
        Self { index, ends, body, inside }
    }

    /// Whether a value is computed before the loop and is the same in all lanes.
    fn is_outside(&self, values: &Values, id: ValueID) -> bool {
        !self.inside.contains(&id) && !values.is_varying(id)
    }

    /// Whether a value is the same in all rounds and lanes.
    fn is_fixed(&self, values: &Values, id: ValueID) -> bool {
        values.constant_of(id).is_some() || self.is_outside(values, id)
    }

    /// Whether there is nothing but another loop in it.
    fn is_around_another(&self) -> bool {
        matches!(self.body.as_slice(), [Statement::For { .. }])
    }

    /// Whether it goes through all of its rounds, one after the other, without a stop
    /// that others have to wait at.
    fn runs_through(&self) -> bool {
        fn stops(block: &Block, in_loop: bool) -> bool {
            block.iter().any(|statement| match statement {
                Statement::Break => !in_loop,
                Statement::Return | Statement::Barrier => true,
                _ => {
                    let in_loop = in_loop || matches!(statement, Statement::For { .. } | Statement::While { .. });
                    statement.blocks().into_iter().flatten().any(|block| stops(block, in_loop))
                }
            })
        }
        !stops(self.body, false)
    }

    /// Whether a loop only fills bytes, for which the engines of processors know a better way.
    fn is_byte_fill(values: &Values, index: ValueID, body: &Block) -> bool {
        match body.as_slice() {
            [Statement::Store { address, value }] => {
                address.index == index && address.stride == 1 && values.scalar(*value) == Scalar::U8
            }
            _ => false,
        }
    }
}

/// The index of an address, and what it has to be below.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Index {
    value: ValueID,
    bound: Option<ValueID>,
}

impl Index {
    fn of(address: &Address) -> Self {
        Self { value: address.index, bound: address.bound }
    }
}
