use super::{Access, Array, BinaryOp, Block, Blocks, Kernel, Operation, Scalar, Statement, Value};
use std::collections::{HashMap, HashSet};

/// Divides loops so that their middle needs no checks of indices.
///
/// A check in every round keeps compilers from making vectors of a loop. Where an
/// index is `scale * counter + rest`, with a `rest` that the loop does not change,
/// the rounds in which it is inside of its buffer are computed before the loop:
///
/// ```text
/// for i in start..end { body }      for i in start..low  { body }
///                               =>  for i in low..high   { body without these checks }
///                                   for i in high..end   { body }
/// ```
///
/// What makes this right:
///
/// - `low` and `high` are computed with 64 bits, where nothing wraps. The index of
///   the kernel is computed with 32 bits that wrap, and is the same number modulo
///   2^32. Inside of `low..high` the exact number is at least zero and below the
///   length, which is below 2^32: so the wrapped index is that number.
/// - The body is not rewritten. Its copy in the middle computes each index as
///   before, from the same values.
/// - `rest` is made of values that the loop does not change: values from before
///   it, and what is computed from them and from arguments without reading
///   memory. Those are computed once more before the loop, by the same
///   operations.
pub struct Loops<'a> {
    kernel: &'a mut Kernel,
    /// The operation of each value; `None` for the counters of loops.
    definitions: Vec<Option<Operation>>,
    /// The statements of the kernel, to keep it from growing without end.
    size: usize,
}

/// An index as `scale * counter + constant + sum of (factor * fixed)`, modulo 2^32,
/// where each `fixed` is a value that the loop does not change.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct Index {
    scale: u32,
    constant: u32,
    terms: Vec<(Value, u32)>,
}

impl Index {
    /// More terms than this are not worth a loop of their own.
    const TERMS: usize = 6;

    fn constant(constant: u32) -> Self {
        Self { scale: 0, constant, terms: Vec::new() }
    }

    fn fixed(fixed: Value) -> Self {
        Self { scale: 0, constant: 0, terms: vec![(fixed, 1)] }
    }

    /// `self + factor * other`.
    fn plus(mut self, other: &Self, factor: u32) -> Option<Self> {
        self.scale = self.scale.wrapping_add(other.scale.wrapping_mul(factor));
        self.constant = self.constant.wrapping_add(other.constant.wrapping_mul(factor));
        for (fixed, other_factor) in &other.terms {
            let by = other_factor.wrapping_mul(factor);
            match self.terms.iter_mut().find(|(known, _)| known == fixed) {
                Some((_, factor)) => *factor = factor.wrapping_add(by),
                None => self.terms.push((*fixed, by)),
            }
        }
        self.terms.retain(|(_, factor)| *factor != 0);
        // One order, so that equal sums are equal forms.
        self.terms.sort_by_key(|(fixed, _)| fixed.0);
        (self.terms.len() <= Self::TERMS).then_some(self)
    }

    fn times(&self, factor: u32) -> Self {
        Self::constant(0).plus(self, factor).expect("a product has the terms of its factor")
    }

    /// The number that the index is if it does not depend on the loop or on fixed
    /// values.
    fn number(&self) -> Option<u32> {
        (self.scale == 0 && self.terms.is_empty()).then_some(self.constant)
    }
}

/// Indices into one container that differ by constants only.
struct Group {
    container: Container,
    /// The form of the first index.
    form: Index,
    /// How far the least and the greatest index lie from the first.
    least: i64,
    greatest: i64,
    /// The values of the indices, each with how far it lies from the first.
    indices: Vec<(Value, i64)>,
}

/// What was found out about the values of one loop.
#[derive(Default)]
struct Known {
    forms: HashMap<Value, Option<Index>>,
    fixed: HashMap<Value, bool>,
}

/// What is read or written at an index: a buffer, or an array of this length.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Container {
    Buffer(u32),
    Array(Array, u32),
}

impl<'a> Loops<'a> {
    /// A body of more statements than this is not copied.
    const BODY: usize = 400;
    /// A kernel does not grow beyond this many statements.
    const KERNEL: usize = 30_000;
    /// More indices than this are not asked about before one loop.
    const QUESTIONS: usize = 12;
    /// Deeper sums are left alone: the stack of a thread is small.
    const DEPTH: u32 = 64;

    pub fn split(kernel: &'a mut Kernel) {
        let mut definitions = vec![None; kernel.types.len()];
        let mut size = 0;
        Blocks::each(&kernel.body, &mut |statement| {
            size += 1;
            if let Statement::Compute(value, operation) = statement {
                definitions[value.index()] = Some(*operation);
            }
        });
        let body = std::mem::take(&mut kernel.body);
        let mut loops = Self { kernel, definitions, size };
        let body = loops.block(body);
        loops.kernel.body = body;
        // What is not checked any more was shown to be inside.
        loops.kernel.trusted = true;
    }

    fn size(block: &Block) -> usize {
        let mut size = 0;
        Blocks::each(block, &mut |_| size += 1);
        size
    }

    /// Divides the loops of a block, the inner ones first.
    fn block(&mut self, block: Block) -> Block {
        let mut out = Block::with_capacity(block.len());
        for mut statement in block {
            for inner in statement.blocks_mut() {
                *inner = self.block(std::mem::take(inner));
            }
            match statement {
                Statement::For { counter, start, end, body } => self.divide(&mut out, counter, start, end, body),
                other => out.push(other),
            }
        }
        out
    }

    fn compute(&mut self, out: &mut Block, operation: Operation) -> Value {
        let value = self.kernel.value(self.kernel.result(&operation));
        self.definitions.push(Some(operation));
        out.push(Statement::Compute(value, operation));
        value
    }

    fn constant(&mut self, out: &mut Block, scalar: Scalar, bits: u64) -> Value {
        self.compute(out, Operation::Constant(scalar, bits))
    }

    fn binary(&mut self, out: &mut Block, op: BinaryOp, a: Value, b: Value) -> Value {
        self.compute(out, Operation::Binary(op, a, b))
    }

    /// Whether a `Break` in the block leaves the loop that the block is the body of.
    fn leaves(block: &Block) -> bool {
        block.iter().any(|statement| match statement {
            Statement::Break => true,
            Statement::If(_, then, otherwise) => Self::leaves(then) || Self::leaves(otherwise),
            _ => false,
        })
    }

    /// Adds a `For`, divided where that saves checks.
    fn divide(&mut self, out: &mut Block, counter: Value, start: Value, end: Value, body: Block) {
        let whole = |body| Statement::For { counter, start, end, body };
        let size = Self::size(&body);
        let fits = size <= Self::BODY && self.size + 2 * size <= Self::KERNEL;
        if self.kernel.scalar(counter) != Scalar::U32 || !fits || Self::leaves(&body) {
            return out.push(whole(body));
        }
        // The values of the body: everything else is from before the loop.
        // (The counter is one of them: it is another number in every round.)
        let mut inside = HashSet::from([counter]);
        Blocks::each(&body, &mut |statement| inside.extend(statement.defines()));

        // The indices that are checked, in groups that one question answers:
        // those of one container that differ by constants only.
        let mut known = Known::default();
        let mut groups: Vec<Group> = Vec::new();
        let mut places = Vec::new();
        Blocks::each(&body, &mut |statement| Self::checked(self.kernel, statement, &mut places));
        for (container, index) in places {
            if groups
                .iter()
                .any(|group| group.container == container && group.indices.iter().any(|(known, _)| *known == index))
            {
                continue;
            }
            let Some(form) = self.index(index, counter, &inside, &mut known, 0) else { continue };
            // A scale of 2^31 and more is a step backwards, which is not divided.
            // An index of an array that is a number is checked when the kernel is
            // lowered, for nothing.
            if form.scale >= 1 << 31 || (form.number().is_some() && matches!(container, Container::Array(..))) {
                continue;
            }
            let same = |group: &Group| {
                group.container == container && group.form.scale == form.scale && group.form.terms == form.terms
            };
            let Some(at) = groups.iter().position(same) else {
                if groups.len() < Self::QUESTIONS {
                    groups.push(Group { container, form, least: 0, greatest: 0, indices: vec![(index, 0)] });
                }
                continue;
            };
            // How far this index lies from the first of the group.
            let group = &mut groups[at];
            let offset = form.constant.wrapping_sub(group.form.constant) as i32 as i64;
            let (least, greatest) = (group.least.min(offset), group.greatest.max(offset));
            if greatest - least < 1 << 31 {
                (group.least, group.greatest) = (least, greatest);
                group.indices.push((index, offset));
            }
        }
        if groups.is_empty() {
            return out.push(whole(body));
        }

        // The rounds from `low` to below `high` are inside for every group.
        let (first, last) = (self.widen(out, start), self.widen(out, end));
        let (mut low, mut high) = (first, last);
        let mut copies = HashMap::new();
        for group in &groups {
            let (from, to) = self.rounds(out, group, &inside, &mut copies);
            low = self.binary(out, BinaryOp::Max, low, from);
            high = self.binary(out, BinaryOp::Min, high, to);
        }
        let low = self.binary(out, BinaryOp::Min, low, last);
        let high = self.binary(out, BinaryOp::Max, high, low);
        let low = self.compute(out, Operation::Cast(low, Scalar::U32));
        let high = self.compute(out, Operation::Cast(high, Scalar::U32));

        // Each index that is inside, with its group and how far it lies from the
        // first index of the group.
        let mut proven = Proven::default();
        for (number, group) in groups.iter().enumerate() {
            for (index, offset) in &group.indices {
                proven.places.insert((group.container, *index), (number, *offset));
            }
        }
        let middle = self.copy(&body, counter, Some(&mut proven));
        let after = self.copy(&body, counter, None);
        self.size += 2 * size;
        out.push(Statement::For { counter, start, end: low, body });
        out.push(Statement::For { counter: middle.0, start: low, end: high, body: middle.1 });
        out.push(Statement::For { counter: after.0, start: high, end, body: after.1 });
    }

    /// Notes the container and the index of a statement that is checked.
    fn checked(kernel: &Kernel, statement: &Statement, places: &mut Vec<(Container, Value)>) {
        let array = |array: Array| Container::Array(array, kernel.arrays[array.0 as usize].1);
        let buffer = |access: &Access| access.checked.then_some((Container::Buffer(access.buffer), access.index));
        places.extend(match statement {
            Statement::Compute(_, Operation::Load { access, .. })
            | Statement::Compute(_, Operation::Atomic { access, .. })
            | Statement::Compute(_, Operation::CompareExchange { access, .. })
            | Statement::Store { access, .. } => buffer(access),
            Statement::Compute(_, Operation::LoadElement { array: of, index, checked: true })
            | Statement::StoreElement { array: of, index, checked: true, .. } => Some((array(*of), *index)),
            _ => None,
        });
    }

    /// Whether a value is the same in every round of a loop with these values
    /// `inside`: it is from before the loop, or computed from such values without
    /// reading memory.
    fn is_fixed(&self, value: Value, inside: &HashSet<Value>, known: &mut HashMap<Value, bool>, depth: u32) -> bool {
        if !inside.contains(&value) {
            return true;
        }
        if let Some(fixed) = known.get(&value) {
            return *fixed;
        }
        let fixed = match self.definitions[value.index()] {
            Some(operation) if operation.is_pure() && depth <= Self::DEPTH => {
                let mut fixed = true;
                operation.operands(|operand| fixed = fixed && self.is_fixed(operand, inside, known, depth + 1));
                fixed
            }
            _ => false,
        };
        known.insert(value, fixed);
        fixed
    }

    /// The form of an index, if it is a sum of the counter and of what the loop
    /// does not change, each times a constant.
    fn index(
        &self,
        value: Value,
        counter: Value,
        inside: &HashSet<Value>,
        known: &mut Known,
        depth: u32,
    ) -> Option<Index> {
        if value == counter {
            return Some(Index { scale: 1, constant: 0, terms: Vec::new() });
        }
        if self.kernel.scalar(value) != Scalar::U32 || depth > Self::DEPTH {
            return None;
        }
        if let Some(Operation::Constant(_, bits)) = self.definitions[value.index()] {
            return Some(Index::constant(bits as u32));
        }
        if self.is_fixed(value, inside, &mut known.fixed, 0) {
            return Some(Index::fixed(value));
        }
        if let Some(form) = known.forms.get(&value) {
            return form.clone();
        }
        let of = |value: Value, known: &mut Known| self.index(value, counter, inside, known, depth + 1);
        let form = match self.definitions[value.index()]? {
            Operation::Binary(BinaryOp::Add, a, b) => of(a, known).and_then(|a| a.plus(&of(b, known)?, 1)),
            Operation::Binary(BinaryOp::Sub, a, b) => of(a, known).and_then(|a| a.plus(&of(b, known)?, u32::MAX)),
            Operation::Binary(BinaryOp::Mul, a, b) => match (of(a, known), of(b, known)) {
                (Some(a), Some(b)) => match (a.number(), b.number()) {
                    (_, Some(factor)) => Some(a.times(factor)),
                    (Some(factor), None) => Some(b.times(factor)),
                    (None, None) => None,
                },
                _ => None,
            },
            Operation::Binary(BinaryOp::Shl, a, b) => match (of(a, known), of(b, known).and_then(|b| b.number())) {
                (Some(a), Some(distance)) => Some(a.times(1u32.wrapping_shl(distance))),
                _ => None,
            },
            _ => None,
        };
        known.forms.insert(value, form.clone());
        form
    }

    /// A value that the loop does not change, computed before the loop: itself if
    /// it is from before the loop, else a copy of the operations that give it.
    fn before(
        &mut self,
        out: &mut Block,
        value: Value,
        inside: &HashSet<Value>,
        copies: &mut HashMap<Value, Value>,
    ) -> Value {
        if !inside.contains(&value) {
            return value;
        }
        if let Some(copy) = copies.get(&value) {
            return *copy;
        }
        let mut operation = self.definitions[value.index()].expect("a fixed value has an operation");
        let mut operands = Vec::new();
        operation.operands(|operand| operands.push(operand));
        let mut operands = operands
            .into_iter()
            .map(|operand| self.before(out, operand, inside, copies))
            .collect::<Vec<_>>()
            .into_iter();
        operation.operands_mut(|operand| *operand = operands.next().expect("as many as were taken"));
        let copy = self.compute(out, operation);
        copies.insert(value, copy);
        copy
    }

    fn widen(&mut self, out: &mut Block, value: Value) -> Value {
        self.compute(out, Operation::Cast(value, Scalar::U64))
    }

    /// The rounds in which all indices of a group are inside of their container:
    /// from the first value to below the second, as numbers of 64 bits.
    ///
    /// The question is asked for the least index of the group, and for a container
    /// that is shorter by the distance to the greatest: then the others, which lie
    /// between the two, are inside as well, and none of them wraps.
    fn rounds(
        &mut self,
        out: &mut Block,
        group: &Group,
        inside: &HashSet<Value>,
        copies: &mut HashMap<Value, Value>,
    ) -> (Value, Value) {
        // What the loop does not change, as the kernel computes it: with 32 bits.
        let least = group.form.constant.wrapping_add(group.least as u32);
        let mut rest = self.constant(out, Scalar::U32, least as u64);
        for (fixed, factor) in &group.form.terms {
            let mut term = self.before(out, *fixed, inside, copies);
            if *factor != 1 {
                let factor = self.constant(out, Scalar::U32, *factor as u64);
                term = self.binary(out, BinaryOp::Mul, term, factor);
            }
            rest = self.binary(out, BinaryOp::Add, rest, term);
        }
        let length = match group.container {
            Container::Buffer(buffer) => self.compute(out, Operation::Length(buffer)),
            Container::Array(_, length) => self.constant(out, Scalar::U32, length as u64),
        };
        // The length less the distance from the least to the greatest index, or
        // zero if the container is not even that long.
        let spread = self.constant(out, Scalar::U32, (group.greatest - group.least) as u64);
        let shorter = self.binary(out, BinaryOp::Sub, length, spread);
        let fits = self.binary(out, BinaryOp::Le, spread, length);
        let none = self.constant(out, Scalar::U32, 0);
        let length = self.compute(out, Operation::Select(fits, shorter, none));
        let form = &group.form;
        // Whether the index of round 0 is inside, as the number that `rest` is.
        let starts_inside = self.binary(out, BinaryOp::Lt, rest, length);
        let (rest, length) = (self.widen(out, rest), self.widen(out, length));
        let zero = self.constant(out, Scalar::U64, 0);
        if form.scale == 0 {
            // The same index in every round: all of them are inside, or none.
            let all = self.constant(out, Scalar::U64, 1 << 33);
            return (zero, self.compute(out, Operation::Select(starts_inside, all, zero)));
        }
        let scale = self.constant(out, Scalar::U64, form.scale as u64);
        let round_up = self.constant(out, Scalar::U64, form.scale as u64 - 1);
        // The least number of rounds whose steps make up for `distance`.
        let steps = |this: &mut Self, out: &mut Block, distance: Value| {
            let distance = this.binary(out, BinaryOp::Add, distance, round_up);
            this.binary(out, BinaryOp::Div, distance, scale)
        };
        // Two numbers are `rest` modulo 2^32: `rest` itself, from which the index
        // rises until it reaches the length, and `rest - 2^32`, from which it has
        // to rise to zero first. The first is right where round 0 is inside.
        let whole = self.constant(out, Scalar::U64, 1 << 32);
        let below = self.binary(out, BinaryOp::Sub, whole, rest);
        let (to_length, to_zero) = (self.binary(out, BinaryOp::Sub, length, rest), below);
        let to_length_from_below = self.binary(out, BinaryOp::Add, length, below);
        let (up, from_below, up_from_below) =
            (steps(self, out, to_length), steps(self, out, to_zero), steps(self, out, to_length_from_below));
        let from = self.compute(out, Operation::Select(starts_inside, zero, from_below));
        let to = self.compute(out, Operation::Select(starts_inside, up, up_from_below));
        (from, to)
    }

    /// A copy of the body of a loop with values of its own, and its counter.
    /// Accesses that are `proven` to be inside are not checked in it.
    fn copy(&mut self, body: &Block, counter: Value, proven: Option<&mut Proven>) -> (Value, Block) {
        let mut names = HashMap::new();
        let copied = self.kernel.value(Scalar::U32);
        self.definitions.push(None);
        names.insert(counter, copied);
        let mut none = Proven::default();
        let block = self.copy_block(body, &mut names, proven.unwrap_or(&mut none), true);
        (copied, block)
    }

    /// `top` says whether the block is the body of the loop itself: what it
    /// computes can be used in all that follows.
    fn copy_block(
        &mut self,
        block: &Block,
        names: &mut HashMap<Value, Value>,
        proven: &mut Proven,
        top: bool,
    ) -> Block {
        let mut out = Block::with_capacity(block.len());
        for statement in block {
            let length = |array: Array| self.kernel.arrays[array.0 as usize].1;
            let mut copy = match statement {
                Statement::If(condition, then, otherwise) => {
                    let then = self.copy_block(then, names, proven, false);
                    Statement::If(*condition, then, self.copy_block(otherwise, names, proven, false))
                }
                Statement::Loop(body) => Statement::Loop(self.copy_block(body, names, proven, false)),
                Statement::For { counter, start, end, body } => {
                    let copied = self.kernel.value(self.kernel.scalar(*counter));
                    self.definitions.push(None);
                    names.insert(*counter, copied);
                    let body = self.copy_block(body, names, proven, false);
                    Statement::For { counter: copied, start: *start, end: *end, body }
                }
                Statement::Compute(value, operation) => {
                    let mut operation = *operation;
                    match &mut operation {
                        Operation::Load { access, .. }
                        | Operation::Atomic { access, .. }
                        | Operation::CompareExchange { access, .. } => *access = proven.access(*access),
                        Operation::LoadElement { array, index, checked } => {
                            *checked &=
                                !proven.places.contains_key(&(Container::Array(*array, length(*array)), *index));
                        }
                        _ => {}
                    }
                    Statement::Compute(*value, operation)
                }
                Statement::Store { access, value } => {
                    Statement::Store { access: proven.access(*access), value: *value }
                }
                Statement::StoreElement { array, index, value, checked } => {
                    let checked =
                        *checked && !proven.places.contains_key(&(Container::Array(*array, length(*array)), *index));
                    Statement::StoreElement { array: *array, index: *index, value: *value, checked }
                }
                other => other.clone(),
            };
            copy.operands_mut(|value| *value = names.get(value).copied().unwrap_or(*value));
            if let Statement::Compute(value, operation) = &mut copy {
                if top {
                    proven.computed(*value);
                }
                let copied = self.kernel.value(self.kernel.scalar(*value));
                self.definitions.push(Some(*operation));
                names.insert(*value, copied);
                *value = copied;
            }
            out.push(copy);
        }
        out
    }
}

/// The indices of a loop that are inside of their containers in its middle.
#[derive(Default)]
struct Proven {
    /// The group of each index, and how far the index lies from the first index
    /// of the group.
    places: HashMap<(Container, Value), (usize, i64)>,
    /// For each group, an index that the body of the loop has computed, with its
    /// distance from the first: what follows can name its elements from there.
    anchors: HashMap<usize, (Value, i64)>,
}

impl Proven {
    /// Notes a value that the body of the loop itself has computed.
    fn computed(&mut self, value: Value) {
        let groups = self.places.iter().filter(|((_, index), _)| *index == value);
        let found: Vec<_> = groups.map(|(_, (group, offset))| (*group, *offset)).collect();
        for (group, offset) in found {
            self.anchors.entry(group).or_insert((value, offset));
        }
    }

    /// An access as the middle of the loop makes it: without a check if its index
    /// is inside, and from the anchor of its group if there is one. Elements
    /// that are named from one index are neighbours that engines can see.
    fn access(&self, access: Access) -> Access {
        let Some((group, offset)) = self.places.get(&(Container::Buffer(access.buffer), access.index)) else {
            return access;
        };
        match self.anchors.get(group) {
            // (The distance fits: the indices of a group lie less than 2^31 apart.)
            Some((anchor, from)) => {
                Access { index: *anchor, displacement: (offset - from) as i32, checked: false, ..access }
            }
            None => Access { checked: false, ..access },
        }
    }
}
