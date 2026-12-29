//! Makes programs of random numbers.

use super::*;

pub(super) struct Generator {
    random: Random,
    program: Program,
    /// The values that can be used here.
    visible: Vec<usize>,
    /// Steps that may still be made.
    left: u32,
    /// The variables that live in one of the blocks around the next step.
    scoped: Vec<usize>,
}

impl Generator {
    /// GPUs only get whole subgroups: `docs/kernels.md` asks for them, and Metal's compiler can
    /// take very long for what is done about missing lanes (`.docs/testing.md`).
    pub(super) fn program(seed: u64, is_collective: bool, is_processor: bool) -> Program {
        const WHOLE: [[u32; 3]; 4] = [[64, 1, 1], [8, 8, 1], [16, 2, 2], [32, 4, 1]];
        const ANY: [[u32; 3]; 6] = [[64, 1, 1], [1, 1, 1], [13, 1, 1], [40, 1, 1], [4, 2, 3], [1, 1, 9]];
        let mut own = Self {
            random: Random::new(seed),
            program: Program::default(),
            visible: Vec::new(),
            left: 0,
            scoped: Vec::new(),
        };
        let workgroup = if is_collective && !is_processor { own.pick(&WHOLE) } else { own.pick(&ANY) };
        let groups = own.pick(&[[1, 1, 1], [3, 1, 1], [2, 2, 1], [1, 2, 2]]);
        let missing = workgroup.map(|length| if is_collective { 0 } else { own.below(length) });
        let size = std::array::from_fn(|axis| workgroup[axis] * groups[axis] - missing[axis]);
        let input = 1 + own.below(200);
        let inputs = Program::TYPES.map(|scalar| (0..input).map(|_| own.value(scalar)).collect()).to_vec();
        let elements = workgroup.iter().chain(&groups).product::<u32>() * Program::OWN;
        let output = elements - own.below(elements.min(Memory::MARGIN as u32));
        let mut locals: Vec<_> = (0..2)
            .map(|_| {
                // (The order of these is a part of what a seed means.)
                let scalar = own.scalar();
                Local { length: Some(1 + own.below(9)), ..Local::variable(scalar) }
            })
            .collect();
        locals.extend(Program::TYPES.map(Local::variable));
        locals.push(Local::variable(Scalar::Bool));
        own.program = Program { workgroup, groups, size, is_collective, inputs, output, locals, ..Program::default() };
        // Every type needs a value to begin with.
        let mut steps = Vec::new();
        let number = own.add(&mut steps, Scalar::U32, Function::Position(0), &[]);
        for scalar in Program::TYPES {
            own.add(&mut steps, scalar, Function::Read(Place::Input, u32::MAX), &[number]);
        }
        own.add(&mut steps, Scalar::Bool, Function::Compare(CompareOp::Lt), &[number + 1, number + 1]);
        own.left = 30 + own.below(120);
        steps.extend(own.block(own.left, 3, false, is_collective));
        Program { steps, ..own.program }
    }

    fn below(&mut self, end: u32) -> u32 {
        self.random.below(end)
    }

    fn pick<T: Copy>(&mut self, list: &[T]) -> T {
        self.random.pick(list)
    }

    fn scalar(&mut self) -> Scalar {
        match self.below(8) {
            0 => Scalar::Bool,
            1 | 2 => Scalar::U32,
            _ => self.pick(&Program::TYPES),
        }
    }

    /// A value of the type, often one where something changes.
    fn value(&mut self, scalar: Scalar) -> Value {
        const FLOATS: [f32; 9] = [0.0, 0.5, 2.5, 3.0e9, 65504.0, 65520.0, f32::MAX, f32::INFINITY, f32::NAN];
        let small = self.below(2000) as i128 - 1000;
        if scalar.is_float() {
            let value = if small % 2 == 0 { self.pick(&FLOATS) } else { small as f32 / 8.0 };
            return Value::rounded(scalar, if self.below(3) == 0 { -value } else { value });
        }
        let bit = 1 << self.below(64);
        Value::wrapped(scalar, self.pick(&[small % 5, small, bit, bit - 1, small * (bit + 1)]))
    }

    /// The number of a new value.
    fn name(&mut self, scalar: Scalar) -> usize {
        self.program.values.push(scalar);
        self.visible.push(self.program.values.len() - 1);
        self.program.values.len() - 1
    }

    /// Adds a new value to steps.
    fn add(&mut self, steps: &mut Vec<Step>, scalar: Scalar, function: Function, parts: &[usize]) -> usize {
        let value = self.name(scalar);
        steps.push(Step::Let(value, function, parts.to_vec()));
        value
    }

    /// A value of the type, most often one of the last.
    fn known(&mut self, scalar: Scalar) -> usize {
        let values = self.visible.iter().rev().copied().filter(|value| self.program.values[*value] == scalar);
        let values: Vec<_> = values.collect();
        let end = 1 + self.below(values.len() as u32) as usize;
        self.pick(&values[..end])
    }

    /// Where values of the type can be, and the end of an index: that of the place, a little more,
    /// or none.
    fn place(&mut self, scalar: Scalar) -> (Place, u32) {
        let scoped: Vec<_> =
            self.scoped.iter().copied().filter(|local| self.program.locals[*local].scalar == scalar).collect();
        if !scoped.is_empty() && self.below(4) != 0 {
            return (Place::Local(self.pick(&scoped)), 1);
        }
        let locals = (0..13).filter(|local| self.program.locals[*local].scalar == scalar).map(Place::Local);
        let mut places: Vec<_> = locals.collect();
        if scalar != Scalar::Bool {
            places.extend([Place::Input, Place::Output]);
        }
        let place = self.pick(&places);
        let length = match place {
            Place::Input => self.program.inputs[0].len() as u32,
            Place::Output => return (place, Program::OWN),
            Place::Local(local) => self.program.locals[local].length.unwrap_or(1),
        };
        (place, self.pick(&[length, length + 3, u32::MAX]))
    }

    /// Makes up to `count` steps, whose values end with them.
    fn block(&mut self, count: u32, depth: u32, in_loop: bool, together: bool) -> Vec<Step> {
        let before = self.visible.len();
        let mut steps = Vec::new();
        for _ in 0..count.min(self.left) {
            self.left = self.left.saturating_sub(1);
            if !self.scoped.is_empty() && self.below(5) < 2 {
                self.change_scoped(&mut steps);
                continue;
            }
            let step = match self.below(10) {
                0..=2 if together => self.share(&mut steps, depth),
                3 | 4 if depth > 0 => self.branch(&mut steps, depth, in_loop),
                5 => {
                    let scalar = self.scalar();
                    match self.place(scalar) {
                        (Place::Input, _) => self.define(),
                        (place, end) => Step::Write(place, end, self.known(Scalar::U32), self.known(scalar)),
                    }
                }
                _ => self.define(),
            };
            steps.push(step);
        }
        // Otherwise the optimizer may drop all of it.
        for place in before..self.visible.len() {
            let value = self.visible[place];
            if self.program.values[value] != Scalar::Bool {
                steps.push(Step::Write(Place::Output, Program::OWN, self.known(Scalar::U32), value));
            }
        }
        self.visible.truncate(before);
        steps
    }

    /// A new value that every invocation computes alone.
    fn define(&mut self) -> Step {
        const UNARY: [UnaryOp; 5] = [UnaryOp::Neg, UnaryOp::Not, UnaryOp::Abs, UnaryOp::Floor, UnaryOp::Round];
        const BINARY: [BinaryOp; 13] = {
            use BinaryOp::*;
            [Add, Sub, Mul, MulHigh, Rem, Min, Max, And, Or, Xor, Shl, Shr, Div]
        };
        const COMPARE: [CompareOp; 6] = {
            use CompareOp::*;
            [Eq, Ne, Lt, Le, Gt, Ge]
        };
        let scalar = self.scalar();
        let (function, parts) = match self.below(13) {
            0 => (Function::Constant(self.value(scalar)), vec![]),
            1 if scalar == Scalar::U32 => (Function::Position(self.below(8) as usize), vec![]),
            2 => {
                let list: Vec<_> = UNARY.into_iter().filter(|op| op.accepts(scalar)).collect();
                (Function::Unary(self.pick(&list)), vec![scalar])
            }
            3 => (Function::Select, vec![Scalar::Bool, scalar, scalar]),
            4 | 5 if scalar == Scalar::Bool => (Function::Compare(self.pick(&COMPARE)), vec![self.scalar(); 2]),
            4 => (Function::Cast, vec![self.scalar()]),
            5 => {
                let list: Vec<_> = Program::TYPES.into_iter().filter(|other| other.size() == scalar.size()).collect();
                (Function::Bitcast, vec![self.pick(&list)])
            }
            6..=8 => {
                let (place, end) = self.place(scalar);
                (Function::Read(place, end), vec![Scalar::U32])
            }
            _ => {
                // The quotient of floats need not be exact on every device. (Nor need roots.)
                let list = &BINARY[..if scalar.is_float() { 12 } else { 13 }];
                let list: Vec<_> = list.iter().copied().filter(|op| op.accepts(scalar)).collect();
                (Function::Binary(self.pick(&list)), vec![scalar; 2])
            }
        };
        let parts = parts.into_iter().map(|part| self.known(part)).collect();
        Step::Let(self.name(scalar), function, parts)
    }

    /// An `if` or a loop. What has to come before it is added to `steps`.
    fn branch(&mut self, steps: &mut Vec<Step>, depth: u32, in_loop: bool) -> Step {
        let before = self.visible.len();
        match self.below(5) {
            0 | 1 => {
                let condition = self.known(Scalar::Bool);
                let otherwise = if self.below(2) == 0 { self.inner(depth, in_loop) } else { Vec::new() };
                Step::If(condition, self.inner(depth, in_loop), otherwise)
            }
            2 | 3 => {
                let scalar = self.pick(&Program::TYPES[..8]);
                let largest = (1 << (scalar.size() * 8 - scalar.is_signed() as u32)) - 1;
                let (limit, end) = (self.pick(&[4, 5, 6, largest]), self.known(scalar));
                let (counter, body) = (self.name(scalar), self.inner(depth, true));
                self.visible.truncate(before);
                Step::For(counter, limit, Some(end), body)
            }
            _ => {
                // A variable that nothing else writes to makes sure that the loop ends.
                self.program.locals.push(Local::variable(Scalar::U32));
                let left = Place::Local(self.program.locals.len() - 1);
                let [rounds, zero, one] = [1 + self.below(5), 0, 1].map(|number| {
                    self.add(steps, Scalar::U32, Function::Constant(Value::Integer(number as i128)), &[])
                });
                steps.push(Step::Write(left, 1, zero, rounds));
                let before = self.visible.len();
                let mut head = (0..4).map(|_| self.define()).collect();
                let wanted = self.known(Scalar::Bool);
                let rounds = self.add(&mut head, Scalar::U32, Function::Read(left, 1), &[zero]);
                let is_left = self.add(&mut head, Scalar::Bool, Function::Compare(CompareOp::Ne), &[rounds, zero]);
                let condition = self.add(&mut head, Scalar::Bool, Function::Binary(BinaryOp::And), &[wanted, is_left]);
                self.visible.truncate(before);
                let mut body = Vec::new();
                let rounds = self.add(&mut body, Scalar::U32, Function::Read(left, 1), &[zero]);
                let rounds = self.add(&mut body, Scalar::U32, Function::Binary(BinaryOp::Sub), &[rounds, one]);
                body.push(Step::Write(left, 1, zero, rounds));
                body.extend(self.inner(depth, true));
                self.visible.truncate(before);
                Step::While(head, condition, body)
            }
        }
    }

    /// Changes a variable of a block around this step, as counters and sums are.
    fn change_scoped(&mut self, steps: &mut Vec<Step>) {
        let scoped = self.scoped.clone();
        let place = Place::Local(self.pick(&scoped));
        let Place::Local(local) = place else { return };
        let scalar = self.program.locals[local].scalar;
        let zero = self.known(Scalar::U32);
        let old = self.add(steps, scalar, Function::Read(place, 1), &[zero]);
        let other = self.known(scalar);
        let op = if scalar == Scalar::Bool { BinaryOp::Xor } else { BinaryOp::Add };
        let new = self.add(steps, scalar, Function::Binary(op), &[old, other]);
        steps.push(Step::Write(place, 1, zero, new));
    }

    /// Declares variables that only live in the block that begins here. Mostly they start with a
    /// constant, which is the same for all.
    fn declare_scoped(&mut self, steps: &mut Vec<Step>) {
        for _ in 0..self.below(4) {
            let scalar = self.pick(&[Scalar::U32, Scalar::I32, Scalar::Bool, Scalar::U8, Scalar::F32]);
            let zero = self.add(steps, Scalar::U32, Function::Constant(Value::Integer(0)), &[]);
            let first = if scalar != Scalar::Bool && self.below(3) != 0 {
                let value = self.value(scalar);
                self.add(steps, scalar, Function::Constant(value), &[])
            } else {
                self.known(scalar)
            };
            self.program.locals.push(Local::variable(scalar));
            let local = self.program.locals.len() - 1;
            steps.push(Step::Write(Place::Local(local), 1, zero, first));
            self.scoped.push(local);
        }
    }

    /// The block of a branch or loop, which the invocation may leave at the end.
    fn inner(&mut self, depth: u32, in_loop: bool) -> Vec<Step> {
        let count = 1 + self.below(12);
        let (scoped, visible) = (self.scoped.len(), self.visible.len());
        let mut steps = Vec::new();
        self.declare_scoped(&mut steps);
        steps.append(&mut self.block(count, depth - 1, in_loop, false));
        self.visible.truncate(visible);
        self.scoped.truncate(scoped);
        match self.below(10) {
            0 | 1 if in_loop => steps.push(Step::Leave(Exit::Break)),
            2 | 3 if in_loop => steps.push(Step::Leave(Exit::Continue)),
            // (Others would miss it in what they do together.)
            4 if !self.program.is_collective => steps.push(Step::Leave(Exit::Return)),
            _ => {}
        }
        steps
    }

    /// A step that a workgroup does together.
    fn share(&mut self, steps: &mut Vec<Step>, depth: u32) -> Step {
        let kind = self.below(if depth < 2 { 6 } else { 8 });
        if kind == 7 {
            // (By the place of the workgroup, which differs between them.)
            let axis = 5 + self.below(3) as usize;
            let place = self.add(steps, Scalar::U32, Function::Position(axis), &[]);
            let limit = Function::Constant(Value::Integer(self.below(3) as i128));
            let limit = self.add(steps, Scalar::U32, limit, &[]);
            let condition = self.add(steps, Scalar::Bool, Function::Compare(CompareOp::Lt), &[place, limit]);
            let (then, otherwise) = (self.block(8, depth - 1, false, true), self.block(8, depth - 1, false, true));
            return Step::Choose(condition, then, otherwise);
        }
        if kind == 6 {
            // (Nobody may leave this loop alone.)
            let (counter, body) = (self.name(Scalar::U32), self.block(12, depth - 1, false, true));
            self.visible.retain(|value| *value != counter);
            return Step::For(counter, 4, None, body);
        }
        let op = self.pick(&[BinaryOp::Add, BinaryOp::Min, BinaryOp::Max]);
        let function = [Function::Exchange, Function::Shuffle, Function::Reduce(op)][kind as usize / 2];
        let scalar = if kind < 4 { self.scalar() } else { self.pick(&[Scalar::I32, Scalar::U32]) };
        let parts = vec![self.known(scalar), self.known(Scalar::U32)];
        Step::Let(self.name(scalar), function, parts)
    }
}
