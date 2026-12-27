//! Random kernels, against a simple reading of what the representation means
//! (`mibri::ir` and `.docs/language.md`).
//!
//! A `Generator` makes a `Program`. A `Writer` describes it to the device, and a `Reference`
//! computes what has to come out. It uses nothing of Mibri's own arithmetic, or both could be
//! wrong in the same way.

mod common;

use common::Devices;
use half::f16;
use mibri::ir::*;
use mibri::kernel::{Expr, Group, Integer, Number, Subgroup};
use mibri::{BackendKind, Device, Invocation, bytemuck, kernel};
use std::sync::Arc;

/// A `bool` is held as 0 or 1, and a half as the `f32` that equals it.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
enum Value {
    Integer(i128),
    Float(f32),
}

impl Value {
    /// What is left of an integer in the width of its type.
    fn wrapped(scalar: Scalar, value: i128) -> Self {
        let end = if scalar == Scalar::Bool { 2 } else { 1 << (scalar.size() * 8) };
        let rest = value & (end - 1);
        Self::Integer(if scalar.is_signed() && rest >= end / 2 { rest - end } else { rest })
    }

    fn rounded(scalar: Scalar, value: f32) -> Self {
        Self::Float(if scalar == Scalar::F16 { f16::from_f32(value).to_f32() } else { value })
    }

    /// The smallest float that kernels go on with. All that they compute is compared with it:
    /// NaN, -0 and what is smaller become 0. The bits of a NaN, the sign of `min(0, -0)` and
    /// whether subnormal numbers are zero differ between devices.
    fn smallest(scalar: Scalar) -> Self {
        Self::Float(if scalar == Scalar::F16 { 2f32.powi(-12) } else { 2f32.powi(-100) })
    }

    fn settled(self, scalar: Scalar) -> Self {
        let Self::Float(value) = self else { return self };
        let is_kept = Self::rounded(scalar, value.abs()) >= Self::smallest(scalar);
        if is_kept { Self::rounded(scalar, value) } else { Self::Float(0.0) }
    }

    fn integer(self) -> i128 {
        let Self::Integer(value) = self else { panic!("{self:?} is no integer") };
        value
    }

    fn bits(self, scalar: Scalar) -> u64 {
        match self {
            Self::Integer(value) => value as u64,
            Self::Float(value) if scalar == Scalar::F16 => f16::from_f32(value).to_bits() as u64,
            Self::Float(value) => value.to_bits() as u64,
        }
    }

    fn from_bits(scalar: Scalar, bits: u64) -> Self {
        match scalar {
            Scalar::F16 => Self::Float(f16::from_bits(bits as u16).to_f32()),
            Scalar::F32 => Self::Float(f32::from_bits(bits as u32)),
            _ => Self::wrapped(scalar, bits as i128),
        }
    }

    fn unary(self, op: UnaryOp, scalar: Scalar) -> Self {
        match (self, op) {
            (Self::Integer(value), UnaryOp::Neg) => Self::wrapped(scalar, -value),
            (Self::Integer(value), UnaryOp::Not) => Self::wrapped(scalar, !value),
            (Self::Integer(value), UnaryOp::Abs) => Self::wrapped(scalar, value.abs()),
            (Self::Float(value), UnaryOp::Neg) => Self::Float(-value),
            (Self::Float(value), UnaryOp::Abs) => Self::Float(value.abs()),
            (Self::Float(value), UnaryOp::Floor) => Self::Float(value.floor()),
            (Self::Float(value), UnaryOp::Round) => Self::Float(value.round_ties_even()),
            _ => unreachable!("{op:?} of {self:?} is not generated"),
        }
    }

    fn binary(self, op: BinaryOp, other: Self, scalar: Scalar) -> Self {
        let distance = |b: i128| b & (scalar.size() as i128 * 8 - 1);
        match (op, self, other) {
            (BinaryOp::Add, Self::Integer(a), Self::Integer(b)) => Self::wrapped(scalar, a + b),
            (BinaryOp::Sub, Self::Integer(a), Self::Integer(b)) => Self::wrapped(scalar, a - b),
            (BinaryOp::Mul, Self::Integer(a), Self::Integer(b)) => Self::wrapped(scalar, a.wrapping_mul(b)),
            (BinaryOp::MulHigh, Self::Integer(a), Self::Integer(b)) => Self::wrapped(scalar, (a * b) >> 32),
            (BinaryOp::Div, Self::Integer(a), Self::Integer(b)) => Self::wrapped(scalar, a.checked_div(b).unwrap_or(0)),
            (BinaryOp::Rem, Self::Integer(a), Self::Integer(b)) => Self::wrapped(scalar, a.checked_rem(b).unwrap_or(0)),
            (BinaryOp::Min, Self::Integer(a), Self::Integer(b)) => Self::Integer(a.min(b)),
            (BinaryOp::Max, Self::Integer(a), Self::Integer(b)) => Self::Integer(a.max(b)),
            (BinaryOp::And, Self::Integer(a), Self::Integer(b)) => Self::Integer(a & b),
            (BinaryOp::Or, Self::Integer(a), Self::Integer(b)) => Self::Integer(a | b),
            (BinaryOp::Xor, Self::Integer(a), Self::Integer(b)) => Self::Integer(a ^ b),
            (BinaryOp::Shl, Self::Integer(a), Self::Integer(b)) => Self::wrapped(scalar, a << distance(b)),
            (BinaryOp::Shr, Self::Integer(a), Self::Integer(b)) => Self::Integer(a >> distance(b)),
            (BinaryOp::Add, Self::Float(a), Self::Float(b)) => Self::Float(a + b),
            (BinaryOp::Sub, Self::Float(a), Self::Float(b)) => Self::Float(a - b),
            (BinaryOp::Mul, Self::Float(a), Self::Float(b)) => Self::Float(a * b),
            (BinaryOp::Rem, Self::Float(a), Self::Float(b)) => Self::Float(a % b),
            // (Rust's let a NaN lose, too.)
            (BinaryOp::Min, Self::Float(a), Self::Float(b)) => Self::Float(a.min(b)),
            (BinaryOp::Max, Self::Float(a), Self::Float(b)) => Self::Float(a.max(b)),
            _ => unreachable!("{op:?} of {self:?} and {other:?} is not generated"),
        }
    }

    fn compare(self, op: CompareOp, other: Self) -> Self {
        let result = match op {
            CompareOp::Eq => self == other,
            CompareOp::Ne => self != other,
            CompareOp::Lt => self < other,
            CompareOp::Le => self <= other,
            CompareOp::Gt => self > other,
            CompareOp::Ge => self >= other,
        };
        Self::Integer(result as i128)
    }

    fn cast(self, to: Scalar) -> Self {
        let end = 1i128 << (to.size() * 8);
        match self {
            Self::Float(value) if to.is_float() => Self::rounded(to, value),
            Self::Float(value) if to.is_signed() => Self::Integer((value as i128).clamp(-end / 2, end / 2 - 1)),
            Self::Float(value) => Self::Integer((value as i128).clamp(0, end - 1)),
            // (What `f32` has to round is too large for a half anyway.)
            Self::Integer(value) if to.is_float() => Self::rounded(to, value as f32),
            Self::Integer(value) => Self::wrapped(to, value),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Place {
    /// All of the input of the type.
    Input,
    /// The elements of the output of the type that belong to the invocation alone.
    Output,
    /// A variable or an array of the invocation.
    Local(usize),
}

/// What gives a value, of the values before.
#[derive(Clone, Copy, Debug)]
enum Function {
    Constant(Value),
    /// One of [`Lane::positions`].
    Position(usize),
    /// The element at an index, after a remainder.
    Read(Place, u32),
    Unary(UnaryOp),
    Binary(BinaryOp),
    Compare(CompareOp),
    Select,
    Cast,
    Bitcast,
    /// Everyone writes a value to a shared array, waits, and reads the element at an index.
    Exchange,
    /// Of all lanes of the subgroup.
    Reduce(BinaryOp),
    /// Of a value and a lane.
    Shuffle,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Exit {
    Break,
    Continue,
    Return,
}

/// Values have numbers, of the type `usize`.
#[derive(Clone, Debug)]
enum Step {
    Let(usize, Function, Vec<usize>),
    /// To the element at an index, after a remainder, a value.
    Write(Place, u32, usize, usize),
    If(usize, Vec<Step>, Vec<Step>),
    /// The same with a condition that all of a workgroup agree on, and steps that they do together.
    Choose(usize, Vec<Step>, Vec<Step>),
    /// Counts to a limit from four below it, or to a value before. Without one, the workgroup
    /// goes through the loop together.
    For(usize, i128, Option<usize>, Vec<Step>),
    /// The steps before the condition, and that.
    While(Vec<Step>, usize, Vec<Step>),
    Leave(Exit),
}

#[derive(Debug, Default)]
struct Program {
    workgroup: [u32; 3],
    groups: [u32; 3],
    /// Invocations that are asked for: the last workgroups may be incomplete.
    size: [u32; 3],
    is_collective: bool,
    inputs: Vec<Vec<Value>>,
    /// Elements of each output that the kernel may write to, which can be too few.
    output: u32,
    values: Vec<Scalar>,
    /// Two arrays, a variable for each type, and those that count.
    locals: Vec<Local>,
    steps: Vec<Step>,
}

impl Program {
    /// The types of the inputs and outputs, integers first. (`f64` is not on every device.)
    const TYPES: [Scalar; 10] = {
        use Scalar::*;
        [I8, U8, I16, U16, I32, U32, I64, U64, F16, F32]
    };
    /// Elements of an output that belong to one invocation.
    const OWN: u32 = 8;

    fn buffer(scalar: Scalar) -> usize {
        Self::TYPES.iter().position(|other| *other == scalar).unwrap()
    }

    fn invocations(&self) -> u32 {
        self.workgroup.iter().product()
    }

    /// Lanes that every subgroup has. The last one of a workgroup can have fewer than the others.
    fn existing(&self, lanes: u32) -> u32 {
        (self.invocations() - 1) % lanes + 1
    }
}

struct Generator {
    /// The state of xorshift64*.
    random: u64,
    program: Program,
    /// The values that can be used here.
    visible: Vec<usize>,
    /// Steps that may still be made.
    left: u32,
}

impl Generator {
    /// GPUs only get whole subgroups: `docs/kernels.md` asks for them, and Metal's compiler can
    /// take very long for what is done about missing lanes (`.docs/testing.md`).
    fn program(seed: u64, is_collective: bool, is_processor: bool) -> Program {
        const WHOLE: [[u32; 3]; 4] = [[64, 1, 1], [8, 8, 1], [16, 2, 2], [32, 4, 1]];
        const ANY: [[u32; 3]; 6] = [[64, 1, 1], [1, 1, 1], [13, 1, 1], [40, 1, 1], [4, 2, 3], [1, 1, 9]];
        let random = (seed + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut own = Self { random, program: Program::default(), visible: Vec::new(), left: 0 };
        let workgroup = if is_collective && !is_processor { own.pick(&WHOLE) } else { own.pick(&ANY) };
        let groups = own.pick(&[[1, 1, 1], [3, 1, 1], [2, 2, 1], [1, 2, 2]]);
        let missing = workgroup.map(|length| if is_collective { 0 } else { own.below(length) });
        let size = std::array::from_fn(|axis| workgroup[axis] * groups[axis] - missing[axis]);
        let input = 1 + own.below(200);
        let inputs = Program::TYPES.map(|scalar| (0..input).map(|_| own.value(scalar)).collect()).to_vec();
        let elements = workgroup.iter().chain(&groups).product::<u32>() * Program::OWN;
        let output = elements - own.below(elements.min(Memory::MARGIN as u32));
        let mut locals: Vec<_> =
            (0..2).map(|_| Local { scalar: own.scalar(), length: Some(1 + own.below(9)) }).collect();
        locals.extend(Program::TYPES.map(|scalar| Local { scalar, length: None }));
        locals.push(Local { scalar: Scalar::Bool, length: None });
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
        self.random ^= self.random >> 12;
        self.random ^= self.random << 25;
        self.random ^= self.random >> 27;
        ((self.random.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) % end as u64) as u32
    }

    fn pick<T: Copy>(&mut self, list: &[T]) -> T {
        list[self.below(list.len() as u32) as usize]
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
                self.program.locals.push(Local { scalar: Scalar::U32, length: None });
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

    /// The block of a branch or loop, which the invocation may leave at the end.
    fn inner(&mut self, depth: u32, in_loop: bool) -> Vec<Step> {
        let count = 1 + self.below(12);
        let mut steps = self.block(count, depth - 1, in_loop, false);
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

/// An invocation of the reference.
struct Lane {
    /// The number in the dispatch, that in the workgroup, and per axis the place in the workgroup
    /// and that of the workgroup.
    positions: [u32; 8],
    values: Vec<Value>,
    locals: Vec<Vec<Value>>,
}

struct Reference<'a> {
    program: &'a Program,
    lanes: u32,
    outputs: Vec<Vec<Value>>,
}

impl<'a> Reference<'a> {
    fn outputs(program: &'a Program, lanes: u32) -> Vec<Vec<Value>> {
        let mut own = Self { program, lanes, outputs: Memory::zeros(program.output) };
        for group in 0..program.groups.iter().product() {
            let lanes = (0..program.invocations()).filter_map(|index| Self::lane(program, group, index));
            let mut lanes: Vec<_> = lanes.collect();
            if program.is_collective {
                own.together(&program.steps, &mut lanes);
            } else {
                lanes.iter_mut().for_each(|lane| _ = own.block(&program.steps, lane));
            }
        }
        own.outputs
    }

    /// An invocation at its start, if it was asked for.
    fn lane(program: &Program, group: u32, index: u32) -> Option<Lane> {
        let along = |number: u32, [x, y, _]: [u32; 3]| [number % x, number / x % y, number / x / y];
        let ([x, y, z], [u, v, w]) = (along(index, program.workgroup), along(group, program.groups));
        let is_inside = |axis: usize| [u, v, w][axis] * program.workgroup[axis] + [x, y, z][axis] < program.size[axis];
        let zeros = |local: &Local| vec![Value::from_bits(local.scalar, 0); local.length.unwrap_or(1) as usize];
        (0..3).all(is_inside).then(|| Lane {
            positions: [group * program.invocations() + index, index, x, y, z, u, v, w],
            values: vec![Value::Integer(0); program.values.len()],
            locals: program.locals.iter().map(zeros).collect(),
        })
    }

    /// Does one step after the other with the whole workgroup.
    fn together(&mut self, steps: &[Step], lanes: &mut [Lane]) {
        for step in steps {
            match step {
                Step::Let(value, function @ (Function::Exchange | Function::Reduce(_) | Function::Shuffle), parts) => {
                    self.share(*value, *function, parts, lanes);
                }
                Step::For(counter, limit, None, body) => {
                    for count in limit - 4..*limit {
                        lanes.iter_mut().for_each(|lane| lane.values[*counter] = Value::Integer(count));
                        self.together(body, lanes);
                    }
                }
                Step::Choose(condition, then, otherwise) => {
                    let is_true = lanes[0].values[*condition].integer() == 1;
                    self.together(if is_true { then } else { otherwise }, lanes);
                }
                _ => lanes.iter_mut().for_each(|lane| _ = self.step(step, lane)),
            }
        }
    }

    fn share(&self, value: usize, function: Function, parts: &[usize], lanes: &mut [Lane]) {
        let (scalar, size) = (self.program.values[value], self.lanes as usize);
        let existing = self.program.existing(self.lanes) as usize;
        let all: Vec<_> = lanes.iter().map(|lane| lane.values[parts[0]]).collect();
        for (number, lane) in lanes.iter_mut().enumerate() {
            let subgroup = all.chunks(size).nth(number / size).unwrap();
            let index = lane.values[parts[1]].integer() as usize;
            let result = match function {
                Function::Reduce(op) => subgroup.iter().copied().reduce(|a, b| a.binary(op, b, scalar)).unwrap(),
                Function::Shuffle => subgroup[index % existing],
                _ => all[index.min(all.len() - 1)],
            };
            lane.values[value] = result.settled(scalar);
        }
    }

    /// Does steps until one of them leaves the block.
    fn block(&mut self, steps: &[Step], lane: &mut Lane) -> Option<Exit> {
        steps.iter().find_map(|step| self.step(step, lane))
    }

    fn step(&mut self, step: &Step, lane: &mut Lane) -> Option<Exit> {
        match step {
            Step::Let(value, function, parts) => {
                lane.values[*value] = self.apply(self.program.values[*value], *function, parts, lane);
            }
            Step::Write(place, end, index, value) => {
                let scalar = self.program.values[*value];
                let elements = match place {
                    Place::Local(local) => &mut lane.locals[*local],
                    _ => &mut self.outputs[Program::buffer(scalar)],
                };
                let index = Self::index(*place, *end, lane.values[*index], lane.positions[0], elements.len());
                if let Some(element) = elements.get_mut(index) {
                    *element = lane.values[*value].settled(scalar);
                }
            }
            Step::If(condition, then, otherwise) => {
                let is_true = lane.values[*condition].integer() == 1;
                return self.block(if is_true { then } else { otherwise }, lane);
            }
            Step::For(counter, limit, end, body) => {
                let end = end.map_or(*limit, |end| lane.values[end].integer().min(*limit));
                for count in limit - 4..end {
                    lane.values[*counter] = Value::Integer(count);
                    if let Some(exit @ (Exit::Break | Exit::Return)) = self.block(body, lane) {
                        return Some(exit).filter(|exit| *exit == Exit::Return);
                    }
                }
            }
            Step::While(head, condition, body) => {
                while self.block(head, lane).is_none() && lane.values[*condition].integer() == 1 {
                    if let Some(exit @ (Exit::Break | Exit::Return)) = self.block(body, lane) {
                        return Some(exit).filter(|exit| *exit == Exit::Return);
                    }
                }
            }
            Step::Choose(..) => unreachable!("workgroups do this together"),
            Step::Leave(exit) => return Some(*exit),
        }
        None
    }

    /// Which of so many elements an index means. Arrays hold it to the last one.
    fn index(place: Place, end: u32, index: Value, number: u32, length: usize) -> usize {
        let index = index.integer() as usize % end as usize;
        match place {
            Place::Input => index,
            Place::Output => (number * Program::OWN) as usize + index,
            Place::Local(_) => index.min(length - 1),
        }
    }

    fn apply(&self, scalar: Scalar, function: Function, parts: &[usize], lane: &Lane) -> Value {
        let value = |part: usize| lane.values[parts[part]];
        let result = match function {
            Function::Constant(value) => return value,
            Function::Position(number) => Value::Integer(lane.positions[number] as i128),
            Function::Read(place, end) => {
                let elements = match place {
                    Place::Input => &self.program.inputs[Program::buffer(scalar)],
                    Place::Output => &self.outputs[Program::buffer(scalar)],
                    Place::Local(local) => &lane.locals[local],
                };
                let index = Self::index(place, end, value(0), lane.positions[0], elements.len());
                return elements.get(index).copied().unwrap_or(Value::from_bits(scalar, 0));
            }
            Function::Unary(op) => value(0).unary(op, scalar),
            Function::Binary(op) => value(0).binary(op, value(1), scalar),
            Function::Compare(op) => value(0).compare(op, value(1)),
            Function::Select => value(if value(0).integer() == 1 { 1 } else { 2 }),
            Function::Cast => value(0).cast(scalar),
            Function::Bitcast => {
                let from = self.program.values[parts[0]];
                Value::from_bits(scalar, value(0).settled(from).bits(from))
            }
            _ => unreachable!("{function:?} is done together"),
        };
        result.settled(scalar)
    }
}

/// Describes a program to the builder of the current thread.
struct Writer<'a> {
    program: &'a Program,
    positions: [ValueID; 8],
    values: Vec<ValueID>,
    locals: Vec<LocalID>,
    input: Root,
    output: Root,
}

impl<'a> Writer<'a> {
    fn write(program: &'a Program) {
        let ([x, y, z], index) = (kernel::Local::id().0, kernel::Local::index());
        let ([u, v, w], [columns, rows, _]) = (Group::id().0, Group::count().0);
        let number = ((w * rows + v) * columns + u) * program.invocations() + index;
        let mut own = Self::with(|b| Self {
            program,
            positions: [number, index, x, y, z, u, v, w].map(Expr::id),
            values: vec![ValueID(u32::MAX); program.values.len()],
            locals: program.locals.iter().map(|local| b.local(local.scalar, local.length)).collect(),
            input: b.buffer_parameter(8, 8, Access::Read).0,
            output: b.buffer_parameter(8, 8, Access::ReadWrite).0,
        });
        for (id, local) in own.locals.iter().zip(&program.locals) {
            // (Variables are zero, but not arrays.)
            for index in 0..local.length.unwrap_or(0) {
                let value = Self::constant(local.scalar, Value::from_bits(local.scalar, 0));
                Self::push(Statement::StoreLocal { id: *id, index: Some(Self::number(index)), value });
            }
        }
        program.steps.iter().for_each(|step| own.step(step));
    }

    fn with<R>(f: impl FnOnce(&mut Builder) -> R) -> R {
        // SAFETY: every address has its bound, and indices of arrays are held to the last element.
        unsafe { Builder::access(f) }
    }

    fn push(statement: Statement) {
        Self::with(|b| b.push(statement));
    }

    fn constant(scalar: Scalar, value: Value) -> ValueID {
        Self::with(|b| b.constant(Constant { scalar, bits: value.bits(scalar) }))
    }

    fn number(value: u32) -> ValueID {
        Self::constant(Scalar::U32, Value::Integer(value as i128))
    }

    fn binary(op: BinaryOp, x: ValueID, y: ValueID) -> ValueID {
        Self::with(|b| b.binary(op, x, y))
    }

    /// What [`Value::settled`] is on the host.
    fn settled(scalar: Scalar, value: ValueID) -> ValueID {
        if !scalar.is_float() {
            return value;
        }
        let [smallest, zero] = [Value::smallest(scalar), Value::Float(0.0)].map(|v| Self::constant(scalar, v));
        Self::with(|b| {
            // Where halves are computed as `f32`, this is what rounds them.
            let bits = b.bitcast(value, if scalar == Scalar::F16 { Scalar::U16 } else { Scalar::U32 });
            let value = b.bitcast(bits, scalar);
            let size = b.unary(UnaryOp::Abs, value);
            let is_kept = b.compare(CompareOp::Ge, size, smallest);
            b.select(is_kept, value, zero)
        })
    }

    fn block(&mut self, steps: &[Step]) -> Vec<Statement> {
        Self::with(Builder::open);
        steps.iter().for_each(|step| self.step(step));
        Self::with(Builder::close)
    }

    fn step(&mut self, step: &Step) {
        match step {
            Step::Let(value, function, parts) => {
                let scalar = self.program.values[*value];
                let result = self.apply(scalar, *function, parts);
                let is_new = !matches!(function, Function::Constant(_) | Function::Read(..));
                self.values[*value] = if is_new { Self::settled(scalar, result) } else { result };
            }
            Step::Write(place, end, index, value) => {
                let scalar = self.program.values[*value];
                let value = Self::settled(scalar, self.values[*value]);
                Self::push(match place {
                    Place::Local(local) => {
                        let index = self.index(*local, *end, *index);
                        Statement::StoreLocal { id: self.locals[*local], index, value }
                    }
                    _ => Statement::Store { address: self.address(*place, *end, *index, scalar), value },
                });
            }
            Step::If(condition, then, otherwise) | Step::Choose(condition, then, otherwise) => {
                let (then, otherwise) = (self.block(then), self.block(otherwise));
                Self::push(Statement::If { condition: self.values[*condition], then, otherwise });
            }
            Step::For(counter, limit, end, body) => {
                let scalar = self.program.values[*counter];
                let [start, limit] = [limit - 4, *limit].map(|bound| Self::constant(scalar, Value::Integer(bound)));
                let end = end.map_or(limit, |end| Self::binary(BinaryOp::Min, self.values[end], limit));
                let index = Self::with(|b| b.new_value(scalar));
                self.values[*counter] = index;
                Self::push(Statement::For { index, start, end, body: self.block(body) });
            }
            Step::While(head, condition, body) => {
                let (head, body) = (self.block(head), self.block(body));
                Self::push(Statement::While { head, condition: self.values[*condition], body });
            }
            Step::Leave(Exit::Break) => Self::push(Statement::Break),
            Step::Leave(Exit::Continue) => Self::push(Statement::Continue),
            Step::Leave(Exit::Return) => Self::push(Statement::Return),
        }
    }

    fn apply(&self, scalar: Scalar, function: Function, parts: &[usize]) -> ValueID {
        let value = |part: usize| self.values[parts[part]];
        let emit = |op| Self::with(|b| b.emit(scalar, op));
        match function {
            Function::Constant(value) => Self::constant(scalar, value),
            Function::Position(number) => self.positions[number],
            Function::Read(Place::Local(local), end) => {
                emit(Op::LoadLocal { id: self.locals[local], index: self.index(local, end, parts[0]) })
            }
            Function::Read(place, end) => emit(Op::Load(self.address(place, end, parts[0], scalar))),
            Function::Unary(op) => Self::with(|b| b.unary(op, value(0))),
            // Not every target has the remainder of floats: the kernel language makes it of other operations.
            Function::Binary(BinaryOp::Rem) if scalar == Scalar::F16 => Self::remainder::<f16>(value(0), value(1)),
            Function::Binary(BinaryOp::Rem) if scalar == Scalar::F32 => Self::remainder::<f32>(value(0), value(1)),
            Function::Binary(op) => Self::binary(op, value(0), value(1)),
            Function::Compare(op) => Self::with(|b| b.compare(op, value(0), value(1))),
            Function::Select => Self::with(|b| b.select(value(0), value(1), value(2))),
            Function::Cast => Self::with(|b| b.cast(value(0), scalar)),
            Function::Bitcast => {
                let from = Self::settled(self.program.values[parts[0]], value(0));
                Self::with(|b| b.bitcast(from, scalar))
            }
            Function::Exchange => {
                let length = self.program.invocations();
                let id = Self::with(|b| b.shared(scalar, length));
                Self::push(Statement::StoreShared { id, index: self.positions[1], value: value(0) });
                Self::push(Statement::Barrier);
                let index = Self::binary(BinaryOp::Min, value(1), Self::number(length - 1));
                let result = emit(Op::LoadShared { id, index });
                // (In a loop everyone writes again.)
                Self::push(Statement::Barrier);
                result
            }
            Function::Reduce(op) if scalar == Scalar::I32 => Self::reduce::<i32>(op, value(0)),
            Function::Reduce(op) => Self::reduce::<u32>(op, value(0)),
            Function::Shuffle => {
                let existing = Self::number(self.program.existing(Subgroup::size()));
                let lane = Self::binary(BinaryOp::Rem, value(1), existing);
                Self::with(|b| b.shuffle(value(0), lane))
            }
        }
    }

    fn remainder<T: Number>(x: ValueID, y: ValueID) -> ValueID {
        (Expr::<T>::new(x) % Expr::<T>::new(y)).id()
    }

    fn reduce<T: Integer>(op: BinaryOp, value: ValueID) -> ValueID {
        let value = Expr::<T>::new(value);
        let result = match op {
            BinaryOp::Add => Subgroup::add(value),
            BinaryOp::Min => Subgroup::min(value),
            _ => Subgroup::max(value),
        };
        result.id()
    }

    /// The index of an element of an array. Variables have none.
    fn index(&self, local: usize, end: u32, index: usize) -> Option<ValueID> {
        let last = Self::number(self.program.locals[local].length? - 1);
        let index = Self::binary(BinaryOp::Rem, self.values[index], Self::number(end));
        Some(Self::binary(BinaryOp::Min, index, last))
    }

    fn address(&self, place: Place, end: u32, index: usize, scalar: Scalar) -> Address {
        let index = Self::binary(BinaryOp::Rem, self.values[index], Self::number(end));
        let (root, length, index) = if let Place::Output = place {
            let first = Self::binary(BinaryOp::Mul, self.positions[0], Self::number(Program::OWN));
            (self.output, self.program.output, Self::binary(BinaryOp::Add, first, index))
        } else {
            (self.input, self.program.inputs[0].len() as u32, index)
        };
        let (offset, bound) = (Memory::offset(length as usize, scalar) as u32, Some(Self::number(length)));
        Address { root, base: None, index, stride: scalar.size(), offset, bound }
    }
}

/// How a list of values for each type lies in one buffer, with bytes around each that nobody may touch.
struct Memory;

impl Memory {
    /// Bytes before and behind the elements of a type, and what they are.
    const MARGIN: usize = 2048;
    const GUARD: u8 = 0x5A;

    fn zeros(length: u32) -> Vec<Vec<Value>> {
        Program::TYPES.map(|scalar| vec![Value::from_bits(scalar, 0); length as usize]).to_vec()
    }

    /// Bytes from the start of the buffer to the elements of the type.
    fn offset(length: usize, scalar: Scalar) -> usize {
        Program::buffer(scalar) * (length * 8 + 2 * Self::MARGIN) + Self::MARGIN
    }

    fn words(lists: &[Vec<Value>]) -> Vec<u64> {
        let length = lists[0].len();
        let guard = u64::from_ne_bytes([Self::GUARD; 8]);
        let mut words = vec![guard; lists.len() * (length + 2 * Self::MARGIN / 8)];
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
        for (scalar, values) in Program::TYPES.into_iter().zip(lists) {
            let size = scalar.size() as usize;
            for (element, value) in bytes[Self::offset(length, scalar)..].chunks_mut(size).zip(values) {
                element.copy_from_slice(&value.bits(scalar).to_le_bytes()[..size]);
                if cfg!(target_endian = "big") {
                    element.reverse();
                }
            }
        }
        words
    }

    /// The first thing that is not as expected, if there is one.
    fn difference(found: &[u64], lists: &[Vec<Value>]) -> Option<String> {
        let (length, expected) = (lists[0].len(), Self::words(lists));
        let [found, expected] = [found, &expected].map(bytemuck::cast_slice::<u64, u8>);
        let at = found.iter().zip(expected).position(|(a, b)| a != b)?;
        let scalar = Program::TYPES[at / (found.len() / Program::TYPES.len())];
        let size = scalar.size() as usize;
        let start = at / size * size;
        // (Before the first or behind the last element it is a guard.)
        let element = (start as isize - Self::offset(length, scalar) as isize) / size as isize;
        let [found, expected] = [found, expected].map(|bytes| &bytes[start..start + size]);
        Some(format!("element {element} of {length} of {scalar:?} has the bytes {found:x?}, not {expected:x?}"))
    }
}

struct Trial;

impl Trial {
    fn run(device: &Device, seed: u64, is_collective: bool) {
        let info = device.info();
        let is_processor = info.backend == BackendKind::CPU;
        let program = Arc::new(Generator::program(seed, is_collective, is_processor));
        let input = device.buffer_from(&Memory::words(&program.inputs)).unwrap();
        let output = device.buffer_from(&Memory::words(&Memory::zeros(program.output))).unwrap();

        let mut invocation = Invocation::new(Stage::Compute, "random", "tests/random.rs");
        invocation.workgroup(program.workgroup);
        invocation.constant(&(seed, is_collective, is_processor));
        invocation.buffer(&input, Access::Read);
        invocation.buffer(&output, Access::ReadWrite);
        let described = program.clone();
        invocation.body(move || Writer::write(&described));
        let name = format!("seed {seed} on {} with {} lanes", info.name, info.subgroup_size);
        device.run(invocation, program.size).unwrap_or_else(|error| panic!("{name}: {error}"));

        let outputs = Reference::outputs(&program, info.subgroup_size);
        for (buffer, expected) in [(&output, &outputs), (&input, &program.inputs)] {
            if let Some(difference) = Memory::difference(&buffer.read().unwrap(), expected) {
                panic!("{name}: {difference}");
            }
        }
    }

    fn run_all(is_collective: bool) {
        // Kernels that become a part of the tests take much longer to compile.
        let is_ahead = cfg!(mibri_precompiled) || std::env::var_os("MIBRI_TEST_RECORD").is_some();
        Devices::each(|device| {
            let is_fast = device.info().backend == BackendKind::CPU && !is_ahead;
            (0..if is_fast { 200 } else { 20 }).for_each(|seed| Self::run(device, seed, is_collective));
        });
    }
}

#[test]
fn invocations_work_alone() {
    Trial::run_all(false);
}

#[test]
fn workgroups_work_together() {
    Trial::run_all(true);
}
