//! Kernels as data: what every engine and backend starts from.
//!
//! A [`Kernel`] is a tree of statements over scalar values that are assigned once.
//! [`Builder`] records one, [`Validator`] checks it, and [`Arithmetic`] says what
//! its operations mean.

mod arithmetic;
mod builder;
mod checks;
mod digest;
mod loops;
mod rows;
mod tidy;
mod validator;

pub use arithmetic::Arithmetic;
pub use builder::{Branch, Builder, Repeat};
pub use checks::Checks;
pub use digest::{Digest, Fingerprint};
pub use loops::Loops;
pub use rows::Rows;
pub use tidy::Tidy;
pub use validator::Validator;

/// The type of a value.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Scalar {
    Bool,
    U8,
    U16,
    U32,
    U64,
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
}

impl Scalar {
    pub const ALL: [Self; 11] = [
        Self::Bool,
        Self::U8,
        Self::U16,
        Self::U32,
        Self::U64,
        Self::I8,
        Self::I16,
        Self::I32,
        Self::I64,
        Self::F32,
        Self::F64,
    ];

    /// The size in memory.
    pub const fn bytes(self) -> u32 {
        match self {
            Self::Bool | Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    /// The number of bits that carry the value.
    pub const fn bits(self) -> u32 {
        match self {
            Self::Bool => 1,
            _ => self.bytes() * 8,
        }
    }

    /// The bits of a `u64` that a value of this type uses.
    pub const fn mask(self) -> u64 {
        u64::MAX >> (64 - self.bits())
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    pub const fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    pub const fn is_integer(self) -> bool {
        !self.is_float() && !matches!(self, Self::Bool)
    }

    /// The name of the type in Rust.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    /// The unsigned integer of the same size.
    pub const fn unsigned(self) -> Self {
        match self.bytes() {
            1 => Self::U8,
            2 => Self::U16,
            4 => Self::U32,
            _ => Self::U64,
        }
    }
}

/// A value of a kernel: the number of the operation that computes it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Value(pub u32);

impl Value {
    /// What code that can never run computes.
    pub const NONE: Self = Self(u32::MAX);

    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// A variable of a kernel, which holds one scalar.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Local(pub u32);

/// An array of a kernel, which each invocation has for itself.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Array(pub u32);

/// A direction of the grid of invocations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Axis {
    X,
    Y,
    Z,
}

/// An end of the row that one call of a kernel in [`Shape::Row`] works through.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Bound {
    Start,
    End,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum UnaryOp {
    /// Of integers (wrapping) and floats.
    Neg,
    /// Of the bits of integers, and of `bool`.
    Not,
    /// Of signed integers (wrapping) and floats.
    Abs,
    Sqrt,
    Floor,
    Ceil,
    Trunc,
    /// To the nearest integer, and to the even one of two that are as near.
    RoundEven,
    /// Of integers; the result has the type of the operand.
    CountOnes,
    LeadingZeros,
    TrailingZeros,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    /// Integers give zero for a divisor of zero.
    Div,
    /// Of integers; zero for a divisor of zero.
    Rem,
    And,
    Or,
    Xor,
    /// The distance counts modulo the width.
    Shl,
    Shr,
    /// Of floats: the second operand if it is the lesser one (for `Max`: the
    /// greater one) or if the first is a NaN, else the first. So a NaN loses
    /// against a number, and of two equal numbers, as zeros of both signs, the
    /// first comes out.
    Min,
    Max,
    Eq,
    Ne,
    Lt,
    Le,
}

impl BinaryOp {
    /// Whether the result is a `bool`.
    pub const fn is_comparison(self) -> bool {
        matches!(self, Self::Eq | Self::Ne | Self::Lt | Self::Le)
    }
}

/// What an atomic operation puts in the place of the old value.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AtomicOp {
    Add,
    And,
    Or,
    Xor,
    Min,
    Max,
    Exchange,
}

/// A scalar in a buffer: at `offset` in the element `index`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Access {
    /// The number of the parameter.
    pub buffer: u32,
    /// A `u32`.
    pub index: Value,
    /// Added to the index, in elements. The sum does not wrap: it is only set
    /// where the element was shown to be inside ([`Loops`]), so that engines see
    /// which elements are neighbours.
    pub displacement: i32,
    /// In bytes, from the start of the element.
    pub offset: u32,
    /// Whether an index outside of the buffer is harmless: loads give zero then,
    /// and stores do nothing. Engines only get accesses that are not checked
    /// ([`Checks`]).
    pub checked: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Operation {
    /// The bits of a value, in the low end.
    Constant(Scalar, u64),
    /// The argument of a parameter that is a value.
    Parameter(u32),
    /// The number of elements of a buffer, a `u32`.
    Length(u32),
    /// The position of the invocation, a `u32`. Not in [`Shape::Row`] for `Axis::X`.
    Id(Axis),
    /// The number of invocations, a `u32`.
    Size(Axis),
    /// An end of the row, a `u32`. In [`Shape::Row`] only.
    Bound(Bound),
    Unary(UnaryOp, Value),
    Binary(BinaryOp, Value, Value),
    /// The second value if the first is true, else the third.
    Select(Value, Value, Value),
    /// As Rust's `as`: floats saturate on their way to integers, and NaN gives zero.
    Cast(Value, Scalar),
    /// The same bits as another type of the same size.
    Bitcast(Value, Scalar),
    /// `volatile` loads are read exactly once: what is decided by their value has to
    /// hold for the value that is used.
    Load {
        access: Access,
        scalar: Scalar,
        volatile: bool,
    },
    LoadLocal(Local),
    LoadElement {
        array: Array,
        index: Value,
        checked: bool,
    },
    /// Gives the old value. Integers of 32 and 64 bits.
    Atomic {
        op: AtomicOp,
        access: Access,
        value: Value,
    },
    /// Stores `new` if the bits are those of `expected`, and gives the old value.
    /// Any type of 32 or 64 bits.
    CompareExchange {
        access: Access,
        expected: Value,
        new: Value,
    },
}

impl Operation {
    /// Calls `visit` with each value that the operation uses.
    pub fn operands(&self, mut visit: impl FnMut(Value)) {
        let mut copy = *self;
        copy.operands_mut(|value| visit(*value));
    }

    /// Calls `visit` with each value that the operation uses, to change it.
    pub fn operands_mut(&mut self, mut visit: impl FnMut(&mut Value)) {
        match self {
            Self::Constant(..)
            | Self::Parameter(_)
            | Self::Length(_)
            | Self::Id(_)
            | Self::Size(_)
            | Self::Bound(_) => {}
            Self::LoadLocal(_) => {}
            Self::Unary(_, a) | Self::Cast(a, _) | Self::Bitcast(a, _) => visit(a),
            Self::Binary(_, a, b) => {
                visit(a);
                visit(b);
            }
            Self::Select(a, b, c) => {
                visit(a);
                visit(b);
                visit(c);
            }
            Self::Load { access, .. } => visit(&mut access.index),
            Self::LoadElement { index, .. } => visit(index),
            Self::Atomic { access, value, .. } => {
                visit(&mut access.index);
                visit(value);
            }
            Self::CompareExchange { access, expected, new } => {
                visit(&mut access.index);
                visit(expected);
                visit(new);
            }
        }
    }

    /// Whether computing it again, or not at all, changes nothing.
    pub const fn is_pure(&self) -> bool {
        !matches!(
            self,
            Self::Load { .. }
                | Self::LoadLocal(_)
                | Self::LoadElement { .. }
                | Self::Atomic { .. }
                | Self::CompareExchange { .. }
        )
    }
}

#[derive(Clone, PartialEq, Debug)]
pub enum Statement {
    Compute(Value, Operation),
    StoreLocal(Local, Value),
    StoreElement {
        array: Array,
        index: Value,
        value: Value,
        checked: bool,
    },
    Store {
        access: Access,
        value: Value,
    },
    If(Value, Block, Block),
    /// Runs until a `Break`.
    Loop(Block),
    /// `counter` goes from `start` to below `end`, in steps of one. All three have
    /// the same integer type.
    For {
        counter: Value,
        start: Value,
        end: Value,
        body: Block,
    },
    Break,
    Continue,
    /// Ends the invocation.
    Return,
}

impl Statement {
    /// Calls `visit` with each value that the statement itself uses, to change it.
    /// The statements inside of it are not looked at.
    pub fn operands_mut(&mut self, mut visit: impl FnMut(&mut Value)) {
        match self {
            Self::Compute(_, operation) => operation.operands_mut(visit),
            Self::StoreLocal(_, value) => visit(value),
            Self::StoreElement { index, value, .. } => {
                visit(index);
                visit(value);
            }
            Self::Store { access, value } => {
                visit(&mut access.index);
                visit(value);
            }
            Self::If(condition, ..) => visit(condition),
            Self::For { start, end, .. } => {
                visit(start);
                visit(end);
            }
            Self::Loop(_) | Self::Break | Self::Continue | Self::Return => {}
        }
    }

    /// Calls `visit` with each value that the statement itself uses.
    pub fn operands(&self, mut visit: impl FnMut(Value)) {
        match self {
            Self::Compute(_, operation) => operation.operands(visit),
            Self::StoreLocal(_, value) => visit(*value),
            Self::StoreElement { index, value, .. } => {
                visit(*index);
                visit(*value);
            }
            Self::Store { access, value } => {
                visit(access.index);
                visit(*value);
            }
            Self::If(condition, ..) => visit(*condition),
            Self::For { start, end, .. } => {
                visit(*start);
                visit(*end);
            }
            Self::Loop(_) | Self::Break | Self::Continue | Self::Return => {}
        }
    }

    /// The value that the statement defines.
    pub const fn defines(&self) -> Option<Value> {
        match self {
            Self::Compute(value, _) | Self::For { counter: value, .. } => Some(*value),
            _ => None,
        }
    }

    /// The blocks inside of the statement.
    pub fn blocks_mut(&mut self) -> impl Iterator<Item = &mut Block> {
        let (first, second) = match self {
            Self::If(_, then, otherwise) => (Some(then), Some(otherwise)),
            Self::Loop(body) | Self::For { body, .. } => (Some(body), None),
            _ => (None, None),
        };
        first.into_iter().chain(second)
    }

    /// The blocks inside of the statement.
    pub fn blocks(&self) -> impl Iterator<Item = &Block> {
        let (first, second) = match self {
            Self::If(_, then, otherwise) => (Some(then), Some(otherwise)),
            Self::Loop(body) | Self::For { body, .. } => (Some(body), None),
            _ => (None, None),
        };
        first.into_iter().chain(second)
    }
}

pub type Block = Vec<Statement>;

/// Ways through the statements of a block and of the blocks inside of it.
#[derive(Debug)]
pub struct Blocks;

impl Blocks {
    /// Calls `visit` with every statement, an outer one before those inside of it.
    pub fn each(block: &Block, visit: &mut impl FnMut(&Statement)) {
        for statement in block {
            visit(statement);
            for inner in statement.blocks() {
                Self::each(inner, visit);
            }
        }
    }

    /// Replaces every statement by what `edit` gives for it, the inner ones first.
    pub fn edit(block: &mut Block, edit: &mut impl FnMut(Statement) -> Option<Statement>) {
        for statement in block.iter_mut() {
            for inner in statement.blocks_mut() {
                Self::edit(inner, edit);
            }
        }
        *block = std::mem::take(block).into_iter().filter_map(&mut *edit).collect();
    }

    /// Puts `to` in the place of each value that `to` gives one for.
    pub fn substitute(block: &mut Block, to: &impl Fn(Value) -> Option<Value>) {
        Self::edit(block, &mut |mut statement| {
            statement.operands_mut(|value| *value = to(*value).unwrap_or(*value));
            Some(statement)
        });
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Parameter {
    Value(Scalar),
    /// `stride` is the size of an element in bytes.
    Buffer {
        stride: u32,
        writable: bool,
    },
}

/// What one call of a compiled kernel does.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Shape {
    /// One invocation. For devices that start invocations themselves.
    Invocation,
    /// The invocations from `Bound::Start` to below `Bound::End` along `Axis::X`,
    /// which the body goes through in loops. `Return` goes on with the next one.
    Row,
}

/// A kernel.
///
/// Its arguments come in a block of 64-bit slots: [`Kernel::HEADER`] slots with the
/// size of the grid and the position that the device counts from, then one slot for
/// each value and two (address, length) for each buffer.
#[derive(Clone, PartialEq, Debug)]
pub struct Kernel {
    pub shape: Shape,
    pub parameters: Vec<Parameter>,
    /// The type of each value.
    pub types: Vec<Scalar>,
    /// The type of each variable.
    pub locals: Vec<Scalar>,
    /// The type and length of each array.
    pub arrays: Vec<(Scalar, u32)>,
    pub body: Block,
    /// Whether something vouches for accesses that are not checked: `unsafe` code
    /// that was recorded, or the steps of [`Kernel::lower`]. The validator refuses
    /// such accesses without it.
    pub trusted: bool,
}

impl Kernel {
    /// The slots before the first parameter: the sizes along x and y in the two
    /// halves of the first, that along z in the second, and the position that
    /// counting starts from in the third and fourth in the same way.
    pub const HEADER: u32 = 4;

    /// The first slot of each parameter, and the number of slots in all.
    pub fn slots(&self) -> (Vec<u32>, u32) {
        let mut next = Self::HEADER;
        let slots = self.parameters.iter().map(|parameter| {
            let slot = next;
            next += match parameter {
                Parameter::Value(_) => 1,
                Parameter::Buffer { .. } => 2,
            };
            slot
        });
        (slots.collect(), next)
    }

    /// The most statements that an invocation runs, or `None` if a loop of its own
    /// decides that: the loops over a row of invocations are not such ones.
    pub fn steps(&self) -> Option<u64> {
        fn count(block: &Block) -> Option<u64> {
            block.iter().try_fold(0u64, |sum, statement| {
                let inside = match statement {
                    Statement::If(_, yes, no) => count(yes)?.max(count(no)?),
                    Statement::Loop(_) | Statement::For { .. } => return None,
                    _ => 0,
                };
                sum.checked_add(inside + 1)
            })
        }
        match self.shape {
            Shape::Invocation => count(&self.body),
            Shape::Row => self.body.iter().try_fold(0u64, |sum, statement| match statement {
                Statement::For { body, .. } => sum.checked_add(count(body)?),
                Statement::Loop(_) => None,
                Statement::If(_, yes, no) => sum.checked_add(count(yes)?.max(count(no)?)),
                _ => sum.checked_add(1),
            }),
        }
    }

    /// Brings a kernel that was recorded and checked into the form that the
    /// engines of a target take: in rows for processors, and with accesses that
    /// are not checked any more.
    pub fn lower(&mut self, target: &Target) {
        if target.shape == Shape::Row {
            Rows::lower(self);
        }
        if target.loops {
            Loops::split(self);
        }
        Checks::lower(self);
        // What the steps above left unused: indices that are named from another
        // one now, and lengths that nothing asks for.
        Tidy::run(self);
    }

    /// The type of what an operation gives.
    pub fn result(&self, operation: &Operation) -> Scalar {
        match *operation {
            Operation::Constant(scalar, _) | Operation::Cast(_, scalar) | Operation::Bitcast(_, scalar) => scalar,
            Operation::Load { scalar, .. } => scalar,
            Operation::Parameter(parameter) => match self.parameters.get(parameter as usize) {
                Some(Parameter::Value(scalar)) => *scalar,
                _ => Scalar::U32,
            },
            Operation::Length(_) | Operation::Id(_) | Operation::Size(_) | Operation::Bound(_) => Scalar::U32,
            Operation::Unary(_, a) => self.scalar(a),
            Operation::Binary(op, ..) if op.is_comparison() => Scalar::Bool,
            Operation::Binary(_, a, _) | Operation::Select(_, a, _) => self.scalar(a),
            Operation::LoadLocal(local) => self.locals.get(local.0 as usize).copied().unwrap_or(Scalar::U32),
            Operation::LoadElement { array, .. } => {
                self.arrays.get(array.0 as usize).map_or(Scalar::U32, |array| array.0)
            }
            Operation::Atomic { value, .. } => self.scalar(value),
            Operation::CompareExchange { new, .. } => self.scalar(new),
        }
    }

    /// The type of a value. (`bool` for [`Value::NONE`], which is never used.)
    pub fn scalar(&self, value: Value) -> Scalar {
        self.types.get(value.index()).copied().unwrap_or(Scalar::Bool)
    }

    /// A new value of a type.
    pub fn value(&mut self, scalar: Scalar) -> Value {
        self.types.push(scalar);
        Value(self.types.len() as u32 - 1)
    }
}

/// What a device can run.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Target {
    pub shape: Shape,
    pub float64: bool,
    /// Atomic operations on integers of 64 bits.
    pub atomic64: bool,
    /// The most buffers that a kernel can take.
    pub buffers: u32,
    /// The most bytes that the arrays of a kernel can take.
    pub arrays: u32,
    /// Whether loops are divided so that their middle needs no checks ([`Loops`]).
    pub loops: bool,
}

impl Target {
    /// What GPUs can run, with or without `f64` and atomic operations of 64 bits.
    /// Buffers are addresses among the arguments, so nothing sets a limit to them.
    pub const fn gpu(float64: bool, atomic64: bool) -> Self {
        Self { shape: Shape::Invocation, float64, atomic64, buffers: 1 << 16, arrays: 1 << 16, loops: false }
    }

    /// What processors can run.
    pub const fn processor() -> Self {
        Self {
            shape: Shape::Row,
            float64: true,
            atomic64: cfg!(target_has_atomic = "64"),
            buffers: 1 << 16,
            arrays: 1 << 16,
            loops: true,
        }
    }
}
