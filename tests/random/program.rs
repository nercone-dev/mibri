//! Programs, as they are generated.

use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) enum Place {
    /// All of the input of the type.
    Input,
    /// The elements of the output of the type that belong to the invocation alone.
    Output,
    /// A variable or an array of the invocation.
    Local(usize),
}

/// What gives a value, of the values before.
#[derive(Clone, Copy, Debug)]
pub(super) enum Function {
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
pub(super) enum Exit {
    Break,
    Continue,
    Return,
}

/// Values have numbers, of the type `usize`.
#[derive(Clone, Debug)]
pub(super) enum Step {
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
pub(super) struct Program {
    pub(super) workgroup: [u32; 3],
    pub(super) groups: [u32; 3],
    /// Invocations that are asked for: the last workgroups may be incomplete.
    pub(super) size: [u32; 3],
    pub(super) is_collective: bool,
    pub(super) inputs: Vec<Vec<Value>>,
    /// Elements of each output that the kernel may write to, which can be too few.
    pub(super) output: u32,
    pub(super) values: Vec<Scalar>,
    /// Two arrays, a variable for each type, and those that count.
    pub(super) locals: Vec<Local>,
    pub(super) steps: Vec<Step>,
}

impl Program {
    /// The types of the inputs and outputs, integers first. (`f64` is not on every device.)
    pub(super) const TYPES: [Scalar; 10] = {
        use Scalar::*;
        [I8, U8, I16, U16, I32, U32, I64, U64, F16, F32]
    };
    /// Elements of an output that belong to one invocation.
    pub(super) const OWN: u32 = 8;

    pub(super) fn buffer(scalar: Scalar) -> usize {
        Self::TYPES.iter().position(|other| *other == scalar).unwrap()
    }

    pub(super) fn invocations(&self) -> u32 {
        self.workgroup.iter().product()
    }

    /// Lanes that every subgroup has. The last one of a workgroup can have fewer than the others.
    pub(super) fn existing(&self, lanes: u32) -> u32 {
        (self.invocations() - 1) % lanes + 1
    }
}
