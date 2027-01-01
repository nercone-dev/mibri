//! Machine code for processors, made while the program runs.
//!
//! [`Code`] goes through a kernel twice. `Lives` finds from where to where each
//! value is needed, so that `Homes` can give it a register or a place on the
//! stack. `Translator` then writes the code with a `Machine`: the one part
//! that every kind of processor has for itself.

// Where no machine is written, nothing uses what the machines share.
#![cfg_attr(
    not(any(target_arch = "aarch64", target_arch = "arm", target_arch = "riscv32", target_arch = "riscv64", target_arch = "x86", target_arch = "x86_64")),
    allow(dead_code)
)]

#[cfg(target_arch = "arm")]
mod aarch32;
#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(any(target_arch = "arm", target_arch = "riscv32", target_arch = "riscv64", target_arch = "x86"))]
mod helper;
mod memory;
#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
mod riscv;
#[cfg(target_arch = "x86")]
mod x86_32;
#[cfg(target_arch = "x86_64")]
mod x86_64;

pub use memory::Memory;

use crate::compile::RowFunction;
use crate::error::{Error, Result};
use crate::ir::{
    Access, Arithmetic, Array, AtomicOp, Axis, BinaryOp, Block, Bound, Kernel, Local, Operation, Parameter, Scalar, Shape, Statement, UnaryOp, Validator, Value,
};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// The machine of this processor.
#[cfg(target_arch = "arm")]
type Native = aarch32::AArch32;
#[cfg(target_arch = "aarch64")]
type Native = aarch64::AArch64;
#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
type Native = riscv::RISCV<{ cfg!(target_arch = "riscv64") }>;
#[cfg(target_arch = "x86")]
type Native = x86_32::X86_32;
#[cfg(target_arch = "x86_64")]
type Native = x86_64::X86_64<{ cfg!(windows) }>;

/// A register of a machine, by its number among the registers of its kind:
/// those for integers, or those for floats.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Register(u8);

/// A place in the code that jumps go to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Label(u32);

/// A scalar in a buffer: at `base + index * stride + offset`, where elements have
/// `stride` bytes and the first one is at `base`.
#[derive(Clone, Copy, Debug)]
struct Place {
    base: Register,
    /// A `u32`.
    index: Register,
    stride: u32,
    /// In bytes, which may lead to an element before or after the one of the
    /// index. The whole sum is an address inside of the buffer.
    offset: i64,
}

/// Where a machine holds integers of 64 bits.
// (Each machine has one of the three.)
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
enum Wides {
    /// In registers for integers, which are as large.
    Integers,
    /// In registers for floats: those for integers have 32 bits.
    Floats,
    /// In two registers for integers of 32 bits that follow each other in number
    /// and in [`Machine::INTEGERS`], where the first one has an even place. The
    /// first has the low half, and its number stands for both.
    ///
    /// Values from the stack pass through the three pairs here. The second and the
    /// third may share registers with [`Machine::INTEGER_SCRATCH`] except for its
    /// first one: no step needs both.
    Pairs([Register; 3]),
}

/// What a function keeps on the stack.
#[derive(Clone, Debug)]
struct Frame {
    /// The registers that hold values. A machine saves those that the caller
    /// relies on.
    integers: Vec<Register>,
    floats: Vec<Register>,
    /// The places of 8 bytes for values without a register.
    slots: u32,
    /// Where each array starts, in bytes from the first one.
    arrays: Vec<u32>,
    /// The size of all arrays, a multiple of 16.
    array_bytes: u32,
}

/// Writes the machine code of one kind of processor: a method for each step that
/// [`Translator`] takes.
///
/// Integers and `bool` are in registers for integers, and floats in registers for
/// floats. What is above the bits of a small integer is for the machine to choose,
/// as every method is told the type. Where integers of 64 bits are, says
/// [`Machine::WIDES`]. What a method computes has to be what [`Arithmetic`]
/// gives. The register that a method writes (`to`) is never one that it reads.
///
/// The function that is written has the type [`RowFunction`]. It keeps the
/// arguments and the four inputs where its steps find them, and what it writes
/// between two methods may use every register that is not in
/// [`Machine::INTEGERS`], [`Machine::FLOATS`] or the scratch registers.
trait Machine: Sized {
    /// The registers that hold values, those first that cost the least.
    const INTEGERS: &'static [Register];
    const FLOATS: &'static [Register];
    /// The registers that values from the stack pass through.
    const INTEGER_SCRATCH: [Register; 4];
    const FLOAT_SCRATCH: [Register; 3];
    const WIDES: Wides;
    /// The integer that an address is.
    const ADDRESS: Scalar;
    /// Whether the processor changes integers of 64 bits in memory in one step.
    const ATOMIC64: bool = true;
    /// Whether instructions take operands from the frame, and integers that are
    /// constants, as well as from registers. Then these are not loaded before they
    /// are used.
    const DIRECT: bool = false;

    /// The register that stands for a slot of the frame in every method, if the
    /// machine is [`Machine::DIRECT`] and has one for it.
    fn direct(_slot: u32) -> Option<Register> {
        None
    }

    /// Whether this processor has every instruction that the machine writes.
    fn supported() -> Result<()>;

    /// Starts the function: makes room for the frame, saves what the caller
    /// relies on, and sets the arrays to zero. `far` says that jumps may have to
    /// go further than the short ones of the machine reach.
    fn new(frame: &Frame, far: bool) -> Self;

    /// Ends the function and gives its code, or `None` if a jump does not reach
    /// its label.
    fn finish(self) -> Option<Vec<u8>>;

    /// A new label, which [`Machine::bind`] puts at one place.
    fn label(&mut self) -> Label;
    fn bind(&mut self, label: Label);
    fn jump(&mut self, to: Label);
    /// Jumps if a `bool` is false.
    fn jump_unless(&mut self, condition: Register, to: Label);
    /// Jumps if `counter < end`, compared as integers of the type.
    fn jump_while(&mut self, scalar: Scalar, counter: Register, end: Register, to: Label);
    /// Adds one to an integer, in its register.
    fn increment(&mut self, scalar: Scalar, counter: Register);

    fn constant(&mut self, scalar: Scalar, to: Register, bits: u64);
    fn copy(&mut self, scalar: Scalar, to: Register, from: Register);
    /// Stores a value in a slot of the frame.
    fn spill(&mut self, scalar: Scalar, slot: u32, from: Register);
    /// Loads a value from a slot of the frame.
    fn fill(&mut self, scalar: Scalar, to: Register, slot: u32);
    /// The integer or `bool` in a slot of the arguments, from bit `shift` on, which
    /// is zero or 32.
    fn argument(&mut self, scalar: Scalar, to: Register, slot: u32, shift: u32);
    /// What the function was called with, as a `u32`: `start`, `end`, `y`, `z`.
    fn input(&mut self, to: Register, input: u32);

    /// `scalar` is the type of the operand.
    fn unary(&mut self, op: UnaryOp, scalar: Scalar, to: Register, a: Register);
    /// `scalar` is the type of the operands.
    fn binary(&mut self, op: BinaryOp, scalar: Scalar, to: Register, a: Register, b: Register);
    /// `a` if the `bool` is true, else `b`.
    fn select(&mut self, scalar: Scalar, to: Register, condition: Register, a: Register, b: Register);
    fn cast(&mut self, from: Scalar, scalar: Scalar, to: Register, a: Register);
    /// The same bits as a type of the same size.
    fn bitcast(&mut self, from: Scalar, scalar: Scalar, to: Register, a: Register);

    /// Reads a scalar of a buffer once.
    fn load(&mut self, scalar: Scalar, to: Register, place: Place);
    fn store(&mut self, scalar: Scalar, place: Place, value: Register);
    /// The address of a place, as a [`Machine::ADDRESS`].
    fn address(&mut self, to: Register, place: Place);
    /// The element `index` (a `u32`) of an array of the frame.
    fn load_element(&mut self, scalar: Scalar, to: Register, array: u32, index: Register);
    fn store_element(&mut self, scalar: Scalar, array: u32, index: Register, value: Register);
    /// Changes an integer of 32 or 64 bits at an address in one step that no
    /// other thread sees half of, and gives the old value. The address is in the
    /// first scratch register.
    fn atomic(&mut self, op: AtomicOp, scalar: Scalar, to: Register, address: Register, value: Register);
    /// Stores `new` at an address if the integer of 32 or 64 bits there is
    /// `expected`, in one step, and gives the old value. The address is in the first
    /// scratch register.
    fn compare_exchange(&mut self, scalar: Scalar, to: Register, address: Register, expected: Register, new: Register);
}

/// What gets a home: a value, a variable, or the address of a buffer in a loop
/// (which come after the others, in the order in which [`Lives`] meets them).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Variable(u32);

impl Variable {
    /// How many values and variables a kernel has.
    fn count(kernel: &Kernel) -> Result<usize> {
        let count = kernel.types.len() + kernel.locals.len();
        match u32::try_from(count) {
            Ok(_) => Ok(count),
            Err(_) => Lives::refuse("it has too many values"),
        }
    }

    fn value(value: Value) -> Self {
        Self(value.0)
    }

    fn local(kernel: &Kernel, local: Local) -> Self {
        Self(kernel.types.len() as u32 + local.0)
    }

    fn index(self) -> usize {
        self.0 as usize
    }

    /// The type of what it holds on a machine.
    fn scalar<M: Machine>(self, kernel: &Kernel) -> Scalar {
        let values = kernel.types.iter().chain(&kernel.locals);
        values.copied().nth(self.index()).unwrap_or(M::ADDRESS)
    }
}

/// Where a variable is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Home {
    Register(Register),
    /// A slot of the frame.
    Slot(u32),
    /// Nowhere: it is a constant with these bits, which is made where it is used.
    Constant(u64),
    /// Nowhere: it is read from this slot of the arguments where it is used.
    Argument(u32),
}

/// From where to where a variable is needed. Statements are counted from one,
/// with one more for the end of each loop; zero is the start of the function.
#[derive(Clone, Copy, Debug)]
struct Life {
    start: u32,
    end: u32,
    /// How many loops are around the statement that defines it.
    depth: u32,
    /// How much it is used, which is more in loops.
    weight: u64,
    /// Where it is when it has no register; `None` for a slot of the frame.
    rest: Option<Home>,
}

impl Life {
    /// What a register is worth to it: how much it is used in each statement
    /// that it holds one. Who gains least gets none when they run out; of two
    /// that gain as much, the one that is needed longer.
    fn worth(&self) -> (u128, Reverse<u32>) {
        let length = (self.end - self.start) as u128 + 1;
        (((self.weight as u128) << u32::BITS) / length, Reverse(self.end))
    }
}

/// The lives of the variables of a kernel.
///
/// Going through the kernel also checks what [`Translator`] relies on: that
/// values, variables, arrays and parameters exist, that operations exist for
/// their types, and that no access is checked any more.
struct Lives<'a> {
    kernel: &'a Kernel,
    /// [`Machine::ATOMIC64`].
    atomic64: bool,
    /// The first slot of each parameter in the arguments.
    slots: Vec<u32>,
    /// The life of each [`Variable`] that the kernel uses.
    lives: Vec<Option<Life>>,
    /// The variables that are loaded where nothing may have been stored: they
    /// start as zero, as the interpreter has them.
    zeroed: Vec<bool>,
    /// For each variable, `Some(n)` if every way to this point stores to it after
    /// the last round of the loop `n` (counted from the outermost) began. Loops
    /// from `n` on may then load what an earlier round stored. `None` if some way
    /// stores nothing.
    stored: Vec<Option<u32>>,
    /// The ends of the loops around this point.
    loops: Vec<u32>,
    /// The numbers of the loops around this point. Loops are counted from one, in
    /// the order in which they start; zero stands for the function.
    inside: Vec<u32>,
    /// The statement that each loop starts with.
    starts: Vec<u32>,
    /// The address of each buffer in each loop that uses it, by the number of the
    /// loop and of the parameter. A loop has the addresses for itself, so that
    /// they get registers where there are some, even if other loops have none.
    bases: HashMap<(u32, u32), Variable>,
    /// The parameters and addresses of each loop: what is loaded where it starts.
    loads: Vec<Vec<(u32, Variable)>>,
    /// The number of the statement.
    at: u32,
    /// How many blocks are around this point.
    depth: u32,
}

impl<'a> Lives<'a> {
    fn new<M: Machine>(kernel: &'a Kernel) -> Result<Self> {
        let count = Variable::count(kernel)?;
        let locals = kernel.locals.len();
        let mut lives = Self {
            kernel,
            atomic64: M::ATOMIC64,
            slots: kernel.slots().0,
            lives: vec![None; count],
            zeroed: vec![false; locals],
            stored: vec![None; locals],
            loops: Vec::new(),
            inside: Vec::new(),
            starts: vec![0],
            bases: HashMap::new(),
            loads: vec![Vec::new()],
            at: 0,
            depth: 0,
        };
        lives.block(&kernel.body)?;
        Ok(lives)
    }

    fn refuse<T>(reason: &str) -> Result<T> {
        Err(Error::Compile(format!("no machine code is made of this kernel: {reason}")))
    }

    /// What one use adds to the weight of a variable, inside of `loops` loops.
    fn weight(loops: usize) -> u64 {
        1 << (3 * loops.min(20))
    }

    /// The numbers that the statements of a block take.
    fn positions(block: &Block) -> u32 {
        let positions = block.iter().map(|statement| {
            let inner: u32 = statement.blocks().map(Self::positions).sum();
            1 + inner + matches!(statement, Statement::Loop(_) | Statement::For { .. }) as u32
        });
        positions.sum()
    }

    fn block(&mut self, block: &Block) -> Result<()> {
        self.depth += 1;
        // (Around what was checked, lowering put the loop along the row, and
        // around a store whose index is checked an `If`.)
        if self.depth > Validator::DEPTH + 2 {
            return Self::refuse("its blocks are nested too deep");
        }
        block.iter().try_for_each(|statement| self.statement(statement))?;
        self.depth -= 1;
        Ok(())
    }

    /// Starts the life of a value at this statement.
    fn define(&mut self, value: Value, rest: Option<Home>) -> Result<()> {
        let life = Life { start: self.at, end: self.at, depth: self.loops.len() as u32, weight: 0, rest };
        match self.lives[..self.kernel.types.len()].get_mut(value.index()) {
            Some(place @ None) => {
                *place = Some(life);
                Ok(())
            }
            _ => Self::refuse("a value is defined twice, or has no type"),
        }
    }

    /// Makes a life last to this statement.
    fn need(&mut self, variable: Variable) -> Result<()> {
        let Some(Some(life)) = self.lives.get_mut(variable.index()) else {
            return Self::refuse("a value is used before it is defined");
        };
        // What was defined outside of a loop is needed in every round of it.
        let end = self.loops.get(life.depth as usize).copied().unwrap_or(self.at);
        life.end = life.end.max(end);
        life.weight = life.weight.saturating_add(Self::weight(self.loops.len()));
        Ok(())
    }

    fn value(&mut self, value: Value) -> Result<()> {
        match value.index() < self.kernel.types.len() {
            true => self.need(Variable::value(value)),
            false => Self::refuse("a value has no type"),
        }
    }

    /// A load from a variable, or a store to it.
    fn local(&mut self, local: Local, loads: bool) -> Result<()> {
        let Some(stored) = self.stored.get_mut(local.0 as usize) else {
            return Self::refuse("a variable does not exist");
        };
        let variable = Variable::local(self.kernel, local);
        let fresh = Life { start: self.at, end: self.at, depth: 0, weight: 0, rest: None };
        let mut life = self.lives[variable.index()].unwrap_or(fresh);
        match (loads, *stored) {
            // Loops that began after the store may load what an earlier round
            // stored: the variable is needed in every round of the outermost.
            (true, Some(since)) => life.end = life.end.max(self.loops.get(since as usize).copied().unwrap_or(self.at)),
            (true, None) => {
                life.start = 0;
                life.end = life.end.max(self.loops.first().copied().unwrap_or(self.at));
                self.zeroed[local.0 as usize] = true;
            }
            (false, _) => *stored = Some(self.loops.len() as u32),
        }
        life.end = life.end.max(self.at);
        life.weight = life.weight.saturating_add(Self::weight(self.loops.len()));
        self.lives[variable.index()] = Some(life);
        Ok(())
    }

    /// A use of a place in a buffer.
    fn access(&mut self, access: &Access) -> Result<()> {
        if access.checked {
            return Self::refuse("its checks are not lowered");
        }
        if !matches!(self.kernel.parameters.get(access.buffer as usize), Some(Parameter::Buffer { .. })) {
            return Self::refuse("a parameter is no buffer");
        }
        // The address is at hand from the start of the loop around this point,
        // or of the function.
        let number = self.inside.last().copied().unwrap_or(0);
        let variable = match self.bases.get(&(number, access.buffer)) {
            Some(variable) => *variable,
            None => {
                let Ok(variable) = u32::try_from(self.lives.len()).map(Variable) else {
                    return Self::refuse("it has too many values");
                };
                let rest = Some(Home::Argument(self.slots[access.buffer as usize]));
                // (It is defined before its loop: one loop less is around it.)
                let (start, depth) = (self.starts[number as usize], self.loops.len().saturating_sub(1) as u32);
                self.lives.push(Some(Life { start, end: start, depth, weight: 0, rest }));
                self.loads[number as usize].push((access.buffer, variable));
                self.bases.insert((number, access.buffer), variable);
                variable
            }
        };
        self.need(variable)
    }

    /// Starts a loop at this statement, which ends at `end`.
    fn enter(&mut self, end: u32) {
        self.loops.push(end);
        self.inside.push(self.starts.len() as u32);
        self.starts.push(self.at);
        self.loads.push(Vec::new());
    }

    fn array(&self, array: Array, checked: bool) -> Result<()> {
        match (checked, self.kernel.arrays.get(array.0 as usize)) {
            (true, _) => Self::refuse("its checks are not lowered"),
            (false, None) => Self::refuse("an array does not exist"),
            (false, Some(_)) => Ok(()),
        }
    }

    /// The loops of a body: `end` is the number that the end of the loop takes.
    fn repeat(&mut self, body: &Block, end: u32) -> Result<()> {
        // What the body stores may be skipped: after it, only what was stored
        // before counts.
        let before = self.stored.clone();
        self.block(body)?;
        self.stored = before;
        self.loops.pop();
        self.inside.pop();
        self.at += 1;
        debug_assert_eq!(self.at, end, "the end of a loop has the number that was counted");
        Ok(())
    }

    fn statement(&mut self, statement: &Statement) -> Result<()> {
        self.at += 1;
        match statement {
            Statement::Compute(value, operation) => {
                self.operation(operation)?;
                let rest = match *operation {
                    Operation::Constant(_, bits) => Some(Home::Constant(bits)),
                    _ => None,
                };
                self.define(*value, rest)
            }
            Statement::StoreLocal(local, value) => {
                self.value(*value)?;
                self.local(*local, false)
            }
            Statement::StoreElement { array, index, value, checked } => {
                self.array(*array, *checked)?;
                self.value(*index)?;
                self.value(*value)
            }
            Statement::Store { access, value } => {
                self.access(access)?;
                self.value(access.index)?;
                self.value(*value)
            }
            Statement::If(condition, then, otherwise) => {
                self.value(*condition)?;
                let before = self.stored.clone();
                self.block(then)?;
                let then = std::mem::replace(&mut self.stored, before);
                self.block(otherwise)?;
                // What holds after both blocks holds after the `If`.
                self.stored.iter_mut().zip(then).for_each(|(stored, then)| *stored = (*stored).min(then));
                Ok(())
            }
            Statement::Loop(body) => {
                let end = self.at + Self::positions(body) + 1;
                self.enter(end);
                self.repeat(body, end)
            }
            Statement::For { counter, start, end, body } => {
                self.value(*start)?;
                self.define(*counter, None)?;
                let last = self.at + Self::positions(body) + 1;
                self.enter(last);
                // Every round compares the counter with the end.
                self.value(*counter)?;
                self.value(*end)?;
                self.repeat(body, last)
            }
            Statement::Break | Statement::Continue if self.loops.is_empty() => Self::refuse("a `break` or `continue` stands outside of loops"),
            Statement::Break | Statement::Continue | Statement::Return => Ok(()),
        }
    }

    /// Whether the machine changes values of a type in memory in one step.
    fn is_atomic(&self, scalar: Scalar) -> bool {
        scalar.bytes() == 4 || (scalar.bytes() == 8 && self.atomic64)
    }

    fn operation(&mut self, operation: &Operation) -> Result<()> {
        let mut used = Ok(());
        operation.operands(|value| {
            if used.is_ok() {
                used = self.value(value);
            }
        });
        used?;
        let kernel = self.kernel;
        let parameter = |parameter: u32| kernel.parameters.get(parameter as usize);
        let exists = match *operation {
            Operation::Constant(..) | Operation::Size(_) | Operation::Bound(_) | Operation::Select(..) => true,
            Operation::Parameter(number) => matches!(parameter(number), Some(Parameter::Value(_))),
            Operation::Length(number) => matches!(parameter(number), Some(Parameter::Buffer { .. })),
            // A kernel for rows counts along x itself.
            Operation::Id(axis) => axis != Axis::X,
            Operation::Unary(op, a) => Arithmetic::unary(op, kernel.scalar(a), 0).is_some(),
            Operation::Binary(op, a, _) => Arithmetic::binary(op, kernel.scalar(a), 0, 0).is_some(),
            Operation::Cast(a, to) => Arithmetic::cast(kernel.scalar(a), to, 0).is_some(),
            Operation::Bitcast(a, to) => Arithmetic::can_bitcast(kernel.scalar(a), to),
            Operation::Load { access, .. } => {
                self.access(&access)?;
                true
            }
            Operation::LoadLocal(local) => {
                self.local(local, true)?;
                true
            }
            Operation::LoadElement { array, checked, .. } => {
                self.array(array, checked)?;
                true
            }
            Operation::Atomic { access, value, .. } => {
                self.access(&access)?;
                kernel.scalar(value).is_integer() && self.is_atomic(kernel.scalar(value))
            }
            Operation::CompareExchange { access, new, .. } => {
                self.access(&access)?;
                self.is_atomic(kernel.scalar(new))
            }
        };
        match exists {
            true => Ok(()),
            false => Self::refuse("an operation does not exist for its type or its parameter"),
        }
    }
}

/// What a machine has registers of, or pairs of them, for a type.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Integer,
    Float,
    Pair,
}

impl Kind {
    fn of<M: Machine>(scalar: Scalar) -> Self {
        match (scalar.is_float(), scalar.bytes(), M::WIDES) {
            (true, ..) | (false, 8, Wides::Floats) => Self::Float,
            (false, 8, Wides::Pairs(_)) => Self::Pair,
            (false, ..) => Self::Integer,
        }
    }
}

/// A variable that has a register.
#[derive(Clone, Copy, Debug)]
struct Holder {
    variable: usize,
    /// The number of the register in the list of its kind, the first one of a pair.
    register: usize,
    /// The registers that it takes, as bits from that of `register` on.
    taken: u64,
    life: Life,
}

/// The registers of one kind while homes are given out.
struct Registers {
    all: &'static [Register],
    /// Bit `n` is set while the register `n` of the list holds nothing.
    free: u64,
    /// Bit `n` is set if the register `n` ever held something.
    used: u64,
    holders: Vec<Holder>,
}

impl Registers {
    /// What a variable takes: a register, or a pair.
    const ONE: u64 = 0b1;
    const PAIR: u64 = 0b11;

    fn new(all: &'static [Register]) -> Self {
        let all = &all[..all.len().min(u64::BITS as usize)];
        let free = u64::MAX.checked_shr(u64::BITS - all.len() as u32).unwrap_or(0);
        Self { all, free, used: 0, holders: Vec::new() }
    }

    /// Frees the registers of what is not needed from `start` on.
    fn expire(&mut self, start: u32) {
        let free = &mut self.free;
        self.holders.retain(|holder| {
            let stays = holder.life.end >= start;
            if !stays {
                *free |= holder.taken << holder.register;
            }
            stays
        });
    }

    /// The free register that costs the least, or the first one of such a pair.
    /// `taken` has a bit for one register, or two for a pair.
    fn take(&mut self, taken: u64) -> Option<usize> {
        // (Pairs begin at even places.)
        let free = if taken == Self::ONE { self.free } else { self.free & self.free >> 1 & 0x5555_5555_5555_5555 };
        let register = free.trailing_zeros();
        let bits = taken.checked_shl(register)?;
        self.free &= !bits;
        self.used |= bits;
        Some(register as usize)
    }

    /// The place whose holders gain least from it, and what they gain together: a
    /// register, or a pair, as `taken` says. Every place has a holder.
    fn least(&self, taken: u64) -> Option<(usize, (u128, Reverse<u32>))> {
        let width = taken.count_ones() as usize;
        let mut worths = [(0u128, Reverse(0u32)); u64::BITS as usize];
        for holder in &self.holders {
            let last = holder.register + holder.taken.count_ones() as usize - 1;
            let (gain, Reverse(end)) = holder.life.worth();
            for (sum, Reverse(latest)) in &mut worths[holder.register / width..=last / width] {
                *sum = sum.saturating_add(gain);
                *latest = end.max(*latest);
            }
        }
        let places = worths.into_iter().take(self.all.len() / width).enumerate();
        places.min_by_key(|(_, worth)| *worth).map(|(place, worth)| (place * width, worth))
    }

    /// Takes a place from its holders, and gives them to `rest`. All of their
    /// registers are free then.
    fn evict(&mut self, register: usize, taken: u64, mut rest: impl FnMut(&Holder)) {
        let (bits, free) = (taken << register, &mut self.free);
        self.holders.retain(|holder| {
            let held = holder.taken << holder.register;
            let stays = held & bits == 0;
            if !stays {
                *free |= held;
                rest(holder);
            }
            stays
        });
    }

    /// The registers that ever held something.
    fn used(&self) -> Vec<Register> {
        let used = self.all.iter().enumerate().filter(|(number, _)| self.used >> number & 1 != 0);
        used.map(|(_, register)| *register).collect()
    }
}

/// The slots of the frame while homes are given out.
#[derive(Default)]
struct Slots {
    count: u32,
    free: Vec<u32>,
    /// The slots in use, with the end of the life in each: the soonest end first.
    held: BinaryHeap<Reverse<(u32, u32)>>,
}

impl Slots {
    /// Frees the slots of what is not needed from `start` on.
    fn expire(&mut self, start: u32) {
        while let Some(Reverse((end, slot))) = self.held.peek().copied()
            && end < start
        {
            self.held.pop();
            self.free.push(slot);
        }
    }

    /// The home of a variable without a register. A variable whose life began
    /// earlier needs a `new` slot: a free one may have been in use then.
    fn rest<M: Machine>(&mut self, life: &Life, new: bool) -> Home {
        match life.rest {
            // An instruction takes an address from a slot, but not through the
            // arguments.
            Some(Home::Argument(_)) if M::DIRECT => {}
            Some(home) => return home,
            None => {}
        }
        let free = if new { None } else { self.free.pop() };
        let slot = free.unwrap_or_else(|| {
            self.count += 1;
            self.count - 1
        });
        self.held.push(Reverse((life.end, slot)));
        Home::Slot(slot)
    }
}

/// Where each variable of a kernel is, and the frame that this takes.
///
/// A variable has one home for its whole life. Homes are given out in the order
/// in which lives begin; when the registers run out, the variable that gains
/// least from one rests on the stack ([`Life::worth`]).
struct Homes {
    homes: Vec<Option<Home>>,
    frame: Frame,
}

impl Homes {
    fn new<M: Machine>(kernel: &Kernel, lives: &Lives) -> Result<Self> {
        let mut homes = vec![None; lives.lives.len()];
        let lives = lives.lives.iter().enumerate();
        let mut order: Vec<(usize, Life)> = lives.filter_map(|(variable, life)| Some((variable, (*life)?))).collect();
        order.sort_by_key(|(_, life)| life.start);

        let mut registers = [Registers::new(M::INTEGERS), Registers::new(M::FLOATS)];
        let mut slots = Slots::default();
        for (variable, life) in order {
            registers.iter_mut().for_each(|registers| registers.expire(life.start));
            slots.expire(life.start);
            let scalar = Variable(variable as u32).scalar::<M>(kernel);
            let (kind, taken) = match Kind::of::<M>(scalar) {
                Kind::Integer => (0, Registers::ONE),
                Kind::Float => (1, Registers::ONE),
                Kind::Pair => (0, Registers::PAIR),
            };
            let registers = &mut registers[kind];
            let number = M::DIRECT && !scalar.is_float() && scalar.bytes() <= 4;
            let home = match life.rest {
                // It is as good in the instructions that use it.
                Some(home @ Home::Constant(_)) if number => home,
                _ => {
                    let mut register = registers.take(taken);
                    if register.is_none()
                        && let Some((place, worth)) = registers.least(taken)
                        && worth < life.worth()
                    {
                        registers.evict(place, taken, |holder| homes[holder.variable] = Some(slots.rest::<M>(&holder.life, true)));
                        register = registers.take(taken);
                    }
                    match register {
                        Some(register) => {
                            registers.holders.push(Holder { variable, register, taken, life });
                            Home::Register(registers.all[register])
                        }
                        None => slots.rest::<M>(&life, false),
                    }
                }
            };
            homes[variable] = Some(home);
        }

        let mut array_bytes = 0u64;
        let arrays = kernel.arrays.iter().map(|(scalar, length)| {
            let start = array_bytes;
            array_bytes += (scalar.bytes() as u64 * *length as u64).next_multiple_of(8);
            start
        });
        let arrays: Vec<u64> = arrays.collect();
        let array_bytes = array_bytes.next_multiple_of(16);
        let bytes = 8 * slots.count as u64 + array_bytes;
        if bytes > Code::FRAME as u64 {
            let most = Code::FRAME;
            return Lives::refuse(&format!("it needs {bytes} bytes of stack, and may take {most}"));
        }
        let [integers, floats] = registers.map(|registers| registers.used());
        let arrays = arrays.into_iter().map(|start| start as u32).collect();
        Ok(Self { homes, frame: Frame { integers, floats, slots: slots.count, arrays, array_bytes: array_bytes as u32 } })
    }
}

/// Writes the code of a kernel whose variables have homes.
struct Translator<'a, M: Machine> {
    kernel: &'a Kernel,
    homes: &'a Homes,
    lives: &'a Lives<'a>,
    machine: M,
    /// Where `Continue` and `Break` go, for each loop around this point.
    loops: Vec<(Label, Label)>,
    /// The numbers of the loops around this point, and how many loops have
    /// started: as [`Lives`] counts them.
    inside: Vec<u32>,
    started: u32,
    /// The end of the function.
    exit: Label,
    /// How many scratch registers of each [`Kind`] the statement in work has taken.
    scratch: [usize; 3],
}

impl<'a, M: Machine> Translator<'a, M> {
    /// The code of a kernel that [`Lives`] went through, or `None` if a jump
    /// does not reach.
    fn translate(kernel: &'a Kernel, lives: &'a Lives<'a>, homes: &'a Homes, far: bool) -> Option<Vec<u8>> {
        let mut machine = M::new(&homes.frame, far);
        let exit = machine.label();
        let (loops, inside) = (Vec::new(), Vec::new());
        let mut translator = Self { kernel, homes, lives, machine, loops, inside, started: 0, exit, scratch: [0; 3] };
        translator.start();
        translator.block(&kernel.body);
        translator.machine.bind(exit);
        translator.machine.finish()
    }

    /// What holds before the first statement: the addresses of buffers are in
    /// their registers, and variables that may be loaded first are zero.
    fn start(&mut self) {
        self.bases(0);
        for (local, scalar) in self.kernel.locals.iter().enumerate() {
            if self.lives.zeroed[local] {
                self.scratch = [0; 3];
                let zero = self.scratch(*scalar);
                self.machine.constant(*scalar, zero, 0);
                self.put(Variable::local(self.kernel, Local(local as u32)), *scalar, zero);
            }
        }
    }

    /// Loads the addresses of the buffers of a loop (or of the function, which
    /// is number zero) that have registers.
    fn bases(&mut self, number: u32) {
        for (parameter, variable) in &self.lives.loads[number as usize] {
            if let Home::Register(_) | Home::Slot(_) = self.home(*variable) {
                self.scratch = [0; 3];
                let to = self.target(*variable, M::ADDRESS);
                self.machine.argument(M::ADDRESS, to, self.lives.slots[*parameter as usize], 0);
                self.keep(*variable, M::ADDRESS, to);
            }
        }
    }

    /// Starts a loop: its number is the one that [`Lives`] gave it.
    fn enter(&mut self) {
        self.started += 1;
        self.bases(self.started);
        self.inside.push(self.started);
    }

    fn home(&self, variable: Variable) -> Home {
        self.homes.homes[variable.index()].expect("`Lives` saw every variable that is used")
    }

    /// The next free scratch register for a type.
    fn scratch(&mut self, scalar: Scalar) -> Register {
        let kind = Kind::of::<M>(scalar);
        let taken = &mut self.scratch[kind as usize];
        *taken += 1;
        match (kind, M::WIDES) {
            (Kind::Pair, Wides::Pairs(pairs)) => pairs[*taken - 1],
            (Kind::Float, _) => M::FLOAT_SCRATCH[*taken - 1],
            _ => M::INTEGER_SCRATCH[*taken - 1],
        }
    }

    /// Brings a variable into a register.
    fn get(&mut self, variable: Variable, scalar: Scalar, to: Register) {
        match self.home(variable) {
            Home::Register(from) => self.machine.copy(scalar, to, from),
            Home::Slot(slot) => self.machine.fill(scalar, to, slot),
            Home::Constant(bits) => self.machine.constant(scalar, to, bits),
            Home::Argument(slot) => self.machine.argument(scalar, to, slot, 0),
        }
    }

    /// Brings what a register holds into a variable.
    fn put(&mut self, variable: Variable, scalar: Scalar, from: Register) {
        match self.home(variable) {
            Home::Register(to) => self.machine.copy(scalar, to, from),
            Home::Slot(slot) => self.machine.spill(scalar, slot, from),
            Home::Constant(_) | Home::Argument(_) => {}
        }
    }

    /// The register that a variable has, or that stands for its slot.
    fn own(&self, variable: Variable) -> Option<Register> {
        match self.home(variable) {
            Home::Register(register) => Some(register),
            Home::Slot(slot) => M::direct(slot),
            _ => None,
        }
    }

    /// A register with a variable: its own, or a scratch register.
    fn read(&mut self, variable: Variable, scalar: Scalar) -> Register {
        match self.own(variable) {
            Some(register) => register,
            None => {
                let register = self.scratch(scalar);
                self.get(variable, scalar, register);
                register
            }
        }
    }

    /// The register that a variable is computed in: its own, or a scratch
    /// register that [`Translator::keep`] stores.
    fn target(&mut self, variable: Variable, scalar: Scalar) -> Register {
        match self.own(variable) {
            Some(register) => register,
            None => self.scratch(scalar),
        }
    }

    /// Stores what [`Translator::target`] gave a scratch register for.
    fn keep(&mut self, variable: Variable, scalar: Scalar, register: Register) {
        if let (Home::Slot(slot), None) = (self.home(variable), self.own(variable)) {
            self.machine.spill(scalar, slot, register);
        }
    }

    fn value(&mut self, value: Value) -> Register {
        self.read(Variable::value(value), self.kernel.scalar(value))
    }

    fn place(&mut self, access: &Access) -> Place {
        let Parameter::Buffer { stride, .. } = self.kernel.parameters[access.buffer as usize] else {
            unreachable!("`Lives` saw that the parameter is a buffer")
        };
        let number = self.inside.last().copied().unwrap_or(0);
        let base = self.read(self.lives.bases[&(number, access.buffer)], M::ADDRESS);
        // The element is `index + displacement`: the constant part of the address
        // is one number.
        let offset = access.displacement as i64 * stride as i64 + access.offset as i64;
        Place { base, index: self.value(access.index), stride, offset }
    }

    /// The address of a place in a scratch register, the only one that stays
    /// taken.
    fn address(&mut self, access: &Access) -> Register {
        let address = self.scratch(M::ADDRESS);
        let place = self.place(access);
        self.machine.address(address, place);
        self.scratch = [1, 0, 0];
        address
    }

    fn block(&mut self, block: &Block) {
        block.iter().for_each(|statement| self.statement(statement));
    }

    fn statement(&mut self, statement: &Statement) {
        self.scratch = [0; 3];
        match statement {
            Statement::Compute(value, operation) => self.operation(*value, operation),
            Statement::StoreLocal(local, value) => {
                let from = self.value(*value);
                self.put(Variable::local(self.kernel, *local), self.kernel.scalar(*value), from);
            }
            Statement::StoreElement { array, index, value, .. } => {
                let (index, from) = (self.value(*index), self.value(*value));
                self.machine.store_element(self.kernel.scalar(*value), array.0, index, from);
            }
            Statement::Store { access, value } => {
                let (place, from) = (self.place(access), self.value(*value));
                self.machine.store(self.kernel.scalar(*value), place, from);
            }
            Statement::If(condition, then, otherwise) => {
                let (other, end) = (self.machine.label(), self.machine.label());
                let condition = self.value(*condition);
                self.machine.jump_unless(condition, other);
                self.block(then);
                if !otherwise.is_empty() {
                    self.machine.jump(end);
                }
                self.machine.bind(other);
                self.block(otherwise);
                self.machine.bind(end);
            }
            Statement::Loop(body) => {
                let (top, done) = (self.machine.label(), self.machine.label());
                self.enter();
                self.machine.bind(top);
                self.loops.push((top, done));
                self.block(body);
                self.loops.pop();
                self.inside.pop();
                self.machine.jump(top);
                self.machine.bind(done);
            }
            Statement::For { counter, start, end, body } => self.count(*counter, *start, *end, body),
            Statement::Break => self.machine.jump(self.loops.last().expect("`Lives` saw the loop").1),
            Statement::Continue => self.machine.jump(self.loops.last().expect("`Lives` saw the loop").0),
            // The next invocation is the next round of the outermost loop.
            Statement::Return => self.machine.jump(self.loops.first().map_or(self.exit, |(next, _)| *next)),
        }
    }

    /// A `For`: the comparison stands at the end, so that a round takes one jump.
    fn count(&mut self, counter: Value, start: Value, end: Value, body: &Block) {
        let (variable, scalar) = (Variable::value(counter), self.kernel.scalar(counter));
        let [top, next, test, done] = [(); 4].map(|()| self.machine.label());
        self.enter();
        let from = self.value(start);
        self.put(variable, scalar, from);
        self.machine.jump(test);

        self.machine.bind(top);
        self.loops.push((next, done));
        self.block(body);
        self.loops.pop();
        self.inside.pop();

        self.machine.bind(next);
        self.scratch = [0; 3];
        let register = self.read(variable, scalar);
        self.machine.increment(scalar, register);
        self.keep(variable, scalar, register);

        self.machine.bind(test);
        self.scratch = [0; 3];
        let (register, end) = (self.read(variable, scalar), self.value(end));
        self.machine.jump_while(scalar, register, end, top);
        self.machine.bind(done);
    }

    fn operation(&mut self, value: Value, operation: &Operation) {
        let (variable, scalar) = (Variable::value(value), self.kernel.scalar(value));
        let slots: &[u32] = &self.lives.slots;
        let slot = |parameter: u32| slots[parameter as usize];
        let to = match *operation {
            Operation::Constant(_, bits) => {
                // Without a register it is made where it is used.
                if let Home::Register(to) = self.home(variable) {
                    self.machine.constant(scalar, to, bits);
                }
                return;
            }
            Operation::Parameter(parameter) if scalar.is_float() => {
                let bits = self.scratch(scalar.unsigned());
                self.machine.argument(scalar.unsigned(), bits, slot(parameter), 0);
                let to = self.target(variable, scalar);
                self.machine.bitcast(scalar.unsigned(), scalar, to, bits);
                to
            }
            Operation::Parameter(_) | Operation::Length(_) | Operation::Size(_) => {
                let (slot, shift) = match *operation {
                    Operation::Parameter(parameter) => (slot(parameter), 0),
                    Operation::Length(buffer) => (slot(buffer) + 1, 0),
                    Operation::Size(Axis::X) => (0, 0),
                    Operation::Size(Axis::Y) => (0, u32::BITS),
                    _ => (1, 0),
                };
                let to = self.target(variable, scalar);
                self.machine.argument(scalar, to, slot, shift);
                to
            }
            Operation::Bound(_) | Operation::Id(_) => {
                let input = match *operation {
                    Operation::Bound(Bound::Start) => 0,
                    Operation::Bound(Bound::End) => 1,
                    Operation::Id(Axis::Y) => 2,
                    _ => 3,
                };
                let to = self.target(variable, scalar);
                self.machine.input(to, input);
                to
            }
            Operation::Unary(op, a) => {
                let (of, a) = (self.kernel.scalar(a), self.value(a));
                let to = self.target(variable, scalar);
                self.machine.unary(op, of, to, a);
                to
            }
            Operation::Binary(op, a, b) => {
                let (of, a, b) = (self.kernel.scalar(a), self.value(a), self.value(b));
                let to = self.target(variable, scalar);
                self.machine.binary(op, of, to, a, b);
                to
            }
            Operation::Select(condition, a, b) => {
                let (condition, a, b) = (self.value(condition), self.value(a), self.value(b));
                let to = self.target(variable, scalar);
                self.machine.select(scalar, to, condition, a, b);
                to
            }
            Operation::Cast(a, _) | Operation::Bitcast(a, _) => {
                let (from, a) = (self.kernel.scalar(a), self.value(a));
                let to = self.target(variable, scalar);
                match operation {
                    Operation::Cast(..) => self.machine.cast(from, scalar, to, a),
                    _ => self.machine.bitcast(from, scalar, to, a),
                }
                to
            }
            Operation::Load { access, scalar: loaded, .. } => {
                let place = self.place(&access);
                let to = self.target(variable, scalar);
                self.machine.load(loaded, to, place);
                to
            }
            Operation::LoadLocal(local) => {
                let to = self.target(variable, scalar);
                self.get(Variable::local(self.kernel, local), scalar, to);
                to
            }
            Operation::LoadElement { array, index, .. } => {
                let index = self.value(index);
                let to = self.target(variable, scalar);
                self.machine.load_element(scalar, to, array.0, index);
                to
            }
            Operation::Atomic { op, access, value } => {
                let address = self.address(&access);
                let value = self.value(value);
                let to = self.target(variable, scalar);
                self.machine.atomic(op, scalar, to, address, value);
                to
            }
            Operation::CompareExchange { access, expected, new } if Kind::of::<M>(scalar) != Kind::of::<M>(scalar.unsigned()) => {
                // Bits are compared: the floats go through integers.
                let (address, bits) = (self.address(&access), scalar.unsigned());
                let (expected, new) = (self.value(expected), self.value(new));
                let [expected_bits, new_bits, old] = [(); 3].map(|()| self.scratch(bits));
                self.machine.bitcast(scalar, bits, expected_bits, expected);
                self.machine.bitcast(scalar, bits, new_bits, new);
                self.machine.compare_exchange(bits, old, address, expected_bits, new_bits);
                let to = self.target(variable, scalar);
                self.machine.bitcast(bits, scalar, to, old);
                to
            }
            Operation::CompareExchange { access, expected, new } => {
                let address = self.address(&access);
                let (expected, new) = (self.value(expected), self.value(new));
                let to = self.target(variable, scalar);
                self.machine.compare_exchange(scalar.unsigned(), to, address, expected, new);
                to
            }
        };
        self.keep(variable, scalar, to);
    }
}

/// A kernel for rows as machine code of this processor.
///
/// Its results are those of the interpreter, bit for bit. What it does not
/// translate it refuses, and a device then runs the kernel in another way.
#[derive(Debug)]
pub struct Code {
    memory: Memory,
}

impl Code {
    /// The most bytes of stack that the values and arrays of a kernel may take.
    /// A kernel that needs more is refused. A machine adds what it saves for its
    /// caller and for itself, which is less than 512 bytes.
    pub const FRAME: u32 = 1 << 17;

    /// Translates a kernel for rows that was checked and whose checks are
    /// lowered.
    pub fn new(kernel: &Kernel) -> Result<Self> {
        #[cfg(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "riscv32",
            target_arch = "riscv64",
            target_arch = "x86",
            target_arch = "x86_64"
        ))]
        return Self::with::<Native>(kernel);
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "riscv32",
            target_arch = "riscv64",
            target_arch = "x86",
            target_arch = "x86_64"
        )))]
        {
            let _ = kernel;
            Err(Error::Unavailable(format!("no machine code is made for {}", std::env::consts::ARCH)))
        }
    }

    fn with<M: Machine>(kernel: &Kernel) -> Result<Self> {
        if kernel.shape != Shape::Row {
            return Lives::refuse("it is not for rows");
        }
        M::supported()?;
        let lives = Lives::new::<M>(kernel)?;
        let homes = Homes::new::<M>(kernel, &lives)?;
        // Short jumps are tried first: only very long kernels need others.
        let code = [false, true].into_iter().find_map(|far| Translator::<M>::translate(kernel, &lives, &homes, far));
        match code {
            Some(code) => Ok(Self { memory: Memory::new(&code)? }),
            None => Lives::refuse("it is too long for the jumps of this processor"),
        }
    }

    /// The memory that holds the code.
    pub fn memory(&self) -> &Memory {
        &self.memory
    }

    /// The function, which is good for as long as this lives.
    pub fn function(&self) -> RowFunction {
        // SAFETY: the memory holds a function of this type for this processor,
        // which `with` wrote, and addresses of functions and of data have the
        // same size on every processor that a machine exists for.
        unsafe { std::mem::transmute::<*const u8, RowFunction>(self.memory.address()) }
    }
}
