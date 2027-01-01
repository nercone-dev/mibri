use crate::error::{Error, Result};
use crate::ir::{
    Access, Arithmetic, AtomicOp, Axis, BinaryOp, Block, Bound, Kernel, Operation, Parameter, Scalar, Shape, Statement,
    UnaryOp, Value,
};
#[cfg(target_has_atomic = "64")]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicU32, Ordering};

/// A scalar in a buffer: the slot of the address, and where the scalar lies.
#[derive(Clone, Copy, Debug)]
struct Place {
    slot: u32,
    index: u32,
    displacement: i32,
    stride: u32,
    offset: u32,
    scalar: Scalar,
}

/// One step. Numbers that are no jump targets name registers.
#[derive(Clone, Copy, Debug)]
enum Step {
    Constant {
        to: u32,
        bits: u64,
    },
    /// A part of a slot of the arguments.
    Slot {
        to: u32,
        slot: u32,
        shift: u8,
        mask: u64,
    },
    /// What the call was given: the ends of the row, and its place along y and z.
    Input {
        to: u32,
        input: u8,
    },
    Copy {
        to: u32,
        from: u32,
    },
    Unary {
        op: UnaryOp,
        scalar: Scalar,
        to: u32,
        a: u32,
    },
    Binary {
        op: BinaryOp,
        scalar: Scalar,
        to: u32,
        a: u32,
        b: u32,
    },
    Select {
        to: u32,
        condition: u32,
        a: u32,
        b: u32,
    },
    Cast {
        from: Scalar,
        scalar: Scalar,
        to: u32,
        a: u32,
    },
    Load {
        to: u32,
        place: Place,
    },
    Store {
        place: Place,
        value: u32,
    },
    /// `base` is the register of the first element.
    LoadElement {
        to: u32,
        base: u32,
        index: u32,
    },
    StoreElement {
        base: u32,
        index: u32,
        value: u32,
    },
    Atomic {
        op: AtomicOp,
        to: u32,
        place: Place,
        value: u32,
    },
    CompareExchange {
        to: u32,
        place: Place,
        expected: u32,
        new: u32,
    },
    Jump(u32),
    JumpIfFalse {
        condition: u32,
        target: u32,
    },
    /// Leaves a `For` when the counter has reached the end.
    JumpIfDone {
        counter: u32,
        end: u32,
        scalar: Scalar,
        target: u32,
    },
    Increment {
        counter: u32,
        scalar: Scalar,
    },
    End,
}

/// A kernel as steps that [`Program::run`] goes through: the engine that works
/// everywhere, for kernels that nothing else compiled.
#[derive(Debug)]
pub struct Program {
    steps: Vec<Step>,
    /// One for each value, each variable and each element of an array.
    registers: usize,
}

/// The jumps of a loop that is being translated, to be filled in at its end.
#[derive(Default)]
struct Jumps {
    breaks: Vec<usize>,
    continues: Vec<usize>,
}

struct Translator<'a> {
    kernel: &'a Kernel,
    steps: Vec<Step>,
    slots: Vec<u32>,
    /// The register of the first element of each array.
    arrays: Vec<u32>,
    loops: Vec<Jumps>,
}

impl Translator<'_> {
    fn value(value: Value) -> u32 {
        value.0
    }

    fn local(&self, local: crate::ir::Local) -> u32 {
        self.kernel.types.len() as u32 + local.0
    }

    fn place(&self, access: &Access, scalar: Scalar) -> Place {
        let Parameter::Buffer { stride, .. } = self.kernel.parameters[access.buffer as usize] else {
            unreachable!("validated: the parameter is a buffer")
        };
        Place {
            slot: self.slots[access.buffer as usize],
            index: access.index.0,
            displacement: access.displacement,
            stride,
            offset: access.offset,
            scalar,
        }
    }

    fn unchecked(checked: bool) -> Result<()> {
        match checked {
            true => Err(Error::Compile("the interpreter takes kernels whose checks are lowered".to_owned())),
            false => Ok(()),
        }
    }

    fn block(&mut self, block: &Block) -> Result<()> {
        block.iter().try_for_each(|statement| self.statement(statement))
    }

    fn jump_here(&mut self, from: usize) {
        let here = self.steps.len() as u32;
        match &mut self.steps[from] {
            Step::Jump(target) | Step::JumpIfFalse { target, .. } | Step::JumpIfDone { target, .. } => *target = here,
            _ => unreachable!("only jumps are filled in"),
        }
    }

    fn statement(&mut self, statement: &Statement) -> Result<()> {
        match statement {
            Statement::Compute(value, operation) => self.operation(Self::value(*value), operation)?,
            Statement::StoreLocal(local, value) => {
                self.steps.push(Step::Copy { to: self.local(*local), from: value.0 });
            }
            Statement::StoreElement { array, index, value, checked } => {
                Self::unchecked(*checked)?;
                self.steps.push(Step::StoreElement {
                    base: self.arrays[array.0 as usize],
                    index: index.0,
                    value: value.0,
                });
            }
            Statement::Store { access, value } => {
                Self::unchecked(access.checked)?;
                let place = self.place(access, self.kernel.scalar(*value));
                self.steps.push(Step::Store { place, value: value.0 });
            }
            Statement::If(condition, then, otherwise) => {
                let test = self.steps.len();
                self.steps.push(Step::JumpIfFalse { condition: condition.0, target: 0 });
                self.block(then)?;
                if otherwise.is_empty() {
                    self.jump_here(test);
                } else {
                    let skip = self.steps.len();
                    self.steps.push(Step::Jump(0));
                    self.jump_here(test);
                    self.block(otherwise)?;
                    self.jump_here(skip);
                }
            }
            Statement::Loop(body) => {
                let head = self.steps.len() as u32;
                self.loops.push(Jumps::default());
                self.block(body)?;
                self.steps.push(Step::Jump(head));
                let jumps = self.loops.pop().expect("pushed above");
                for from in jumps.continues {
                    self.steps[from] = Step::Jump(head);
                }
                jumps.breaks.into_iter().for_each(|from| self.jump_here(from));
            }
            Statement::For { counter, start, end, body } => {
                let scalar = self.kernel.scalar(*counter);
                self.steps.push(Step::Copy { to: counter.0, from: start.0 });
                let head = self.steps.len();
                self.steps.push(Step::JumpIfDone { counter: counter.0, end: end.0, scalar, target: 0 });
                self.loops.push(Jumps::default());
                self.block(body)?;
                let jumps = self.loops.pop().expect("pushed above");
                jumps.continues.into_iter().for_each(|from| self.jump_here(from));
                self.steps.push(Step::Increment { counter: counter.0, scalar });
                self.steps.push(Step::Jump(head as u32));
                self.jump_here(head);
                jumps.breaks.into_iter().for_each(|from| self.jump_here(from));
            }
            Statement::Break | Statement::Continue | Statement::Return => {
                let jump = self.steps.len();
                self.steps.push(Step::Jump(0));
                // `Return` goes on with the next invocation of the row: the loop
                // around everything else.
                let jumps = match statement {
                    Statement::Return => self.loops.first_mut(),
                    _ => self.loops.last_mut(),
                };
                match (statement, jumps) {
                    (Statement::Break, Some(jumps)) => jumps.breaks.push(jump),
                    (_, Some(jumps)) => jumps.continues.push(jump),
                    (_, None) => self.steps[jump] = Step::End,
                }
            }
        }
        Ok(())
    }

    fn operation(&mut self, to: u32, operation: &Operation) -> Result<()> {
        let half = |slot, high: bool| Step::Slot { to, slot, shift: if high { 32 } else { 0 }, mask: u32::MAX as u64 };
        let step = match *operation {
            Operation::Constant(_, bits) => Step::Constant { to, bits },
            Operation::Parameter(parameter) => {
                let scalar = self.kernel.scalar(Value(to));
                Step::Slot { to, slot: self.slots[parameter as usize], shift: 0, mask: scalar.mask() }
            }
            Operation::Length(buffer) => half(self.slots[buffer as usize] + 1, false),
            Operation::Size(Axis::X) => half(0, false),
            Operation::Size(Axis::Y) => half(0, true),
            Operation::Size(Axis::Z) => half(1, false),
            Operation::Bound(Bound::Start) => Step::Input { to, input: 0 },
            Operation::Bound(Bound::End) => Step::Input { to, input: 1 },
            Operation::Id(Axis::Y) => Step::Input { to, input: 2 },
            Operation::Id(Axis::Z) => Step::Input { to, input: 3 },
            Operation::Id(Axis::X) => unreachable!("validated: a kernel for rows counts along x itself"),
            Operation::Unary(op, a) => Step::Unary { op, scalar: self.kernel.scalar(a), to, a: a.0 },
            Operation::Binary(op, a, b) => Step::Binary { op, scalar: self.kernel.scalar(a), to, a: a.0, b: b.0 },
            Operation::Select(condition, a, b) => Step::Select { to, condition: condition.0, a: a.0, b: b.0 },
            Operation::Cast(a, scalar) => Step::Cast { from: self.kernel.scalar(a), scalar, to, a: a.0 },
            Operation::Bitcast(a, _) => Step::Copy { to, from: a.0 },
            Operation::Load { access, scalar, .. } => {
                Self::unchecked(access.checked)?;
                Step::Load { to, place: self.place(&access, scalar) }
            }
            Operation::LoadLocal(local) => Step::Copy { to, from: self.local(local) },
            Operation::LoadElement { array, index, checked } => {
                Self::unchecked(checked)?;
                Step::LoadElement { to, base: self.arrays[array.0 as usize], index: index.0 }
            }
            Operation::Atomic { op, access, value } => {
                Self::unchecked(access.checked)?;
                Step::Atomic { op, to, place: self.place(&access, self.kernel.scalar(value)), value: value.0 }
            }
            Operation::CompareExchange { access, expected, new } => {
                Self::unchecked(access.checked)?;
                let place = self.place(&access, self.kernel.scalar(new));
                Step::CompareExchange { to, place, expected: expected.0, new: new.0 }
            }
        };
        self.steps.push(step);
        Ok(())
    }
}

impl Program {
    /// Translates a kernel for rows whose checks are lowered.
    pub fn new(kernel: &Kernel) -> Result<Self> {
        if kernel.shape != Shape::Row {
            return Err(Error::Compile("the interpreter takes kernels for rows".to_owned()));
        }
        let mut registers = kernel.types.len() as u64 + kernel.locals.len() as u64;
        let arrays = kernel.arrays.iter().map(|(_, length)| {
            let base = registers;
            registers += *length as u64;
            base as u32
        });
        let arrays = arrays.collect();
        if registers > u32::MAX as u64 {
            return Err(Error::Compile("the kernel has too many values".to_owned()));
        }
        let mut translator =
            Translator { kernel, steps: Vec::new(), slots: kernel.slots().0, arrays, loops: Vec::new() };
        translator.block(&kernel.body)?;
        translator.steps.push(Step::End);
        Ok(Self { steps: translator.steps, registers: registers as usize })
    }

    /// The address of a scalar.
    ///
    /// # Safety
    ///
    /// As [`Program::run`].
    unsafe fn address(place: &Place, arguments: *const u64, registers: &[u64]) -> *mut u8 {
        // SAFETY: the slot holds the address of a buffer, and the kernel only
        // computes indices inside of it (the caller promises both).
        unsafe {
            let base = *arguments.add(place.slot as usize) as usize as *mut u8;
            let element = (registers[place.index as usize] as usize).wrapping_add_signed(place.displacement as isize);
            base.add(element * place.stride as usize + place.offset as usize)
        }
    }

    /// # Safety
    ///
    /// As [`Program::run`].
    unsafe fn load(place: &Place, arguments: *const u64, registers: &[u64]) -> u64 {
        // SAFETY: see `address`; scalars lie at multiples of their size. The read
        // is volatile because another thread may write there: what is decided by
        // the value has to hold for the value that is used.
        unsafe {
            let address = Self::address(place, arguments, registers);
            match place.scalar.bytes() {
                1 => address.read_volatile() as u64,
                2 => address.cast::<u16>().read_volatile() as u64,
                4 => address.cast::<u32>().read_volatile() as u64,
                _ => address.cast::<u64>().read_volatile(),
            }
        }
    }

    /// # Safety
    ///
    /// As [`Program::run`].
    unsafe fn store(place: &Place, arguments: *const u64, registers: &[u64], value: u64) {
        // SAFETY: as `load`.
        unsafe {
            let address = Self::address(place, arguments, registers);
            match place.scalar.bytes() {
                1 => address.write_volatile(value as u8),
                2 => address.cast::<u16>().write_volatile(value as u16),
                4 => address.cast::<u32>().write_volatile(value as u32),
                _ => address.cast::<u64>().write_volatile(value),
            }
        }
    }

    /// An atomic operation; `change` gives the new value for an old one, or `None`
    /// to leave the element as it is.
    ///
    /// # Safety
    ///
    /// As [`Program::run`].
    unsafe fn update(
        place: &Place,
        arguments: *const u64,
        registers: &[u64],
        mut change: impl FnMut(u64) -> Option<u64>,
    ) -> Result<u64> {
        macro_rules! update {
            ($atomic:ty, $bits:ty) => {{
                // SAFETY: as `load`; the validator only lets atomic operations
                // through for scalars of 32 and 64 bits, which lie at multiples of
                // their size.
                let atomic = unsafe { <$atomic>::from_ptr(Self::address(place, arguments, registers).cast()) };
                let mut old = atomic.load(Ordering::Relaxed);
                while let Some(new) = change(old as u64) {
                    match atomic.compare_exchange_weak(old, new as $bits, Ordering::Relaxed, Ordering::Relaxed) {
                        Ok(_) => break,
                        Err(seen) => old = seen,
                    }
                }
                old as u64
            }};
        }
        Ok(match place.scalar.bytes() {
            4 => update!(AtomicU32, u32),
            #[cfg(target_has_atomic = "64")]
            8 => update!(AtomicU64, u64),
            _ => return Err(Error::Unavailable("this processor has no atomic operations of this size".to_owned())),
        })
    }

    /// Runs the invocations from `start` to below `end` along x, at `y` and `z`.
    ///
    /// # Safety
    ///
    /// `arguments` has the slots of the kernel: its buffers exist with the lengths
    /// that are given there, and are not used in other ways for as long as this
    /// runs. Where the kernel leaves out checks (`Bounds::unchecked`), its indices
    /// are inside.
    pub unsafe fn run(&self, arguments: *const u64, start: u32, end: u32, y: u32, z: u32) -> Result<()> {
        let inputs = [start as u64, end as u64, y as u64, z as u64];
        let mut registers = vec![0u64; self.registers];
        let mut at = 0;
        loop {
            let step = self.steps[at];
            at += 1;
            match step {
                Step::Constant { to, bits } => registers[to as usize] = bits,
                Step::Slot { to, slot, shift, mask } => {
                    // SAFETY: the kernel only names slots that it has.
                    registers[to as usize] = (unsafe { *arguments.add(slot as usize) } >> shift) & mask;
                }
                Step::Input { to, input } => registers[to as usize] = inputs[input as usize],
                Step::Copy { to, from } => registers[to as usize] = registers[from as usize],
                Step::Unary { op, scalar, to, a } => {
                    registers[to as usize] = Arithmetic::unary(op, scalar, registers[a as usize]).unwrap_or(0);
                }
                Step::Binary { op, scalar, to, a, b } => {
                    let (a, b) = (registers[a as usize], registers[b as usize]);
                    registers[to as usize] = Arithmetic::binary(op, scalar, a, b).unwrap_or(0);
                }
                Step::Select { to, condition, a, b } => {
                    registers[to as usize] = registers[if registers[condition as usize] != 0 { a } else { b } as usize];
                }
                Step::Cast { from, scalar, to, a } => {
                    registers[to as usize] = Arithmetic::cast(from, scalar, registers[a as usize]).unwrap_or(0);
                }
                // SAFETY: the caller's promise.
                Step::Load { to, place } => {
                    registers[to as usize] = unsafe { Self::load(&place, arguments, &registers) }
                }
                Step::Store { place, value } => {
                    // SAFETY: the caller's promise.
                    unsafe { Self::store(&place, arguments, &registers, registers[value as usize]) };
                }
                Step::LoadElement { to, base, index } => {
                    registers[to as usize] = registers[base as usize + registers[index as usize] as usize];
                }
                Step::StoreElement { base, index, value } => {
                    let element = base as usize + registers[index as usize] as usize;
                    registers[element] = registers[value as usize];
                }
                Step::Atomic { op, to, place, value } => {
                    let value = registers[value as usize];
                    let change = |old| match op {
                        AtomicOp::Add => Arithmetic::binary(BinaryOp::Add, place.scalar, old, value),
                        AtomicOp::And => Arithmetic::binary(BinaryOp::And, place.scalar, old, value),
                        AtomicOp::Or => Arithmetic::binary(BinaryOp::Or, place.scalar, old, value),
                        AtomicOp::Xor => Arithmetic::binary(BinaryOp::Xor, place.scalar, old, value),
                        AtomicOp::Min => Arithmetic::binary(BinaryOp::Min, place.scalar, old, value),
                        AtomicOp::Max => Arithmetic::binary(BinaryOp::Max, place.scalar, old, value),
                        AtomicOp::Exchange => Some(value),
                    };
                    // SAFETY: the caller's promise.
                    registers[to as usize] = unsafe { Self::update(&place, arguments, &registers, change) }?;
                }
                Step::CompareExchange { to, place, expected, new } => {
                    let (expected, new) = (registers[expected as usize], registers[new as usize]);
                    let change = |old| (old == expected).then_some(new);
                    // SAFETY: the caller's promise.
                    registers[to as usize] = unsafe { Self::update(&place, arguments, &registers, change) }?;
                }
                Step::Jump(target) => at = target as usize,
                Step::JumpIfFalse { condition, target } => {
                    if registers[condition as usize] == 0 {
                        at = target as usize;
                    }
                }
                Step::JumpIfDone { counter, end, scalar, target } => {
                    let (counter, end) = (registers[counter as usize], registers[end as usize]);
                    if Arithmetic::binary(BinaryOp::Lt, scalar, counter, end) != Some(1) {
                        at = target as usize;
                    }
                }
                Step::Increment { counter, scalar } => {
                    let counter = &mut registers[counter as usize];
                    *counter = counter.wrapping_add(1) & scalar.mask();
                }
                Step::End => return Ok(()),
            }
        }
    }
}
