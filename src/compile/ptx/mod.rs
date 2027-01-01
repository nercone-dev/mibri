//! PTX, the assembly language that the driver of NVIDIA's GPUs compiles.

mod memory;
mod operations;

use crate::error::{Error, Result};
use crate::ir::{Axis, Block, Kernel, Operation, Parameter, Scalar, Shape, Statement, Value};
use std::fmt::Write;

/// The registers that hold values of some types. They have no type beyond their
/// size: every instruction says what it takes the bits for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Predicate,
    /// 32 bits.
    Word,
    /// 64 bits.
    Long,
}

impl Class {
    const ALL: [Self; 3] = [Self::Predicate, Self::Word, Self::Long];

    const fn of(scalar: Scalar) -> Self {
        match scalar {
            Scalar::Bool => Self::Predicate,
            _ if scalar.bytes() == 8 => Self::Long,
            _ => Self::Word,
        }
    }

    /// The type of the registers, and of instructions that only move bits.
    const fn bits(self) -> &'static str {
        match self {
            Self::Predicate => "pred",
            Self::Word => "b32",
            Self::Long => "b64",
        }
    }

    /// What the names of registers for steps in between begin with.
    const fn letter(self) -> char {
        match self {
            Self::Predicate => 'p',
            Self::Word => 'w',
            Self::Long => 'd',
        }
    }
}

/// The labels of a loop: where `Break` goes, and where `Continue`.
#[derive(Clone, Copy)]
struct Loop {
    exit: u32,
    next: u32,
}

/// Writes a kernel of one invocation as a module with one function.
///
/// In the text `%v1` is a value, `%l1` a variable, `a1` an array and `%b1` the
/// address of the buffer of parameter 1. Integers of 8 and 16 bits are held in
/// registers of 32 bits, extended as their type says.
pub struct Writer<'a> {
    kernel: &'a Kernel,
    slots: Vec<u32>,
    /// The bytes of the block of arguments.
    bytes: usize,
    out: String,
    /// How many registers for steps in between there are, by class.
    registers: [u32; Class::ALL.len()],
    labels: u32,
    /// The loops around the statement that is being written, the innermost last.
    loops: Vec<Loop>,
}

impl<'a> Writer<'a> {
    /// The name of the function of every kernel.
    pub const ENTRY: &'static str = "mibri_kernel";

    /// The most bytes of arguments that a function takes as its parameter: 4352
    /// before PTX 8.1. The parameter of a kernel with more is the address of its
    /// block.
    pub const PARAMETER: usize = 4096;

    /// What a module begins with. NVIDIA's own assembler knows no GPU before
    /// `sm_75` any more, and later ones take what is written for earlier ones.
    const HEAD: &'static str = ".version 7.0\n.target sm_70\n.address_size 64\n";

    const AXES: [(Axis, char); 3] = [(Axis::X, 'x'), (Axis::Y, 'y'), (Axis::Z, 'z')];

    /// The text of a kernel whose checks are lowered. It depends on nothing but the
    /// kernel.
    pub fn write(kernel: &'a Kernel) -> Result<String> {
        if kernel.shape != Shape::Invocation {
            return Self::refuse("only kernels of one invocation are written as PTX");
        }
        let (slots, count) = kernel.slots();
        let mut writer = Self {
            kernel,
            slots,
            bytes: count as usize * 8,
            out: String::new(),
            registers: [0; Class::ALL.len()],
            labels: 0,
            loops: Vec::new(),
        };
        // The body first: it shows how many registers there are to declare.
        writer.start();
        writer.block(&kernel.body)?;
        writer.line("ret;");
        let body = std::mem::take(&mut writer.out);
        writer.declare();
        Ok(writer.out + &body + "}\n")
    }

    fn refuse<T>(message: impl Into<String>) -> Result<T> {
        Err(Error::Compile(message.into()))
    }

    fn line(&mut self, text: impl AsRef<str>) {
        self.out.push_str("    ");
        self.out.push_str(text.as_ref());
        self.out.push('\n');
    }

    /// A register for a step in between.
    fn register(&mut self, class: Class) -> String {
        let count = &mut self.registers[class as usize];
        *count += 1;
        format!("%{}{}", class.letter(), *count - 1)
    }

    fn value(value: Value) -> String {
        format!("%v{}", value.0)
    }

    /// The type that instructions compute with: small integers with 32 bits.
    const fn kind(scalar: Scalar) -> &'static str {
        match (scalar, scalar.is_signed()) {
            (Scalar::F32, _) => "f32",
            (Scalar::F64, _) => "f64",
            (Scalar::Bool, _) => "pred",
            (Scalar::I64, _) => "s64",
            (Scalar::U64, _) => "u64",
            (_, true) => "s32",
            (_, false) => "u32",
        }
    }

    const fn bits(scalar: Scalar) -> &'static str {
        Class::of(scalar).bits()
    }

    /// A constant as the bits of a register.
    fn literal(scalar: Scalar, bits: u64) -> String {
        let missing = 64 - scalar.bits();
        let extended = match scalar.is_signed() {
            true => ((bits << missing) as i64 >> missing) as u64,
            false => bits & scalar.mask(),
        };
        match Class::of(scalar) {
            Class::Long => format!("{extended:#x}"),
            _ => format!("{:#x}", extended as u32),
        }
    }

    /// The head of the module, and what the body refers to.
    fn declare(&mut self) {
        self.out.push_str(Self::HEAD);
        let parameter = match self.bytes > Self::PARAMETER {
            true => ".param .u64 arguments".to_owned(),
            false => format!(".param .align 8 .b8 arguments[{}]", self.bytes),
        };
        let _ = writeln!(self.out, ".visible .entry {}({parameter}) {{", Self::ENTRY);
        for (number, (scalar, length)) in self.kernel.arrays.iter().enumerate() {
            let bytes = Self::room(*scalar, *length);
            self.line(format!(".local .align 8 .b8 a{number}[{bytes}];"));
        }
        for (number, scalar) in self.kernel.types.iter().enumerate() {
            self.line(format!(".reg .{} %v{number};", Self::bits(*scalar)));
        }
        for (number, scalar) in self.kernel.locals.iter().enumerate() {
            self.line(format!(".reg .{} %l{number};", Self::bits(*scalar)));
        }
        for (number, parameter) in self.kernel.parameters.iter().enumerate() {
            if let Parameter::Buffer { .. } = parameter {
                self.line(format!(".reg .b64 %b{number};"));
            }
        }
        self.line(".reg .b64 %arguments, %id_x, %id_y, %id_z;");
        for (class, count) in Class::ALL.into_iter().zip(self.registers) {
            if count > 0 {
                self.line(format!(".reg .{} %{}<{count}>;", class.bits(), class.letter()));
            }
        }
    }

    /// Reads the lower or the upper half of a slot of the arguments, or all of it,
    /// as a value of the type `kind`.
    fn argument(&mut self, to: &str, kind: &str, slot: u32, high: bool) {
        let offset = slot * 8 + if high { 4 } else { 0 };
        match self.bytes > Self::PARAMETER {
            true => self.line(format!("ld.global.{kind} {to}, [%arguments+{offset}];")),
            false => self.line(format!("ld.param.{kind} {to}, [arguments+{offset}];")),
        }
    }

    /// The number of invocations along an axis.
    fn size(&mut self, to: &str, axis: Axis) {
        match axis {
            Axis::X => self.argument(to, "u32", 0, false),
            Axis::Y => self.argument(to, "u32", 0, true),
            Axis::Z => self.argument(to, "u32", 1, false),
        }
    }

    /// The position of the invocation, the addresses of the buffers, and the
    /// variables and arrays, which start as zero.
    fn start(&mut self) {
        if self.bytes > Self::PARAMETER {
            self.line("ld.param.u64 %arguments, [arguments];");
        }
        // With 64 bits, so that an invocation beyond the grid, which is started to
        // fill a block, is not taken for one inside.
        for ((axis, letter), (slot, high)) in Self::AXES.into_iter().zip([(2, false), (2, true), (3, false)]) {
            let id = format!("%id_{letter}");
            let [base, block, length, thread, size] = std::array::from_fn(|_| self.register(Class::Word));
            let (wide, beyond) = (self.register(Class::Long), self.register(Class::Predicate));
            self.line(format!("mov.u32 {block}, %ctaid.{letter};"));
            self.line(format!("mov.u32 {length}, %ntid.{letter};"));
            self.line(format!("mov.u32 {thread}, %tid.{letter};"));
            self.line(format!("mul.wide.u32 {id}, {block}, {length};"));
            self.line(format!("cvt.u64.u32 {wide}, {thread};"));
            self.line(format!("add.u64 {id}, {id}, {wide};"));
            self.argument(&base, "u32", slot, high);
            self.line(format!("cvt.u64.u32 {wide}, {base};"));
            self.line(format!("add.u64 {id}, {id}, {wide};"));
            self.size(&size, axis);
            self.line(format!("cvt.u64.u32 {wide}, {size};"));
            self.line(format!("setp.ge.u64 {beyond}, {id}, {wide};"));
            self.line(format!("@{beyond} ret;"));
        }
        for (number, parameter) in self.kernel.parameters.iter().enumerate() {
            if let Parameter::Buffer { .. } = parameter {
                self.argument(&format!("%b{number}"), "u64", self.slots[number], false);
            }
        }
        for (number, scalar) in self.kernel.locals.iter().enumerate() {
            self.line(format!("mov.{} %l{number}, 0;", Self::bits(*scalar)));
        }
        for (number, (scalar, length)) in self.kernel.arrays.iter().enumerate() {
            let (place, end, goes_on) =
                (self.register(Class::Long), self.register(Class::Long), self.register(Class::Predicate));
            let head = self.new_label();
            self.line(format!("mov.u64 {place}, a{number};"));
            self.line(format!("add.u64 {end}, {place}, {};", Self::room(*scalar, *length)));
            self.label(head);
            self.line(format!("st.local.b64 [{place}], 0;"));
            self.line(format!("add.u64 {place}, {place}, 8;"));
            self.line(format!("setp.lt.u64 {goes_on}, {place}, {end};"));
            self.line(format!("@{goes_on} bra L{head};"));
        }
    }

    /// The bytes of an array, which is written as numbers of 64 bits when it starts as
    /// zero. (One without elements is never reached, but has no syntax.)
    fn room(scalar: Scalar, length: u32) -> u64 {
        (length as u64 * scalar.bytes() as u64).max(1).next_multiple_of(8)
    }

    fn new_label(&mut self) -> u32 {
        self.labels += 1;
        self.labels
    }

    fn label(&mut self, label: u32) {
        let _ = writeln!(self.out, "L{label}:");
    }

    fn block(&mut self, block: &Block) -> Result<()> {
        block.iter().try_for_each(|statement| self.statement(statement))
    }

    fn statement(&mut self, statement: &Statement) -> Result<()> {
        match statement {
            Statement::Compute(value, operation) => self.operation(*value, operation)?,
            Statement::StoreLocal(local, value) => {
                let bits = Self::bits(self.kernel.scalar(*value));
                self.line(format!("mov.{bits} %l{}, {};", local.0, Self::value(*value)));
            }
            Statement::StoreElement { checked: true, .. } => {
                return Self::refuse("the checks of the kernel are not lowered");
            }
            Statement::StoreElement { array, index, value, .. } => self.store_element(*array, *index, *value),
            Statement::Store { access, value } => self.store(access, *value)?,
            Statement::If(condition, then, otherwise) => {
                let (other, end) = (self.new_label(), self.new_label());
                self.line(format!("@!{} bra L{other};", Self::value(*condition)));
                self.block(then)?;
                if !otherwise.is_empty() {
                    self.line(format!("bra L{end};"));
                }
                self.label(other);
                self.block(otherwise)?;
                self.label(end);
            }
            Statement::Loop(body) => {
                let around = Loop { next: self.new_label(), exit: self.new_label() };
                self.label(around.next);
                self.inside(around, body)?;
                self.line(format!("bra L{};", around.next));
                self.label(around.exit);
            }
            Statement::For { counter, start, end, body } => {
                let scalar = self.kernel.scalar(*counter);
                let (kind, counter) = (Self::kind(scalar), Self::value(*counter));
                let around = Loop { next: self.new_label(), exit: self.new_label() };
                let (head, goes_on) = (self.new_label(), self.register(Class::Predicate));
                self.line(format!("mov.{} {counter}, {};", Self::bits(scalar), Self::value(*start)));
                self.label(head);
                self.line(format!("setp.lt.{kind} {goes_on}, {counter}, {};", Self::value(*end)));
                self.line(format!("@!{goes_on} bra L{};", around.exit));
                self.inside(around, body)?;
                self.label(around.next);
                self.line(format!("add.{kind} {counter}, {counter}, 1;"));
                self.line(format!("bra L{head};"));
                self.label(around.exit);
            }
            Statement::Break | Statement::Continue => {
                let Some(around) = self.loops.last() else {
                    return Self::refuse("the kernel leaves a loop where there is none");
                };
                let to = if *statement == Statement::Break { around.exit } else { around.next };
                self.line(format!("bra L{to};"));
            }
            Statement::Return => self.line("ret;"),
        }
        Ok(())
    }

    /// The body of a loop.
    fn inside(&mut self, around: Loop, body: &Block) -> Result<()> {
        self.loops.push(around);
        let result = self.block(body);
        self.loops.pop();
        result
    }

    fn operation(&mut self, value: Value, operation: &Operation) -> Result<()> {
        let (scalar, to) = (self.kernel.scalar(value), &Self::value(value));
        match *operation {
            Operation::Constant(scalar, bits) => {
                self.line(format!("mov.{} {to}, {};", Self::bits(scalar), Self::literal(scalar, bits)));
            }
            Operation::Parameter(parameter) => {
                let slot = self.slots[parameter as usize];
                self.read(to, scalar, |writer, to, kind| writer.argument(to, kind, slot, false));
            }
            Operation::Length(buffer) => self.argument(to, "u32", self.slots[buffer as usize] + 1, false),
            Operation::Id(Axis::X) => self.line(format!("cvt.u32.u64 {to}, %id_x;")),
            Operation::Id(Axis::Y) => self.line(format!("cvt.u32.u64 {to}, %id_y;")),
            Operation::Id(Axis::Z) => self.line(format!("cvt.u32.u64 {to}, %id_z;")),
            Operation::Size(axis) => self.size(to, axis),
            Operation::Bound(_) => return Self::refuse("only kernels for rows have the ends of one"),
            Operation::Unary(op, a) => self.unary(to, op, a),
            Operation::Binary(op, a, b) => self.binary(to, op, a, b),
            Operation::Select(condition, a, b) => self.select(to, scalar, condition, a, b),
            Operation::Cast(a, to_scalar) => self.cast(to, a, to_scalar),
            Operation::Bitcast(a, _) => {
                self.line(format!("mov.{} {to}, {};", Self::bits(scalar), Self::value(a)));
                self.wrap(to, scalar);
            }
            Operation::Load { access, volatile, .. } => self.load(to, scalar, &access, volatile)?,
            Operation::LoadLocal(local) => self.line(format!("mov.{} {to}, %l{};", Self::bits(scalar), local.0)),
            Operation::LoadElement { checked: true, .. } => {
                return Self::refuse("the checks of the kernel are not lowered");
            }
            Operation::LoadElement { array, index, .. } => self.load_element(to, scalar, array, index),
            Operation::Atomic { op, access, value } => self.atomic(to, op, &access, value)?,
            Operation::CompareExchange { access, expected, new } => {
                self.compare_exchange(to, &access, expected, new)?;
            }
        }
        Ok(())
    }
}
