//! Kernels as source in a language of the family of C++, which the driver of a
//! device compiles.

mod dialect;

pub use dialect::Dialect;

use crate::error::{Error, Result};
use crate::ir::{
    Access, Axis, BinaryOp, Block, Kernel, Operation, Parameter, Scalar, Shape, Statement, UnaryOp, Value,
};
use std::fmt::Write;

/// Writes a kernel of one invocation as a function in a [`Dialect`].
///
/// In the source `v1` is a value, `l1` a variable, `a1` an array and `b1` the
/// buffer of parameter 1. Integers are computed as unsigned ones of at least 32
/// bits and then cut to their type: C leaves open what signed ones do beyond
/// their limits, and computes with small ones as `int`.
pub struct Writer<'a> {
    kernel: &'a Kernel,
    dialect: Dialect,
    slots: Vec<u32>,
    out: String,
    /// How many blocks are around the statement that is being written.
    depth: usize,
}

impl<'a> Writer<'a> {
    /// The name of the function of every kernel.
    pub const ENTRY: &'static str = "mibri_kernel";

    /// The source of a kernel whose checks are lowered. It depends on nothing but
    /// the kernel and the dialect.
    pub fn write(kernel: &'a Kernel, dialect: Dialect) -> Result<String> {
        let mut writer = Self { kernel, dialect, slots: kernel.slots().0, out: String::new(), depth: 1 };
        writer.check()?;
        writer.start();
        writer.block(&kernel.body)?;
        writer.out.push_str("}\n");
        Ok(writer.out)
    }

    /// The kernel in the Metal Shading Language.
    pub fn msl(kernel: &'a Kernel) -> Result<String> {
        Self::write(kernel, Dialect::MSL)
    }

    /// The kernel in the C++ of HIP.
    pub fn hip(kernel: &'a Kernel) -> Result<String> {
        Self::write(kernel, Dialect::HIP)
    }

    fn refuse<T>(message: impl Into<String>) -> Result<T> {
        Err(Error::Compile(message.into()))
    }

    /// Refuses what the dialect cannot say at all.
    fn check(&self) -> Result<()> {
        if self.kernel.shape != Shape::Invocation {
            return Self::refuse("only kernels of one invocation are written as C++");
        }
        let buffers =
            self.kernel.parameters.iter().filter(|parameter| matches!(parameter, Parameter::Buffer { .. })).count();
        if buffers > self.dialect.target().buffers as usize {
            return Self::refuse(format!(
                "the kernel takes {buffers} buffers, and the language {}",
                self.dialect.target().buffers
            ));
        }
        let arrays = self.kernel.arrays.iter().map(|(scalar, _)| scalar);
        let mut scalars = self.kernel.types.iter().chain(&self.kernel.locals).chain(arrays);
        if !self.dialect.target().float64 && scalars.any(|scalar| *scalar == Scalar::F64) {
            return Self::refuse("the language has no f64");
        }
        Ok(())
    }

    fn line(&mut self, text: &str) {
        let indent = self.depth * 4;
        let _ = writeln!(self.out, "{:indent$}{text}", "");
    }

    fn name(&self, scalar: Scalar) -> &'static str {
        self.dialect.scalar(scalar)
    }

    /// One half of a slot of the arguments, as an integer of 64 bits.
    fn half(&self, slot: u32, high: bool) -> String {
        match high {
            true => format!("(arguments[{slot}] >> 32)"),
            false => format!("(arguments[{slot}] & 4294967295{})", self.dialect.suffix()),
        }
    }

    /// The number of invocations along an axis, as an integer of 64 bits.
    fn size(&self, axis: Axis) -> String {
        match axis {
            Axis::X => self.half(0, false),
            Axis::Y => self.half(0, true),
            Axis::Z => self.half(1, false),
        }
    }

    /// The definitions, the function, the position of the invocation, and the
    /// variables.
    fn start(&mut self) {
        self.out.push_str(self.dialect.prelude());
        self.out.push('\n');
        self.out.push_str(&self.dialect.head(Self::ENTRY, self.kernel));
        // With 64 bits, so that an invocation beyond the grid, which a device may
        // start to fill a group, is not taken for one inside.
        let long = self.name(Scalar::U64);
        let bases = [self.half(2, false), self.half(2, true), self.half(3, false)];
        for ((axis, letter), base) in [(Axis::X, 'x'), (Axis::Y, 'y'), (Axis::Z, 'z')].into_iter().zip(bases) {
            self.line(&format!("const {long} id_{letter} = {base} + {};", self.dialect.position(axis)));
        }
        let (x, y, z) = (self.size(Axis::X), self.size(Axis::Y), self.size(Axis::Z));
        self.line(&format!("if (id_x >= {x} || id_y >= {y} || id_z >= {z}) return;"));
        for (number, scalar) in self.kernel.locals.iter().enumerate() {
            self.line(&format!("{} l{number} = {};", self.name(*scalar), self.constant(*scalar, 0)));
        }
        // With zeros: a load that was checked reads element 0 before anything was
        // stored, and C++ gives that no meaning.
        for (number, (scalar, length)) in self.kernel.arrays.iter().enumerate() {
            self.line(&format!("{} a{number}[{length}] = {{}};", self.name(*scalar)));
        }
    }

    /// A constant as a literal that has exactly these bits.
    fn constant(&self, scalar: Scalar, bits: u64) -> String {
        let name = self.name(scalar);
        match scalar {
            Scalar::Bool => (bits != 0).to_string(),
            Scalar::F32 if f32::from_bits(bits as u32).is_finite() => format!("{:?}f", f32::from_bits(bits as u32)),
            Scalar::F32 => self.dialect.bitcast(scalar, &format!("{bits}u")),
            Scalar::F64 if f64::from_bits(bits).is_finite() => format!("{:?}", f64::from_bits(bits)),
            Scalar::F64 => self.dialect.bitcast(scalar, &format!("{bits}{}", self.dialect.suffix())),
            _ if scalar.bytes() == 8 => format!("({name}){bits}{}", self.dialect.suffix()),
            _ => format!("({name}){bits}u"),
        }
    }

    /// A number as a literal of a type of floats.
    fn float(&self, scalar: Scalar, number: f64) -> String {
        match scalar {
            Scalar::F32 => self.constant(scalar, (number as f32).to_bits() as u64),
            _ => self.constant(scalar, number.to_bits()),
        }
    }

    fn value(value: Value) -> String {
        format!("v{}", value.0)
    }

    fn scalar(&self, value: Value) -> Scalar {
        self.kernel.scalar(value)
    }

    /// The unsigned integer that integers of a type are computed as.
    const fn wide(scalar: Scalar) -> Scalar {
        match scalar.bytes() {
            8 => Scalar::U64,
            _ => Scalar::U32,
        }
    }

    /// A scalar in a buffer, which is seen as elements of the type `element`.
    fn place(&self, access: &Access, scalar: Scalar, element: &str) -> Result<String> {
        if access.checked {
            return Self::refuse("the checks of the kernel are not lowered");
        }
        let Parameter::Buffer { stride, .. } = self.kernel.parameters[access.buffer as usize] else {
            unreachable!("validated: the parameter is a buffer")
        };
        // C++ gives a scalar that lies at no multiple of its size no meaning.
        let bytes = scalar.bytes();
        if !stride.is_multiple_of(bytes) || !access.offset.is_multiple_of(bytes) {
            let (name, offset) = (scalar.name(), access.offset);
            return Self::refuse(format!("a {name} at byte {offset} of elements of {stride} bytes is not aligned"));
        }
        let (pointer, long) = (self.dialect.pointer(access.buffer, element), self.name(Scalar::U64));
        let index = match access.displacement {
            0 => Self::value(access.index),
            displacement if displacement > 0 => format!("(({long}){} + {displacement})", Self::value(access.index)),
            displacement => format!("(({long}){} - {})", Self::value(access.index), displacement.unsigned_abs()),
        };
        Ok(match (stride / bytes, access.offset / bytes) {
            (1, 0) => format!("{pointer}[{index}]"),
            (step, first) => format!("{pointer}[({long}){index} * {step} + {first}]"),
        })
    }

    /// A pointer for atomic operations on an integer in a buffer.
    fn atomic_place(&self, access: &Access, scalar: Scalar) -> Result<String> {
        if scalar.bytes() == 8 && !self.dialect.target().atomic64 {
            return Self::refuse("the language has no atomic operations of 64 bits");
        }
        Ok(format!("&{}", self.place(access, scalar, self.dialect.atomic_type(scalar))?))
    }

    fn block(&mut self, block: &Block) -> Result<()> {
        block.iter().try_for_each(|statement| self.statement(statement))
    }

    fn nested(&mut self, block: &Block) -> Result<()> {
        self.depth += 1;
        let result = self.block(block);
        self.depth -= 1;
        result
    }

    fn statement(&mut self, statement: &Statement) -> Result<()> {
        match statement {
            Statement::Compute(value, operation) => {
                let (name, scalar) = (Self::value(*value), self.name(self.scalar(*value)));
                let expression = self.operation(operation)?;
                self.line(&format!("const {scalar} {name} = {expression};"));
            }
            Statement::StoreLocal(local, value) => self.line(&format!("l{} = {};", local.0, Self::value(*value))),
            Statement::StoreElement { array, index, value, checked } => {
                if *checked {
                    return Self::refuse("the checks of the kernel are not lowered");
                }
                self.line(&format!("a{}[{}] = {};", array.0, Self::value(*index), Self::value(*value)));
            }
            Statement::Store { access, value } => {
                let scalar = self.scalar(*value);
                let place = self.place(access, scalar, self.name(scalar))?;
                self.line(&format!("{place} = {};", Self::value(*value)));
            }
            Statement::If(condition, then, otherwise) => {
                self.line(&format!("if ({}) {{", Self::value(*condition)));
                self.nested(then)?;
                if !otherwise.is_empty() {
                    self.line("} else {");
                    self.nested(otherwise)?;
                }
                self.line("}");
            }
            Statement::Loop(body) => {
                self.line("while (true) {");
                // C++ lets a compiler take a loop that changes nothing for one that
                // ends, and conclude what is not true from that: that an index is
                // inside of its buffer, for one. The fence makes this loop one that
                // may go on for ever.
                if let Some(fence) = self.dialect.fence() {
                    self.depth += 1;
                    self.line(fence);
                    self.depth -= 1;
                }
                self.nested(body)?;
                self.line("}");
            }
            Statement::For { counter, start, end, body } => {
                let (scalar, counter) = (self.name(self.scalar(*counter)), Self::value(*counter));
                let (start, end) = (Self::value(*start), Self::value(*end));
                self.line(&format!("for ({scalar} {counter} = {start}; {counter} < {end}; {counter}++) {{"));
                self.nested(body)?;
                self.line("}");
            }
            Statement::Break => self.line("break;"),
            Statement::Continue => self.line("continue;"),
            Statement::Return => self.line("return;"),
        }
        Ok(())
    }

    fn operation(&self, operation: &Operation) -> Result<String> {
        let name = Self::value;
        let int = self.name(Scalar::U32);
        Ok(match *operation {
            Operation::Constant(scalar, bits) => self.constant(scalar, bits),
            Operation::Parameter(parameter) => {
                let Parameter::Value(scalar) = self.kernel.parameters[parameter as usize] else {
                    unreachable!("validated: the parameter is a value")
                };
                let slot = format!("arguments[{}]", self.slots[parameter as usize]);
                match scalar {
                    Scalar::Bool => format!("({slot} & 1{}) != 0", self.dialect.suffix()),
                    _ if scalar.is_float() => {
                        self.dialect.bitcast(scalar, &format!("({}){slot}", self.name(scalar.unsigned())))
                    }
                    _ => format!("({}){slot}", self.name(scalar)),
                }
            }
            Operation::Length(buffer) => format!("({int}){}", self.half(self.slots[buffer as usize] + 1, false)),
            Operation::Id(Axis::X) => format!("({int})id_x"),
            Operation::Id(Axis::Y) => format!("({int})id_y"),
            Operation::Id(Axis::Z) => format!("({int})id_z"),
            Operation::Size(axis) => format!("({int}){}", self.size(axis)),
            Operation::Bound(_) => return Self::refuse("only kernels for rows have the ends of one"),
            Operation::Unary(op, a) => self.unary(op, a),
            Operation::Binary(op, a, b) => self.binary(op, a, b),
            Operation::Select(condition, a, b) => format!("{} ? {} : {}", name(condition), name(a), name(b)),
            Operation::Cast(a, to) => self.cast(a, to),
            Operation::Bitcast(a, to) => match self.scalar(a).is_float() || to.is_float() {
                true => self.dialect.bitcast(to, &name(a)),
                // Between integers the conversion keeps the bits.
                false => format!("({}){}", self.name(to), name(a)),
            },
            Operation::Load { access, scalar, volatile: false } => self.place(&access, scalar, self.name(scalar))?,
            Operation::Load { access, scalar, volatile: true } => {
                self.place(&access, scalar, &format!("volatile {}", self.name(scalar)))?
            }
            Operation::LoadLocal(local) => format!("l{}", local.0),
            Operation::LoadElement { checked: true, .. } => {
                return Self::refuse("the checks of the kernel are not lowered");
            }
            Operation::LoadElement { array, index, .. } => format!("a{}[{}]", array.0, name(index)),
            Operation::Atomic { op, access, value } => {
                let place = self.atomic_place(&access, self.scalar(value))?;
                self.dialect.atomic(op, &place, &name(value))
            }
            Operation::CompareExchange { access, expected, new } => {
                // Floats are exchanged as their bits, which is what is compared.
                let scalar = self.scalar(new);
                let bits = |value: Value| match scalar.is_float() {
                    true => self.dialect.bitcast(scalar.unsigned(), &name(value)),
                    false => name(value),
                };
                let place = self.atomic_place(&access, if scalar.is_float() { scalar.unsigned() } else { scalar })?;
                let old = format!("mibri_compare_exchange({place}, {}, {})", bits(expected), bits(new));
                match scalar.is_float() {
                    true => self.dialect.bitcast(scalar, &old),
                    false => old,
                }
            }
        })
    }

    fn unary(&self, op: UnaryOp, a: Value) -> String {
        let (scalar, a) = (self.scalar(a), Self::value(a));
        let (kind, wide) = (self.name(scalar), self.name(Self::wide(scalar)));
        let negative = format!("({kind})(({wide})0 - ({wide}){a})");
        match op {
            UnaryOp::Neg if scalar.is_float() => format!("-{a}"),
            UnaryOp::Neg => negative,
            UnaryOp::Not if scalar == Scalar::Bool => format!("!{a}"),
            UnaryOp::Not => format!("({kind})~({wide}){a}"),
            UnaryOp::Abs if !scalar.is_float() => format!("{a} < 0 ? {negative} : {a}"),
            UnaryOp::Abs | UnaryOp::Sqrt | UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Trunc | UnaryOp::RoundEven => {
                format!("{}({a})", self.dialect.function(op))
            }
            // Counted in the unsigned type, whose width is that of the operand.
            UnaryOp::CountOnes | UnaryOp::LeadingZeros | UnaryOp::TrailingZeros => {
                format!("({kind}){}(({}){a})", self.dialect.function(op), self.name(scalar.unsigned()))
            }
        }
    }

    fn binary(&self, op: BinaryOp, a: Value, b: Value) -> String {
        let scalar = self.scalar(a);
        let (a, b) = (Self::value(a), Self::value(b));
        let (kind, wide) = (self.name(scalar), self.name(Self::wide(scalar)));
        let float = scalar.is_float();
        let symbol = |symbol: &str| format!("{a} {symbol} {b}");
        let cut = |symbol: &str| format!("({kind})({a} {symbol} {b})");
        let wrapping = |symbol: &str| match float {
            true => format!("{a} {symbol} {b}"),
            false => format!("({kind})(({wide}){a} {symbol} ({wide}){b})"),
        };
        let distance = format!("({b} & {})", scalar.bits() - 1);
        match op {
            BinaryOp::Add => wrapping("+"),
            BinaryOp::Sub if float => self.dialect.subtract(&a, &b),
            BinaryOp::Sub => wrapping("-"),
            BinaryOp::Mul => wrapping("*"),
            BinaryOp::Div if float => symbol("/"),
            BinaryOp::Div | BinaryOp::Rem => self.divide(op == BinaryOp::Rem, scalar, &a, &b),
            BinaryOp::And if scalar == Scalar::Bool => symbol("&&"),
            BinaryOp::Or if scalar == Scalar::Bool => symbol("||"),
            BinaryOp::Xor if scalar == Scalar::Bool => symbol("!="),
            BinaryOp::And => cut("&"),
            BinaryOp::Or => cut("|"),
            BinaryOp::Xor => cut("^"),
            BinaryOp::Shl => format!("({kind})(({wide}){a} << {distance})"),
            BinaryOp::Shr => format!("({kind})({a} >> {distance})"),
            // Not `fmin`: it leaves open which of two zeros comes out. And two zeros
            // are told by their bits: compilers make the instruction for the lesser
            // number of the rest, which takes -0 for less than +0.
            BinaryOp::Min | BinaryOp::Max if float => {
                let bits = |value: &str| self.dialect.bitcast(scalar.unsigned(), value);
                let symbol = if op == BinaryOp::Min { "<" } else { ">" };
                format!("(({} | {}) << 1) == 0 ? {a} : {b} {symbol} {a} || {a} != {a} ? {b} : {a}", bits(&a), bits(&b))
            }
            BinaryOp::Min => format!("{b} < {a} ? {b} : {a}"),
            BinaryOp::Max => format!("{b} > {a} ? {b} : {a}"),
            BinaryOp::Eq => symbol("=="),
            BinaryOp::Ne => symbol("!="),
            BinaryOp::Lt => symbol("<"),
            BinaryOp::Le => symbol("<="),
        }
    }

    /// The quotient or the remainder of two integers.
    ///
    /// What the definition gives where C++ gives nothing comes out of a division
    /// that C++ does define, with other operands. Choosing between the result and
    /// a constant afterwards is not enough: Apple's compiler takes such a choice
    /// away where it can see through it.
    fn divide(&self, remainder: bool, scalar: Scalar, a: &str, b: &str) -> String {
        let (kind, wide) = (self.name(scalar), self.name(Self::wide(scalar)));
        let (zero, one) = (self.constant(scalar, 0), self.constant(scalar, 1));
        // Zero divides nothing, and -1 the least number to what the type lacks.
        let undefined = if scalar.is_signed() { format!("{b} == 0 || {b} == -1") } else { format!("{b} == 0") };
        let divisor = format!("({undefined} ? {one} : {b})");
        // Anything has the remainder zero by one. The quotient by one is the
        // dividend: zero for a divisor of zero, and the negative for one of -1.
        let dividend = match (remainder, scalar.is_signed()) {
            (true, _) => a.to_owned(),
            (false, true) => format!("({b} == 0 ? {zero} : {b} == -1 ? ({kind})(({wide})0 - ({wide}){a}) : {a})"),
            (false, false) => format!("({b} == 0 ? {zero} : {a})"),
        };
        self.dialect.divide(scalar, remainder, &dividend, &divisor)
    }

    fn cast(&self, a: Value, to: Scalar) -> String {
        let (from, a) = (self.scalar(a), Self::value(a));
        let kind = self.name(to);
        if !(from.is_float() && to.is_integer()) {
            return format!("({kind}){a}");
        }
        // As Rust's `as`: C++ gives a float outside of the integers of the type no
        // meaning. The limits are powers of two, which every float type has exactly.
        let sign = to.is_signed() as u32;
        let limit = 2f64.powi((to.bits() - sign) as i32);
        let low = self.float(from, if to.is_signed() { -limit } else { 0.0 });
        let high = self.float(from, limit);
        let (least, most) = (self.constant(to, to.mask() & !(to.mask() >> sign)), self.constant(to, to.mask() >> sign));
        let zero = self.constant(to, 0);
        format!("{a} != {a} ? {zero} : {a} <= {low} ? {least} : {a} >= {high} ? {most} : ({kind}){a}")
    }
}
