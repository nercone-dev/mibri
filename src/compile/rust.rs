use crate::error::{Error, Result};
use crate::ir::{
    Access, AtomicOp, Axis, BinaryOp, Block, Bound, Kernel, Operation, Parameter, Scalar, Shape, Statement, UnaryOp,
    Value,
};
use std::fmt::Write;

/// Writes a kernel for rows as a Rust function, which the compiler of a program
/// turns into machine code together with the program.
///
/// The function has the type of [`crate::compile::RowFunction`]. On x86-64 it also
/// has a copy for processors with AVX2, and chooses when it is called.
pub struct Writer<'a> {
    kernel: &'a Kernel,
    slots: Vec<u32>,
    out: String,
    /// How many blocks are around the statement that is being written.
    depth: usize,
    /// Whether the statement that is being written stands in a `For` along the row.
    in_row: bool,
}

impl<'a> Writer<'a> {
    /// The source of a function `name` for a kernel whose checks are lowered.
    pub fn write(kernel: &'a Kernel, name: &str) -> Result<String> {
        if kernel.shape != Shape::Row {
            return Err(Error::Compile("only kernels for rows are written as Rust".to_owned()));
        }
        let mut writer = Self { kernel, slots: kernel.slots().0, out: String::new(), depth: 2, in_row: false };
        writer.start(name);
        writer.block(&kernel.body)?;
        writer.out.push_str("    }\n}\n");
        Ok(writer.out)
    }

    fn line(&mut self, text: &str) {
        let indent = self.depth * 4;
        let _ = writeln!(self.out, "{:indent$}{text}", "");
    }

    /// The function that is called, the body that it shares with its copy for
    /// AVX2, and the variables of the body.
    fn start(&mut self, name: &str) {
        let parameters = "arguments: *const u64, start: u32, end: u32, y: u32, z: u32";
        let _ = write!(
            self.out,
            "pub unsafe extern \"C\" fn {name}({parameters}) {{
    #[cfg(target_arch = \"x86_64\")]
    if std::arch::is_x86_feature_detected!(\"avx2\") {{
        #[target_feature(enable = \"avx2\")]
        unsafe fn wide({parameters}) {{
            unsafe {{ {name}_body(arguments, start, end, y, z) }}
        }}
        return unsafe {{ wide(arguments, start, end, y, z) }};
    }}
    unsafe {{ {name}_body(arguments, start, end, y, z) }}
}}

#[inline(always)]
unsafe fn {name}_body({parameters}) {{
    unsafe {{
        let slot = |number: usize| -> u64 {{ *arguments.add(number) }};
"
        );
        for (number, parameter) in self.kernel.parameters.iter().enumerate() {
            if matches!(parameter, Parameter::Buffer { .. }) {
                self.line(&format!("let b{number} = slot({}) as usize as *mut u8;", self.slots[number]));
            }
        }
        for (number, scalar) in self.kernel.locals.iter().enumerate() {
            self.line(&format!("let mut l{number}: {} = {};", scalar.name(), Self::constant(*scalar, 0)));
        }
        for (number, (scalar, length)) in self.kernel.arrays.iter().enumerate() {
            self.line(&format!("let mut a{number} = [{}; {length}];", Self::constant(*scalar, 0)));
        }
    }

    /// A constant as a literal that has exactly these bits.
    fn constant(scalar: Scalar, bits: u64) -> String {
        match scalar {
            Scalar::Bool => (bits != 0).to_string(),
            Scalar::U8 | Scalar::U16 | Scalar::U32 | Scalar::U64 => format!("{bits}{}", scalar.name()),
            Scalar::I8 => format!("{}i8", bits as i8),
            Scalar::I16 => format!("{}i16", bits as i16),
            Scalar::I32 => format!("{}i32", bits as i32),
            Scalar::I64 => format!("{}i64", bits as i64),
            Scalar::F32 => format!("f32::from_bits({bits:#x})"),
            Scalar::F64 => format!("f64::from_bits({bits:#x})"),
        }
    }

    fn value(value: Value) -> String {
        format!("v{}", value.0)
    }

    fn scalar(&self, value: Value) -> Scalar {
        self.kernel.scalar(value)
    }

    /// The bits of a value as an unsigned integer of the same size.
    fn bits(&self, value: Value) -> String {
        let scalar = self.scalar(value);
        match scalar.is_float() {
            true => format!("{}.to_bits()", Self::value(value)),
            false => format!("({} as {})", Self::value(value), scalar.unsigned().name()),
        }
    }

    /// The value of a type that an expression of bits stands for.
    fn from_bits(scalar: Scalar, bits: &str) -> String {
        match scalar.is_float() {
            true => format!("{}::from_bits({bits})", scalar.name()),
            false => format!("({bits} as {})", scalar.name()),
        }
    }

    /// A pointer to a scalar in a buffer.
    fn place(&self, access: &Access, scalar: Scalar) -> Result<String> {
        if access.checked {
            return Err(Error::Compile("the checks of the kernel are not lowered".to_owned()));
        }
        let Parameter::Buffer { stride, .. } = self.kernel.parameters[access.buffer as usize] else {
            unreachable!("validated: the parameter is a buffer")
        };
        let (buffer, index, offset) = (access.buffer, Self::value(access.index), access.offset);
        // (Plain sums and differences: the element was shown to exist, and the
        // compiler sees which elements are neighbours.)
        let element = match access.displacement {
            0 => format!("{index} as usize"),
            displacement if displacement > 0 => format!("({index} as usize + {displacement})"),
            displacement => format!("({index} as usize - {})", displacement.unsigned_abs()),
        };
        Ok(format!("(b{buffer}.add({element} * {stride} + {offset}) as *mut {})", scalar.name()))
    }

    /// An atomic integer at a place in a buffer. `signed` chooses the kind that
    /// orders as the type does.
    fn atomic(&self, access: &Access, scalar: Scalar, signed: bool) -> Result<String> {
        let kind = match (scalar.bytes(), signed) {
            (4, true) => "AtomicI32",
            (4, false) => "AtomicU32",
            (8, true) => "AtomicI64",
            (8, false) => "AtomicU64",
            _ => unreachable!("validated: atomic operations have 32 or 64 bits"),
        };
        Ok(format!("(*({} as *const core::sync::atomic::{kind}))", self.place(access, scalar)?))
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
                let (name, scalar) = (Self::value(*value), self.scalar(*value).name());
                let expression = self.operation(operation)?;
                self.line(&format!("let {name}: {scalar} = {expression};"));
            }
            Statement::StoreLocal(local, value) => self.line(&format!("l{} = {};", local.0, Self::value(*value))),
            Statement::StoreElement { array, index, value, checked } => {
                if *checked {
                    return Err(Error::Compile("the checks of the kernel are not lowered".to_owned()));
                }
                let (index, value) = (Self::value(*index), Self::value(*value));
                self.line(&format!("*a{}.get_unchecked_mut({index} as usize) = {value};", array.0));
            }
            Statement::Store { access, value } => {
                let place = self.place(access, self.scalar(*value))?;
                self.line(&format!("{place}.write({});", Self::value(*value)));
            }
            Statement::If(condition, then, otherwise) => {
                self.line(&format!("if {} {{", Self::value(*condition)));
                self.nested(then)?;
                if !otherwise.is_empty() {
                    self.line("} else {");
                    self.nested(otherwise)?;
                }
                self.line("}");
            }
            Statement::Loop(body) => {
                self.line("loop {");
                self.nested(body)?;
                self.line("}");
            }
            Statement::For { counter, start, end, body } => {
                // The loops at the top go along the row: `Return` continues them.
                let row = !self.in_row;
                let label = if row { "'row: " } else { "" };
                let (counter, start, end) = (Self::value(*counter), Self::value(*start), Self::value(*end));
                self.line(&format!("{label}for {counter} in {start}..{end} {{"));
                self.in_row = true;
                let result = self.nested(body);
                self.in_row &= !row;
                result?;
                self.line("}");
            }
            Statement::Break => self.line("break;"),
            Statement::Continue => self.line("continue;"),
            Statement::Return if self.in_row => self.line("continue 'row;"),
            Statement::Return => self.line("return;"),
        }
        Ok(())
    }

    fn operation(&self, operation: &Operation) -> Result<String> {
        let name = Self::value;
        Ok(match *operation {
            Operation::Constant(scalar, bits) => Self::constant(scalar, bits),
            Operation::Parameter(parameter) => {
                let Parameter::Value(scalar) = self.kernel.parameters[parameter as usize] else {
                    unreachable!("validated: the parameter is a value")
                };
                let bits = format!("(slot({}) as {})", self.slots[parameter as usize], scalar.unsigned().name());
                match scalar {
                    Scalar::Bool => format!("(slot({}) & 1 != 0)", self.slots[parameter as usize]),
                    _ => Self::from_bits(scalar, &bits),
                }
            }
            Operation::Length(buffer) => format!("(slot({}) as u32)", self.slots[buffer as usize] + 1),
            Operation::Size(Axis::X) => "(slot(0) as u32)".to_owned(),
            Operation::Size(Axis::Y) => "((slot(0) >> 32) as u32)".to_owned(),
            Operation::Size(Axis::Z) => "(slot(1) as u32)".to_owned(),
            Operation::Bound(Bound::Start) => "start".to_owned(),
            Operation::Bound(Bound::End) => "end".to_owned(),
            Operation::Id(Axis::Y) => "y".to_owned(),
            Operation::Id(Axis::Z) => "z".to_owned(),
            Operation::Id(Axis::X) => return Err(Error::Compile("a kernel for rows counts along x itself".to_owned())),
            Operation::Unary(op, a) => self.unary(op, a),
            Operation::Binary(op, a, b) => self.binary(op, a, b),
            Operation::Select(condition, a, b) => {
                format!("if {} {{ {} }} else {{ {} }}", name(condition), name(a), name(b))
            }
            Operation::Cast(a, to) => match self.scalar(a) {
                // Rust converts no `bool` to a float.
                Scalar::Bool if to.is_float() => format!("({} as u8 as {})", name(a), to.name()),
                _ => format!("({} as {})", name(a), to.name()),
            },
            Operation::Bitcast(a, to) => Self::from_bits(to, &self.bits(a)),
            Operation::Load { access, scalar, volatile } => {
                let read = if volatile { "read_volatile" } else { "read" };
                format!("{}.{read}()", self.place(&access, scalar)?)
            }
            Operation::LoadLocal(local) => format!("l{}", local.0),
            Operation::LoadElement { checked: true, .. } => {
                return Err(Error::Compile("the checks of the kernel are not lowered".to_owned()));
            }
            Operation::LoadElement { array, index, .. } => {
                format!("*a{}.get_unchecked({} as usize)", array.0, name(index))
            }
            Operation::Atomic { op, access, value } => {
                let scalar = self.scalar(value);
                let method = match op {
                    AtomicOp::Add => "fetch_add",
                    AtomicOp::And => "fetch_and",
                    AtomicOp::Or => "fetch_or",
                    AtomicOp::Xor => "fetch_xor",
                    AtomicOp::Min => "fetch_min",
                    AtomicOp::Max => "fetch_max",
                    AtomicOp::Exchange => "swap",
                };
                let atomic = self.atomic(&access, scalar, scalar.is_signed())?;
                format!("{atomic}.{method}({}, core::sync::atomic::Ordering::Relaxed)", name(value))
            }
            Operation::CompareExchange { access, expected, new } => {
                let scalar = self.scalar(new);
                let atomic = self.atomic(&access, scalar, false)?;
                let order = "core::sync::atomic::Ordering::Relaxed";
                let exchange = format!(
                    "match {atomic}.compare_exchange({}, {}, {order}, {order}) {{ Ok(old) | Err(old) => old }}",
                    self.bits(expected),
                    self.bits(new)
                );
                Self::from_bits(scalar, &format!("({exchange})"))
            }
        })
    }

    fn unary(&self, op: UnaryOp, a: Value) -> String {
        let (scalar, a) = (self.scalar(a), Self::value(a));
        let (float, kind) = (scalar.is_float(), scalar.name());
        match op {
            UnaryOp::Neg if float => format!("-{a}"),
            UnaryOp::Neg => format!("{a}.wrapping_neg()"),
            UnaryOp::Not => format!("!{a}"),
            UnaryOp::Abs if float => format!("{a}.abs()"),
            UnaryOp::Abs => format!("{a}.wrapping_abs()"),
            UnaryOp::Sqrt => format!("{a}.sqrt()"),
            UnaryOp::Floor => format!("{a}.floor()"),
            UnaryOp::Ceil => format!("{a}.ceil()"),
            UnaryOp::Trunc => format!("{a}.trunc()"),
            UnaryOp::RoundEven => format!("{a}.round_ties_even()"),
            UnaryOp::CountOnes => format!("({a}.count_ones() as {kind})"),
            UnaryOp::LeadingZeros => format!("({a}.leading_zeros() as {kind})"),
            UnaryOp::TrailingZeros => format!("({a}.trailing_zeros() as {kind})"),
        }
    }

    fn binary(&self, op: BinaryOp, a: Value, b: Value) -> String {
        let scalar = self.scalar(a);
        let (a, b) = (Self::value(a), Self::value(b));
        let symbol = |symbol: &str| format!("{a} {symbol} {b}");
        let wrapping = |method: &str, symbol: &str| match scalar.is_float() {
            true => format!("{a} {symbol} {b}"),
            false => format!("{a}.wrapping_{method}({b})"),
        };
        match op {
            BinaryOp::Add => wrapping("add", "+"),
            BinaryOp::Sub => wrapping("sub", "-"),
            BinaryOp::Mul => wrapping("mul", "*"),
            BinaryOp::Div if scalar.is_float() => symbol("/"),
            BinaryOp::Div => format!("if {b} == 0 {{ 0 }} else {{ {a}.wrapping_div({b}) }}"),
            BinaryOp::Rem => format!("if {b} == 0 {{ 0 }} else {{ {a}.wrapping_rem({b}) }}"),
            BinaryOp::And => symbol("&"),
            BinaryOp::Or => symbol("|"),
            BinaryOp::Xor => symbol("^"),
            BinaryOp::Shl => format!("{a}.wrapping_shl({b} as u32)"),
            BinaryOp::Shr => format!("{a}.wrapping_shr({b} as u32)"),
            // Not `f32::min`: it leaves open which of two zeros comes out.
            BinaryOp::Min if scalar.is_float() => format!("if {b} < {a} || {a} != {a} {{ {b} }} else {{ {a} }}"),
            BinaryOp::Max if scalar.is_float() => format!("if {b} > {a} || {a} != {a} {{ {b} }} else {{ {a} }}"),
            BinaryOp::Min => format!("{a}.min({b})"),
            BinaryOp::Max => format!("{a}.max({b})"),
            BinaryOp::Eq => symbol("=="),
            BinaryOp::Ne => symbol("!="),
            BinaryOp::Lt => symbol("<"),
            BinaryOp::Le => symbol("<="),
        }
    }
}
