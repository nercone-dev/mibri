//! Kernels in the WebGPU Shading Language.

mod gather;

use crate::error::{Error, Result};
use crate::ir::{Access, Array, AtomicOp, Axis, BinaryOp, Block, Blocks, Kernel, Operation, Parameter, Scalar, Shape, Statement, Target, UnaryOp, Value};
use gather::Gather;
use std::collections::HashMap;
use std::fmt::Write;

/// What the words of a binding are declared as.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Words {
    /// Plain words.
    Plain,
    /// Words with atomic operations. WGSL has these for a whole binding or not at all.
    Atomic,
    /// The same as signed integers, for which `atomicMin` and `atomicMax` differ.
    Signed,
}

/// A binding of the module: the memory of one buffer, or of several parameters
/// whose buffers share it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Binding {
    words: Words,
    writable: bool,
}

/// Writes a kernel of one invocation as a module in WGSL.
///
/// In the source `v1` is a value, `l1` a variable, `a1` an array, `m1` the memory
/// of a binding and `o1` where the buffer of parameter 1 begins in it. Integers of
/// 8 and 16 bits are computed as ones of 32 bits and then cut to their type, and
/// those of 64 bits are two words.
pub struct Writer<'a> {
    kernel: &'a Kernel,
    /// The binding of each parameter that is a buffer.
    places: Vec<u32>,
    bindings: Vec<Binding>,
    slots: Vec<u32>,
    /// The bits of the values that are constants.
    known: HashMap<Value, u64>,
    out: String,
    depth: usize,
}

impl Writer<'_> {
    /// The name of the function of every kernel.
    pub const ENTRY: &'static str = "mibri_kernel";

    /// The binding of the first buffer. The one before it is the block of arguments.
    pub const BUFFERS: u32 = 1;

    /// The most bytes of arguments: what every device binds as a uniform.
    pub const ARGUMENTS: u32 = 1 << 16;

    /// What kernels in this language can use on a device that binds as many
    /// buffers.
    ///
    /// WGSL promises room for 8 KiB of variables in a function.
    pub const fn target(buffers: u32) -> Target {
        Target { buffers, arrays: 1 << 13, ..Target::gpu(false, false) }
    }

    /// The module of a kernel whose checks are lowered, for buffers that each have
    /// memory of their own.
    pub fn write(kernel: &Kernel) -> Result<String> {
        let buffers = kernel.parameters.iter().filter(|parameter| matches!(parameter, Parameter::Buffer { .. }));
        let own: Vec<u32> = (0..).zip(buffers).map(|(number, _)| number).collect();
        Self::write_shared(kernel, &own)
    }

    /// The module of a kernel for buffers that may lie in the same memory:
    /// `memories` numbers that of each buffer, from zero on. WebGPU binds no memory
    /// twice where a kernel writes to it, so those with one number get one binding.
    pub fn write_shared(kernel: &Kernel, memories: &[u32]) -> Result<String> {
        if kernel.shape != Shape::Invocation {
            return Self::refuse("only kernels of one invocation are written as WGSL");
        }
        let mut kernel = kernel.clone();
        Gather::run(&mut kernel);
        let mut given = memories.iter();
        let places = kernel.parameters.iter().map(|parameter| match parameter {
            Parameter::Buffer { .. } => given.next().copied(),
            Parameter::Value(_) => Some(0),
        });
        let missing = || Error::Invalid("not every buffer of the kernel has a memory".to_owned());
        let places: Vec<u32> = places.collect::<Option<_>>().ok_or_else(missing)?;
        let bindings = Self::bindings(&kernel, &places);
        let mut known = HashMap::new();
        Blocks::each(&kernel.body, &mut |statement| {
            if let Statement::Compute(value, Operation::Constant(_, bits)) = statement {
                known.insert(*value, *bits);
            }
        });
        let mut writer = Writer { kernel: &kernel, places, bindings, slots: kernel.slots().0, known, out: String::new(), depth: 1 };
        writer.check()?;
        writer.start();
        writer.block(&kernel.body)?;
        writer.out.push_str("}\n");
        Ok(writer.out)
    }

    /// Which bindings of a kernel are written to: what WebGPU asks for when it
    /// makes the layout of a pipeline.
    pub fn writable(kernel: &Kernel, memories: &[u32]) -> Vec<bool> {
        let mut writable = vec![false; memories.iter().max().map_or(0, |last| *last as usize + 1)];
        let buffers = kernel.parameters.iter().filter_map(|parameter| match parameter {
            Parameter::Buffer { writable, .. } => Some(*writable),
            Parameter::Value(_) => None,
        });
        memories.iter().zip(buffers).for_each(|(memory, buffer)| writable[*memory as usize] |= buffer);
        writable
    }

    fn refuse<T>(message: impl Into<String>) -> Result<T> {
        Err(Error::Compile(message.into()))
    }

    /// Whether the kernel counts in integers of 64 bits anywhere.
    fn has_long(&self) -> bool {
        let arrays = self.kernel.arrays.iter().map(|(scalar, _)| scalar);
        self.kernel.types.iter().chain(&self.kernel.locals).chain(arrays).any(|scalar| scalar.bytes() == 8)
    }

    fn check(&self) -> Result<()> {
        let arrays = self.kernel.arrays.iter().map(|(scalar, _)| scalar);
        if self.kernel.types.iter().chain(&self.kernel.locals).chain(arrays).any(|scalar| *scalar == Scalar::F64) {
            return Self::refuse("WGSL has no f64");
        }
        // (Small elements are declared as words.)
        let bytes: u64 = self.kernel.arrays.iter().map(|(scalar, length)| scalar.bytes().max(4) as u64 * *length as u64).sum();
        let most = Self::target(0).arrays;
        if bytes > most as u64 {
            return Self::refuse(format!("the arrays of the kernel take {bytes} bytes in WGSL, where elements have at least 4, and WebGPU promises {most}"));
        }
        let slots = self.kernel.slots().1;
        if slots > Self::ARGUMENTS / 8 {
            return Self::refuse(format!("the kernel has {slots} slots of arguments, and WebGPU takes {}", Self::ARGUMENTS / 8));
        }
        Ok(())
    }

    /// The stride and whether the buffer of a parameter is written to.
    fn buffer(kernel: &Kernel, number: u32) -> (u32, bool) {
        match kernel.parameters[number as usize] {
            Parameter::Buffer { stride, writable } => (stride, writable),
            Parameter::Value(_) => unreachable!("validated: the parameter is a buffer"),
        }
    }

    fn bindings(kernel: &Kernel, places: &[u32]) -> Vec<Binding> {
        let buffers = || places.iter().zip(&kernel.parameters).filter(|(_, parameter)| matches!(parameter, Parameter::Buffer { .. }));
        let count = buffers().map(|(place, _)| *place as usize + 1).max().unwrap_or(0);
        let mut bindings = vec![Binding { words: Words::Plain, writable: false }; count];
        for (place, parameter) in buffers() {
            bindings[*place as usize].writable |= matches!(parameter, Parameter::Buffer { writable: true, .. });
        }
        let mut atomic = vec![false; count];
        // Signed and unsigned uses of `atomicMin` and `atomicMax`.
        let mut ordered = vec![[false; 2]; count];
        Self::atomic_places(kernel, &kernel.body, &mut |buffer, order| {
            let place = places[buffer as usize] as usize;
            atomic[place] = true;
            if let Some(signed) = order {
                ordered[place][signed as usize] = true;
            }
        });
        for ((binding, atomic), ordered) in bindings.iter_mut().zip(atomic).zip(ordered) {
            binding.words = match (atomic, ordered) {
                (false, _) => Words::Plain,
                (true, [false, true]) => Words::Signed,
                (true, _) => Words::Atomic,
            };
        }
        bindings
    }

    /// Calls `visit` for each access that takes an atomic operation: with the buffer,
    /// and for `Min` and `Max` with whether the integers have a sign.
    fn atomic_places(kernel: &Kernel, block: &Block, visit: &mut impl FnMut(u32, Option<bool>)) {
        let mut at = 0;
        while let Some(statement) = block.get(at) {
            let whole = Self::whole(kernel, &block[at..]);
            match statement {
                Statement::Store { access, value } if whole.is_none() && kernel.scalar(*value).bytes() < 4 => visit(access.buffer, None),
                Statement::Compute(_, Operation::Atomic { op, access, value }) => {
                    let ordered = matches!(op, AtomicOp::Min | AtomicOp::Max);
                    visit(access.buffer, ordered.then(|| kernel.scalar(*value).is_signed()));
                }
                Statement::Compute(_, Operation::CompareExchange { access, .. }) => visit(access.buffer, None),
                _ => {}
            }
            statement.blocks().for_each(|inner| Self::atomic_places(kernel, inner, visit));
            at += whole.unwrap_or(1);
        }
    }

    /// The number of stores that a block begins with and that fill one word, if
    /// they are of parts of it. Each part is stored once, in any order.
    fn whole(kernel: &Kernel, block: &[Statement]) -> Option<usize> {
        let Some(Statement::Store { access: first, .. }) = block.first() else { return None };
        if !Self::buffer(kernel, first.buffer).0.is_multiple_of(4) {
            return None;
        }
        let word = Access { offset: first.offset / 4 * 4, ..*first };
        let mut filled = 0u32;
        for (count, statement) in (1..).zip(block) {
            let Statement::Store { access, value } = statement else { return None };
            let bytes = kernel.scalar(*value).bytes();
            let part = (1u32 << bytes) - 1;
            let part = part << (access.offset % 4);
            if bytes > 2 || (Access { offset: access.offset / 4 * 4, ..*access }) != word || part > 15 || filled & part != 0 {
                return None;
            }
            filled |= part;
            if filled == 15 {
                return Some(count);
            }
        }
        None
    }

    fn line(&mut self, text: &str) {
        let indent = self.depth * 4;
        let _ = writeln!(self.out, "{:indent$}{text}", "");
    }

    /// The type that values of a type are computed as.
    const fn name(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool => "bool",
            Scalar::U8 | Scalar::U16 | Scalar::U32 => "u32",
            Scalar::I8 | Scalar::I16 | Scalar::I32 => "i32",
            Scalar::U64 | Scalar::I64 => "vec2<u32>",
            Scalar::F32 | Scalar::F64 => "f32",
        }
    }

    /// One half of a slot of the arguments.
    fn half(slot: u32, high: bool) -> String {
        format!("arguments[{}][{}]", slot / 2, slot % 2 * 2 + high as u32)
    }

    fn size(axis: Axis) -> String {
        match axis {
            Axis::X => Self::half(0, false),
            Axis::Y => Self::half(0, true),
            Axis::Z => Self::half(1, false),
        }
    }

    fn start(&mut self) {
        self.out.push_str(include_str!("prelude.wgsl"));
        if self.has_long() {
            self.out.push('\n');
            self.out.push_str(include_str!("long.wgsl"));
        }
        let slots = self.kernel.slots().1;
        let _ = writeln!(self.out, "\n@group(0) @binding(0) var<uniform> arguments: array<vec4<u32>, {}>;", slots.div_ceil(2));
        for (number, binding) in (0..).zip(&self.bindings) {
            let mode = if binding.writable { "read_write" } else { "read" };
            let words = match binding.words {
                Words::Plain => "u32",
                Words::Atomic => "atomic<u32>",
                Words::Signed => "atomic<i32>",
            };
            let _ = writeln!(self.out, "@group(0) @binding({}) var<storage, {mode}> m{number}: array<{words}>;", number + Self::BUFFERS);
        }
        self.out.push_str("\noverride width: u32 = 1;\noverride height: u32 = 1;\noverride depth: u32 = 1;\n\n");
        self.out.push_str("@compute @workgroup_size(width, height, depth)\n");
        let _ = writeln!(self.out, "fn {}(@builtin(global_invocation_id) position: vec3<u32>) {{", Self::ENTRY);
        let bases = [Self::half(2, false), Self::half(2, true), Self::half(3, false)];
        for ((axis, letter), base) in [(Axis::X, 'x'), (Axis::Y, 'y'), (Axis::Z, 'z')].into_iter().zip(bases) {
            // A group may reach beyond the grid. (The size is greater than the base. The
            // sum could wrap around to a position inside.)
            self.line(&format!("if position.{letter} >= {} - {base} {{ return; }}", Self::size(axis)));
            self.line(&format!("let id_{letter} = {base} + position.{letter};"));
        }
        // (The halves of the slots of the header that nothing uses.)
        self.line(&format!("let unknown = {};", Self::half(1, true)));
        self.line(&format!("let unknown_operand = {};", Self::half(3, true)));
        for number in 0..self.kernel.parameters.len() as u32 {
            if let Parameter::Buffer { .. } = self.kernel.parameters[number as usize] {
                self.line(&format!("let o{number} = {};", Self::half(self.slots[number as usize], false)));
            }
        }
        // (WGSL gives variables zeros.)
        for (number, scalar) in self.kernel.locals.iter().enumerate() {
            self.line(&format!("var l{number}: {};", Self::name(*scalar)));
        }
        for (number, (scalar, length)) in self.kernel.arrays.iter().enumerate() {
            self.line(&format!("var a{number}: array<{}, {length}>;", Self::name(*scalar)));
        }
    }

    /// A constant as a literal that has exactly these bits.
    fn constant(scalar: Scalar, bits: u64) -> String {
        let signed = |shift: u32| ((bits << shift) as i64) >> shift;
        match scalar {
            Scalar::Bool => (bits != 0).to_string(),
            Scalar::U8 | Scalar::U16 | Scalar::U32 => format!("{}u", bits & scalar.mask()),
            // (The least integer has no literal: a minus is an operation.)
            Scalar::I8 | Scalar::I16 | Scalar::I32 => format!("bitcast<i32>({}u)", signed(64 - scalar.bits()) as u32),
            Scalar::U64 | Scalar::I64 => format!("vec2<u32>({}u, {}u)", bits as u32, (bits >> 32) as u32),
            // A constant that is infinite or a NaN is an error, and the sign of zero is one
            // that compilers forget. So these are computed with a number that they do not
            // know.
            _ if f32::from_bits(bits as u32).is_finite() && bits & 0x7fff_ffff != 0 => format!("bitcast<f32>({}u)", bits as u32),
            _ => format!("bitcast<f32>({}u ^ unknown)", bits as u32),
        }
    }

    fn value(value: Value) -> String {
        format!("v{}", value.0)
    }

    fn scalar(&self, value: Value) -> Scalar {
        self.kernel.scalar(value)
    }

    /// An integer of 32 bits cut to the width of a type.
    fn cut(scalar: Scalar, value: &str) -> String {
        match scalar {
            Scalar::U8 | Scalar::U16 => format!("({value}) & {}u", scalar.mask()),
            Scalar::I8 | Scalar::I16 => format!("(({value}) << {0}u) >> {0}u", 32 - scalar.bits()),
            _ => value.to_owned(),
        }
    }

    /// An element of an array.
    fn element(&self, array: Array, index: Value) -> String {
        let length = self.kernel.arrays[array.0 as usize].1 as u64;
        match self.known.get(&index) {
            // It stands behind a comparison that never holds. Firefox refuses it all the
            // same.
            Some(number) if *number >= length => format!("a{}[0]", array.0),
            _ => format!("a{}[{}]", array.0, Self::value(index)),
        }
    }

    /// The word of the binding that a scalar begins in, and for one that is smaller
    /// than a word, the number of its first bit there.
    fn place(&self, access: &Access, scalar: Scalar) -> Result<(String, String)> {
        if access.checked {
            return Self::refuse("the checks of the kernel are not lowered");
        }
        let (stride, _) = Self::buffer(self.kernel, access.buffer);
        let bytes = scalar.bytes();
        if !stride.is_multiple_of(bytes) || !access.offset.is_multiple_of(bytes) {
            let (name, offset) = (scalar.name(), access.offset);
            return Self::refuse(format!("a {name} at byte {offset} of elements of {stride} bytes is not aligned"));
        }
        let (memory, first) = (self.places[access.buffer as usize], format!("o{}", access.buffer));
        let index = match access.displacement {
            0 => Self::value(access.index),
            displacement => format!("({} + {}u)", Self::value(access.index), displacement as u32),
        };
        let scaled = |factor: u32, index: String| if factor == 1 { index } else { format!("{index} * {factor}u") };
        let plus = |number: u32| if number == 0 { String::new() } else { format!(" + {number}u") };
        // Where elements are whole words, `o` counts words, and else bytes.
        if stride.is_multiple_of(4) {
            let word = format!("m{memory}[{first} + {}{}]", scaled(stride / 4, index), plus(access.offset / 4));
            return Ok((word, format!("{}u", access.offset % 4 * 8)));
        }
        let byte = format!("({first} + {}{})", scaled(stride, index), plus(access.offset));
        Ok((format!("m{memory}[{byte} >> 2u]"), format!("(({byte} & 3u) * 8u)")))
    }

    /// The place of the second word of an integer of 64 bits.
    fn second(&self, access: &Access) -> Result<String> {
        Ok(self.place(&Access { offset: access.offset + 4, ..*access }, Scalar::U32)?.0)
    }

    fn words(&self, access: &Access) -> Words {
        self.bindings[self.places[access.buffer as usize] as usize].words
    }

    fn load_word(words: Words, place: &str) -> String {
        match words {
            Words::Plain => place.to_owned(),
            Words::Atomic => format!("atomicLoad(&{place})"),
            Words::Signed => format!("bitcast<u32>(atomicLoad(&{place}))"),
        }
    }

    fn store_word(words: Words, place: &str, value: &str) -> String {
        match words {
            Words::Plain => format!("{place} = {value};"),
            Words::Atomic => format!("atomicStore(&{place}, {value});"),
            Words::Signed => format!("atomicStore(&{place}, bitcast<i32>({value}));"),
        }
    }

    /// The bits of a value of at most 32 bits as a word.
    fn bits(scalar: Scalar, value: &str) -> String {
        match scalar {
            Scalar::I32 | Scalar::F32 => format!("bitcast<u32>({value})"),
            Scalar::I8 | Scalar::I16 => format!("(bitcast<u32>({value}) & {}u)", scalar.mask()),
            _ => value.to_owned(),
        }
    }

    /// The value that a word holds in its low bits. What is above them is not zero.
    fn from_bits(scalar: Scalar, word: &str) -> String {
        match scalar {
            Scalar::U8 | Scalar::U16 => Self::cut(scalar, word),
            Scalar::I8 | Scalar::I16 => Self::cut(scalar, &format!("bitcast<i32>({word})")),
            Scalar::I32 | Scalar::F32 => format!("bitcast<{}>({word})", Self::name(scalar)),
            _ => word.to_owned(),
        }
    }

    fn load(&self, access: &Access, scalar: Scalar) -> Result<String> {
        let words = self.words(access);
        let (place, shift) = self.place(access, scalar)?;
        let word = Self::load_word(words, &place);
        Ok(match scalar.bytes() {
            8 => format!("vec2<u32>({word}, {})", Self::load_word(words, &self.second(access)?)),
            4 => Self::from_bits(scalar, &word),
            _ => Self::from_bits(scalar, &format!("{word} >> {shift}")),
        })
    }

    fn store(&mut self, access: &Access, value: Value) -> Result<()> {
        let (scalar, name, words) = (self.scalar(value), Self::value(value), self.words(access));
        let (place, shift) = self.place(access, scalar)?;
        match scalar.bytes() {
            8 => {
                let second = self.second(access)?;
                self.line(&Self::store_word(words, &place, &format!("{name}.x")));
                self.line(&Self::store_word(words, &second, &format!("{name}.y")));
            }
            4 => self.line(&Self::store_word(words, &place, &Self::bits(scalar, &name))),
            _ => {
                // Other invocations may store to the other parts of the word, which
                // atomic operations leave alone. (Two that store one value to this part
                // give that value.)
                let (bits, mask) = (Self::bits(scalar, &name), scalar.mask());
                let word = |bits: String| if words == Words::Signed { format!("bitcast<i32>({bits})") } else { bits };
                self.line(&format!("atomicAnd(&{place}, {});", word(format!("~({mask}u << {shift})"))));
                self.line(&format!("atomicOr(&{place}, {});", word(format!("{bits} << {shift}"))));
            }
        }
        Ok(())
    }

    /// Stores that fill one word, as [`Writer::whole`] found them.
    fn store_whole(&mut self, stores: &[Statement]) -> Result<()> {
        let mut parts = Vec::new();
        let mut first = None;
        for store in stores {
            let Statement::Store { access, value } = store else { unreachable!("only stores are gathered") };
            let bits = Self::bits(self.scalar(*value), &Self::value(*value));
            let (place, shift) = self.place(access, self.scalar(*value))?;
            parts.push(format!("({bits} << {shift})"));
            first.get_or_insert((place, self.words(access)));
        }
        if let Some((place, words)) = first {
            self.line(&Self::store_word(words, &place, &parts.join(" | ")));
        }
        Ok(())
    }

    fn block(&mut self, block: &[Statement]) -> Result<()> {
        let mut at = 0;
        while let Some(statement) = block.get(at) {
            match Self::whole(self.kernel, &block[at..]) {
                Some(count) => {
                    self.store_whole(&block[at..at + count])?;
                    at += count;
                }
                None => {
                    self.statement(statement)?;
                    at += 1;
                }
            }
        }
        Ok(())
    }

    fn nested(&mut self, block: &Block) -> Result<()> {
        self.depth += 1;
        let result = self.block(block);
        self.depth -= 1;
        result
    }

    /// Whether the loop with this body can end. WGSL refuses one that cannot.
    fn ends(body: &Block) -> bool {
        body.iter().any(|statement| match statement {
            Statement::Break => true,
            Statement::If(_, then, otherwise) => Self::ends(then) || Self::ends(otherwise),
            _ => false,
        }) || {
            let mut returns = false;
            Blocks::each(body, &mut |statement| returns |= matches!(statement, Statement::Return));
            returns
        }
    }

    fn statement(&mut self, statement: &Statement) -> Result<()> {
        match statement {
            Statement::Compute(value, operation) => self.compute(*value, operation)?,
            Statement::StoreLocal(local, value) => self.line(&format!("l{} = {};", local.0, Self::value(*value))),
            Statement::StoreElement { checked: true, .. } => return Self::refuse("the checks of the kernel are not lowered"),
            Statement::StoreElement { array, index, value, .. } => {
                self.line(&format!("{} = {};", self.element(*array, *index), Self::value(*value)));
            }
            Statement::Store { access, value } => self.store(access, *value)?,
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
                if !Self::ends(body) {
                    self.line("    if unknown != 0u { break; }");
                }
                self.nested(body)?;
                self.line("}");
            }
            Statement::For { counter, start, end, body } => {
                let (scalar, name) = (self.scalar(*counter), Self::value(*counter));
                let (start, end) = (Self::value(*start), Self::value(*end));
                let (test, next) = match scalar {
                    Scalar::U64 => (format!("long_lt_u(c{0}, {end})", counter.0), format!("long_add(c{}, vec2<u32>(1u, 0u))", counter.0)),
                    Scalar::I64 => (format!("long_lt_s(c{0}, {end})", counter.0), format!("long_add(c{}, vec2<u32>(1u, 0u))", counter.0)),
                    _ => (format!("c{} < {end}", counter.0), format!("c{} + 1", counter.0)),
                };
                self.line(&format!("for (var c{0} = {start}; {test}; c{0} = {next}) {{", counter.0));
                self.line(&format!("    let {name} = c{};", counter.0));
                self.nested(body)?;
                self.line("}");
            }
            Statement::Break => self.line("break;"),
            Statement::Continue => self.line("continue;"),
            Statement::Return => self.line("return;"),
        }
        Ok(())
    }

    fn compute(&mut self, value: Value, operation: &Operation) -> Result<()> {
        let name = Self::value(value);
        match *operation {
            Operation::Atomic { op, access, value } => {
                let (scalar, words) = (self.scalar(value), self.words(&access));
                if scalar.bytes() != 4 || scalar.is_float() {
                    return Self::refuse(format!("WGSL has no atomic operations on {}", scalar.name()));
                }
                let (place, _) = self.place(&access, scalar)?;
                let given = Self::value(value);
                let ordered = matches!(op, AtomicOp::Min | AtomicOp::Max);
                if ordered && scalar.is_signed() != (words == Words::Signed) {
                    return self.ordered(&name, op, scalar, words, &place, &given);
                }
                let function = match op {
                    AtomicOp::Add => "atomicAdd",
                    AtomicOp::And => "atomicAnd",
                    AtomicOp::Or => "atomicOr",
                    AtomicOp::Xor => "atomicXor",
                    AtomicOp::Min => "atomicMin",
                    AtomicOp::Max => "atomicMax",
                    AtomicOp::Exchange => "atomicExchange",
                };
                let (word, kind) = (if words == Words::Signed { "i32" } else { "u32" }, Self::name(scalar));
                self.line(&format!("let {name} = bitcast<{kind}>({function}(&{place}, bitcast<{word}>({given})));"));
            }
            Operation::CompareExchange { access, expected, new } => {
                let (scalar, words) = (self.scalar(new), self.words(&access));
                if scalar.bytes() != 4 {
                    return Self::refuse(format!("WGSL has no atomic operations on {}", scalar.name()));
                }
                let (place, _) = self.place(&access, scalar)?;
                let word = if words == Words::Signed { "i32" } else { "u32" };
                let (expected, new) = (Self::value(expected), Self::value(new));
                // The exchange may fail though the value is the expected one.
                self.line(&format!("var x{} = bitcast<{word}>({expected});", value.0));
                self.line("loop {");
                self.line(&format!("    let found = atomicCompareExchangeWeak(&{place}, bitcast<{word}>({expected}), bitcast<{word}>({new}));"));
                self.line(&format!("    x{} = found.old_value;", value.0));
                self.line(&format!("    if found.exchanged || found.old_value != bitcast<{word}>({expected}) {{ break; }}"));
                self.line("}");
                self.line(&format!("let {name} = bitcast<{}>(x{});", Self::name(scalar), value.0));
            }
            _ => {
                let expression = self.operation(operation)?;
                self.line(&format!("let {name} = {expression};"));
            }
        }
        Ok(())
    }

    /// The lesser or the greater number of integers whose sign is not that of the
    /// binding, which is used with both.
    fn ordered(&mut self, name: &str, op: AtomicOp, scalar: Scalar, words: Words, place: &str, given: &str) -> Result<()> {
        let (kind, word) = (Self::name(scalar), if words == Words::Signed { "i32" } else { "u32" });
        let function = if op == AtomicOp::Min { "min" } else { "max" };
        self.line(&format!("var x{name} = atomicLoad(&{place});"));
        self.line("loop {");
        self.line(&format!("    let next = bitcast<{word}>({function}(bitcast<{kind}>(x{name}), {given}));"));
        self.line(&format!("    let found = atomicCompareExchangeWeak(&{place}, x{name}, next);"));
        self.line("    if found.exchanged { break; }");
        self.line(&format!("    x{name} = found.old_value;"));
        self.line("}");
        self.line(&format!("let {name} = bitcast<{kind}>(x{name});"));
        Ok(())
    }

    fn operation(&self, operation: &Operation) -> Result<String> {
        let name = Self::value;
        Ok(match *operation {
            Operation::Constant(scalar, bits) => Self::constant(scalar, bits),
            Operation::Parameter(parameter) => {
                let Parameter::Value(scalar) = self.kernel.parameters[parameter as usize] else { unreachable!("validated: the parameter is a value") };
                let slot = self.slots[parameter as usize];
                match scalar {
                    Scalar::Bool => format!("({} & 1u) != 0u", Self::half(slot, false)),
                    _ if scalar.bytes() == 8 => format!("vec2<u32>({}, {})", Self::half(slot, false), Self::half(slot, true)),
                    _ => Self::from_bits(scalar, &Self::half(slot, false)),
                }
            }
            Operation::Length(buffer) => Self::half(self.slots[buffer as usize] + 1, false),
            Operation::Id(Axis::X) => "id_x".to_owned(),
            Operation::Id(Axis::Y) => "id_y".to_owned(),
            Operation::Id(Axis::Z) => "id_z".to_owned(),
            Operation::Size(axis) => Self::size(axis),
            Operation::Bound(_) => return Self::refuse("only kernels for rows have the ends of one"),
            Operation::Unary(op, a) => self.unary(op, a),
            Operation::Binary(op, a, b) => self.binary(op, a, b),
            // (As bits: see `prelude.wgsl`.)
            Operation::Select(condition, a, b) if self.scalar(a).is_float() => {
                let [a, b] = [a, b].map(|value| Self::bits(Scalar::F32, &name(value)));
                format!("bitcast<f32>(select({b}, {a}, {}))", name(condition))
            }
            Operation::Select(condition, a, b) => format!("select({}, {}, {})", name(b), name(a), name(condition)),
            Operation::Cast(a, to) => self.cast(a, to),
            Operation::Bitcast(a, to) => {
                let (from, a) = (self.scalar(a), name(a));
                match to.bytes() {
                    8 => a,
                    // What a kernel asks about the bits is not known from the float: see
                    // `float_is_nan` in `prelude.wgsl`. (A sum, so that neither of the other
                    // ways to hide a number takes this one back.)
                    _ if from.is_float() => Self::from_bits(to, &format!("(bitcast<u32>({a}) + unknown_operand)")),
                    _ => Self::from_bits(to, &Self::bits(from, &a)),
                }
            }
            Operation::Load { access, scalar, .. } => self.load(&access, scalar)?,
            Operation::LoadLocal(local) => format!("l{}", local.0),
            Operation::LoadElement { checked: true, .. } => return Self::refuse("the checks of the kernel are not lowered"),
            Operation::LoadElement { array, index, .. } => self.element(array, index),
            Operation::Atomic { .. } | Operation::CompareExchange { .. } => unreachable!("written as statements"),
        })
    }

    fn unary(&self, op: UnaryOp, a: Value) -> String {
        let (scalar, a) = (self.scalar(a), Self::value(a));
        let long = scalar.bytes() == 8;
        let kind = Self::name(scalar);
        match op {
            UnaryOp::Neg if scalar.is_float() => format!("bitcast<f32>(bitcast<u32>({a}) ^ 2147483648u)"),
            UnaryOp::Neg if long => format!("long_neg({a})"),
            UnaryOp::Neg => Self::cut(scalar, &format!("{kind}() - {a}")),
            UnaryOp::Not if scalar == Scalar::Bool => format!("!{a}"),
            UnaryOp::Not if long => format!("~{a}"),
            UnaryOp::Not => Self::cut(scalar, &format!("~{a}")),
            UnaryOp::Abs if scalar.is_float() => format!("bitcast<f32>(bitcast<u32>({a}) & 2147483647u)"),
            UnaryOp::Abs if long => format!("long_abs({a})"),
            UnaryOp::Abs => Self::cut(scalar, &format!("abs({a})")),
            UnaryOp::Sqrt => format!("sqrt({a})"),
            UnaryOp::Floor => format!("bitcast<f32>(float_signed(bitcast<u32>(floor({a})), bitcast<u32>({a})))"),
            UnaryOp::Ceil => format!("bitcast<f32>(float_signed(bitcast<u32>(ceil({a})), bitcast<u32>({a})))"),
            UnaryOp::Trunc => format!("bitcast<f32>(float_signed(bitcast<u32>(trunc({a})), bitcast<u32>({a})))"),
            UnaryOp::RoundEven => format!("bitcast<f32>(float_signed(bitcast<u32>(round({a})), bitcast<u32>({a})))"),
            UnaryOp::CountOnes if long => format!("vec2<u32>(word_ones({a}.x) + word_ones({a}.y), 0u)"),
            UnaryOp::LeadingZeros if long => format!("vec2<u32>(long_leading({a}), 0u)"),
            UnaryOp::TrailingZeros if long => format!("vec2<u32>(long_trailing({a}), 0u)"),
            UnaryOp::CountOnes => format!("{kind}(word_ones({}))", Self::bits(scalar, &a)),
            UnaryOp::LeadingZeros => format!("{kind}(word_leading({}) - {}u)", Self::bits(scalar, &a), 32 - scalar.bits()),
            UnaryOp::TrailingZeros => format!("{kind}(min(word_trailing({}), {}u))", Self::bits(scalar, &a), scalar.bits()),
        }
    }

    fn binary(&self, op: BinaryOp, a: Value, b: Value) -> String {
        let scalar = self.scalar(a);
        let (a, b) = (Self::value(a), Self::value(b));
        match scalar {
            Scalar::Bool => Self::binary_bool(op, &a, &b),
            Scalar::F32 | Scalar::F64 => Self::binary_float(op, &a, &b),
            Scalar::U64 | Scalar::I64 => Self::binary_long(op, scalar, &a, &b),
            _ => Self::binary_word(op, scalar, &a, &b),
        }
    }

    fn binary_bool(op: BinaryOp, a: &str, b: &str) -> String {
        match op {
            BinaryOp::And => format!("{a} && {b}"),
            BinaryOp::Or => format!("{a} || {b}"),
            BinaryOp::Eq => format!("{a} == {b}"),
            BinaryOp::Xor | BinaryOp::Ne => format!("{a} != {b}"),
            _ => unreachable!("validated: bool has no such operation"),
        }
    }

    /// A float as a number that the compiler knows nothing about. WGSL lets it fuse,
    /// rearrange and leave out operations, and has no word against that. `unknown` is
    /// zero, which only the program knows.
    ///
    /// Every result and every constant is hidden once in this way. Twice with one number
    /// would be not at all, so operands have a number of their own.
    fn hidden(float: &str) -> String {
        format!("bitcast<f32>(bitcast<u32>({float}) ^ unknown)")
    }

    /// An operand as a float that the compiler takes for another one than it is:
    /// `x - x` is no zero for a NaN.
    fn other(float: &str) -> String {
        format!("bitcast<f32>(bitcast<u32>({float}) ^ unknown_operand)")
    }

    fn binary_float(op: BinaryOp, a: &str, b: &str) -> String {
        let (x, y) = (Self::bits(Scalar::F32, a), Self::bits(Scalar::F32, b));
        match op {
            BinaryOp::Add => Self::hidden(&format!("{a} + {}", Self::other(b))),
            BinaryOp::Sub => Self::hidden(&format!("{a} - {}", Self::other(b))),
            BinaryOp::Mul => Self::hidden(&format!("{a} * {b}")),
            BinaryOp::Div => Self::hidden(&format!("{a} / {}", Self::other(b))),
            BinaryOp::Min => format!("bitcast<f32>(float_min({x}, {y}))"),
            BinaryOp::Max => format!("bitcast<f32>(float_max({x}, {y}))"),
            BinaryOp::Eq => format!("float_eq({x}, {y})"),
            BinaryOp::Ne => format!("!float_eq({x}, {y})"),
            BinaryOp::Lt => format!("float_lt({x}, {y})"),
            BinaryOp::Le => format!("float_le({x}, {y})"),
            _ => unreachable!("validated: floats have no such operation"),
        }
    }

    fn binary_long(op: BinaryOp, scalar: Scalar, a: &str, b: &str) -> String {
        let sign = if scalar.is_signed() { 's' } else { 'u' };
        match op {
            BinaryOp::Add => format!("long_add({a}, {b})"),
            BinaryOp::Sub => format!("long_sub({a}, {b})"),
            BinaryOp::Mul => format!("long_mul({a}, {b})"),
            BinaryOp::Div => format!("long_div_{sign}({a}, {b})"),
            BinaryOp::Rem => format!("long_rem_{sign}({a}, {b})"),
            BinaryOp::And => format!("{a} & {b}"),
            BinaryOp::Or => format!("{a} | {b}"),
            BinaryOp::Xor => format!("{a} ^ {b}"),
            BinaryOp::Shl => format!("long_shl({a}, {b}.x)"),
            BinaryOp::Shr => format!("long_shr_{sign}({a}, {b}.x)"),
            BinaryOp::Min => format!("select({a}, {b}, long_lt_{sign}({b}, {a}))"),
            BinaryOp::Max => format!("select({a}, {b}, long_lt_{sign}({a}, {b}))"),
            BinaryOp::Eq => format!("long_eq({a}, {b})"),
            BinaryOp::Ne => format!("!long_eq({a}, {b})"),
            BinaryOp::Lt => format!("long_lt_{sign}({a}, {b})"),
            BinaryOp::Le => format!("!long_lt_{sign}({b}, {a})"),
        }
    }

    fn binary_word(op: BinaryOp, scalar: Scalar, a: &str, b: &str) -> String {
        let cut = |symbol: &str| Self::cut(scalar, &format!("{a} {symbol} {b}"));
        let distance = format!("(u32({b}) & {}u)", scalar.bits() - 1);
        match op {
            BinaryOp::Add => cut("+"),
            BinaryOp::Sub => cut("-"),
            BinaryOp::Mul => cut("*"),
            BinaryOp::Div if scalar.is_signed() => Self::cut(scalar, &format!("word_div_s({a}, {b})")),
            BinaryOp::Rem if scalar.is_signed() => format!("word_rem_s({a}, {b})"),
            BinaryOp::Div => format!("word_div({a}, {b})"),
            BinaryOp::Rem => format!("word_rem({a}, {b})"),
            BinaryOp::And => format!("{a} & {b}"),
            BinaryOp::Or => format!("{a} | {b}"),
            BinaryOp::Xor => format!("{a} ^ {b}"),
            BinaryOp::Shl => Self::cut(scalar, &format!("{a} << {distance}")),
            BinaryOp::Shr => format!("{a} >> {distance}"),
            BinaryOp::Min => format!("min({a}, {b})"),
            BinaryOp::Max => format!("max({a}, {b})"),
            BinaryOp::Eq => format!("{a} == {b}"),
            BinaryOp::Ne => format!("{a} != {b}"),
            BinaryOp::Lt => format!("{a} < {b}"),
            BinaryOp::Le => format!("{a} <= {b}"),
        }
    }

    fn cast(&self, a: Value, to: Scalar) -> String {
        let (from, a) = (self.scalar(a), Self::value(a));
        match (from, to) {
            (Scalar::F32 | Scalar::F64, Scalar::F32 | Scalar::F64) => a,
            (Scalar::F32 | Scalar::F64, Scalar::U64) => format!("long_from_float_u(bitcast<u32>({a}))"),
            (Scalar::F32 | Scalar::F64, Scalar::I64) => format!("long_from_float_s(bitcast<u32>({a}))"),
            (Scalar::F32 | Scalar::F64, _) => {
                let sign = to.is_signed() as u32;
                let kind = Self::name(to);
                let limit = 2f32.powi((to.bits() - sign) as i32);
                let (least, most) = (Self::constant(to, to.mask() & !(to.mask() >> sign)), Self::constant(to, to.mask() >> sign));
                // (Compared as bits, where a NaN is beyond all limits.)
                let bits = format!("hidden(bitcast<u32>({a}))");
                let size = format!("({bits} & 2147483647u)");
                let beyond = format!("select({most}, {least}, {bits} > 2147483647u)");
                // (Only numbers inside of the limits reach the conversion.)
                let inside = format!(
                    "{kind}(bitcast<f32>(select({bits}, 0u, {size} >= {}u{})))",
                    limit.to_bits(),
                    if sign == 0 { format!(" || {bits} > 2147483647u") } else { String::new() }
                );
                format!("select(select({inside}, {beyond}, {size} >= {}u), {kind}(), {size} > 2139095040u)", limit.to_bits())
            }
            (Scalar::Bool, Scalar::U64 | Scalar::I64) => format!("vec2<u32>(u32({a}), 0u)"),
            (Scalar::U64, Scalar::F32 | Scalar::F64) => format!("bitcast<f32>(long_to_float_bits({a}))"),
            (Scalar::I64, Scalar::F32 | Scalar::F64) => format!("bitcast<f32>(long_to_float_bits_s({a}))"),
            (Scalar::U64 | Scalar::I64, Scalar::U64 | Scalar::I64) => a,
            (Scalar::U64 | Scalar::I64, _) => Self::from_bits(to, &format!("{a}.x")),
            (_, Scalar::U64 | Scalar::I64) if from.is_signed() => format!("vec2<u32>(bitcast<u32>({a}), bitcast<u32>({a} >> 31u))"),
            (_, Scalar::U64 | Scalar::I64) => format!("vec2<u32>({a}, 0u)"),
            (Scalar::Bool, _) => format!("{}({a})", Self::name(to)),
            (_, Scalar::F32 | Scalar::F64) => format!("f32({a})"),
            // (`u32` and `i32` keep the bits of each other.)
            _ => Self::cut(to, &format!("{}({a})", Self::name(to))),
        }
    }
}
