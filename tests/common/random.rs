//! Random kernels: the same seed gives the same kernel, which every engine and
//! backend has to run with the same results as the interpreter.

use mibri::ir::{AtomicOp, BinaryOp, Branch, Builder, Operation, Parameter, Repeat, Scalar, Statement, UnaryOp, Value};
use mibri::{Buffer, Device, Invocation, Result};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// A source of numbers that is the same on every machine (xorshift64*).
#[derive(Clone)]
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// A number below `limit`.
    pub fn below(&mut self, limit: usize) -> usize {
        (self.next() >> 33) as usize % limit
    }

    pub fn chance(&mut self, of: usize) -> bool {
        self.below(of) == 0
    }

    pub fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())]
    }
}

/// What the kernels may use.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Abilities {
    pub float64: bool,
    pub atomic64: bool,
    /// Whether quotients and roots of floats are rounded as IEEE 754 says. Devices
    /// that are a bit off there get kernels without them.
    pub exact_division: bool,
    /// Whether very small floats stay what they are.
    pub subnormals: bool,
}

impl Abilities {
    pub const ALL: Self = Self { float64: true, atomic64: true, exact_division: true, subnormals: true };

    /// What a device and the one it is compared with can both do.
    pub fn of(device: &Device) -> Self {
        use mibri::BackendKind::{CPU, CUDA, HIP};
        let info = device.info();
        Self {
            float64: info.float64,
            atomic64: info.atomic64,
            exact_division: matches!(info.backend, CPU | CUDA | HIP),
            // (CUDA has them by its specification, and ZLUDA not all.)
            subnormals: matches!(info.backend, CPU | HIP),
        }
    }
}

/// The buffers that a random kernel works on.
///
/// Each is a part of a larger buffer, with elements before and after it that the
/// kernel must neither read (they are not zero) nor write.
pub struct Data {
    pub bytes: Buffer<u8>,
    pub shorts: Buffer<i16>,
    pub words: Buffer<u32>,
    pub longs: Buffer<u64>,
    pub floats: Buffer<f32>,
    pub doubles: Buffer<f64>,
    /// What every invocation adds to with atomic operations.
    pub counters: Buffer<u32>,
    /// An element for each invocation, for atomic operations whose result is its
    /// own.
    pub own: Buffer<u32>,
    /// `Kernel::RESULTS` numbers for each invocation.
    pub out: Buffer<u64>,
    /// The larger buffers of what the kernel writes.
    written: (Buffer<u32>, Buffer<u32>, Buffer<u64>),
}

impl Data {
    pub const ELEMENTS: usize = 48;
    pub const COUNTERS: usize = 8;
    /// The elements on each side of a buffer that belong to nobody.
    const GUARD: usize = 24;

    /// A buffer with `elements` in its middle, and the part that the kernel gets.
    fn guarded<T: mibri::kernel::KernelType>(
        device: &Device,
        elements: Vec<T>,
        guard: T,
    ) -> Result<(Buffer<T>, Buffer<T>)> {
        let count = elements.len();
        let mut all = vec![guard; Self::GUARD];
        all.extend(elements);
        all.extend(vec![guard; Self::GUARD]);
        let whole = device.buffer_from(&all)?;
        let part = whole.slice(Self::GUARD..Self::GUARD + count);
        Ok((whole, part))
    }

    pub fn new(device: &Device, seed: u64, invocations: usize, abilities: Abilities) -> Result<Self> {
        let mut random = Random::new(seed ^ 0xdada);
        let special =
            [0.0f64, -0.0, 1.0, -1.0, 0.5, 2.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 3.0e9, -7.0e18, 1.0e-30];
        let float = |random: &mut Random| match random.below(4) {
            0 => random.pick(&special),
            1 if abilities.subnormals => f32::from_bits(random.next() as u32 & 0x007f_ffff) as f64,
            1 | 2 => (random.next() as i64 % 2000) as f64 / 8.0,
            _ => f32::from_bits(random.next() as u32) as f64,
        };
        let floats: Vec<f32> = (0..Self::ELEMENTS).map(|_| float(&mut random) as f32).collect();
        let finite = |value: &f32| {
            abilities.subnormals || *value == 0.0 || value.abs() >= f32::MIN_POSITIVE || !value.is_finite()
        };
        let floats: Vec<f32> = floats.into_iter().map(|value| if finite(&value) { value } else { 0.25 }).collect();
        let doubles: Vec<f64> = (0..Self::ELEMENTS).map(|_| float(&mut random)).collect();
        let small = |random: &mut Random| match random.below(4) {
            0 => random.pick(&[0u64, 1, 2, 7, 31, 32, 63, 64, 255, 256, u64::MAX, 1 << 31, 1 << 63]),
            1 => random.next() % 64,
            _ => random.next(),
        };
        let integers = |random: &mut Random| (0..Self::ELEMENTS).map(|_| small(random)).collect::<Vec<u64>>();
        let bytes = integers(&mut random).into_iter().map(|value| value as u8).collect();
        let shorts = integers(&mut random).into_iter().map(|value| value as i16).collect();
        let words = integers(&mut random).into_iter().map(|value| value as u32).collect();
        let longs = integers(&mut random);
        let counters = Self::guarded(device, vec![0u32; Self::COUNTERS], 0xa5a5_a5a5)?;
        let own = Self::guarded(device, vec![0u32; invocations], 0xa5a5_a5a5)?;
        let out = Self::guarded(device, vec![0u64; invocations * Kernel::RESULTS], 0xa5a5_a5a5_a5a5_a5a5)?;
        Ok(Self {
            bytes: Self::guarded(device, bytes, 0xa5)?.1,
            shorts: Self::guarded(device, shorts, 0x5a5a)?.1,
            words: Self::guarded(device, words, 0xa5a5_a5a5)?.1,
            longs: Self::guarded(device, longs, 0xa5a5_a5a5_a5a5_a5a5)?.1,
            floats: Self::guarded(device, floats, 12345.5)?.1,
            doubles: Self::guarded(device, doubles, 12345.5)?.1,
            counters: counters.1,
            own: own.1,
            out: out.1,
            written: (counters.0, own.0, out.0),
        })
    }

    /// Everything that the kernel wrote, with what lies around it, as numbers to
    /// compare.
    pub fn results(&self) -> Result<Vec<u64>> {
        let mut results = self.written.2.read()?;
        results.extend(self.written.0.read()?.into_iter().map(u64::from));
        results.extend(self.written.1.read()?.into_iter().map(u64::from));
        Ok(results)
    }
}

/// A kernel that is made of random operations.
pub struct Kernel {
    random: Random,
    abilities: Abilities,
    /// The values that can be used here, by type. A block gives back what it
    /// added when it ends.
    values: Vec<(Scalar, Value)>,
    /// Variables, which blocks and loops change.
    variables: Vec<Value>,
    /// How many blocks are around this point.
    depth: usize,
    /// The counters of the `u32` loops around this point.
    counters: Vec<Value>,
    id: Value,
    /// The parameters of the buffers of [`Data`], in its order, with their types.
    buffers: Vec<(u32, Scalar)>,
    array: mibri::ir::Array,
}

impl Kernel {
    /// The numbers that each invocation writes.
    pub const RESULTS: usize = 6;
    const ARRAY: u32 = 12;

    /// The kernel of a seed with its arguments.
    pub fn invocation(seed: u64, abilities: Abilities, data: &Data) -> Invocation {
        struct Marker;
        let invocation = Invocation::new::<Marker>().constant(&seed).constant(&[
            abilities.float64,
            abilities.atomic64,
            abilities.exact_division,
            abilities.subnormals,
        ]);
        let invocation = invocation.read(&data.bytes).read(&data.shorts).read(&data.words).read(&data.longs);
        let invocation = invocation.read(&data.floats).read(&data.doubles);
        let invocation = invocation.write(&data.counters).write(&data.own).write(&data.out);
        invocation.body(move || Self::record(seed, abilities))
    }

    /// The kernel of a seed as it is recorded, to look at.
    pub fn recorded(seed: u64, abilities: Abilities) -> mibri::ir::Kernel {
        Builder::record(move || Self::record(seed, abilities))
    }

    fn with<R>(work: impl FnOnce(&mut Builder) -> R) -> R {
        Builder::with(work)
    }

    fn record(seed: u64, abilities: Abilities) {
        let elements = [
            Scalar::U8,
            Scalar::I16,
            Scalar::U32,
            Scalar::U64,
            Scalar::F32,
            Scalar::F64,
            Scalar::U32,
            Scalar::U32,
            Scalar::U64,
        ];
        let buffers = elements.iter().enumerate().map(|(number, scalar)| {
            let parameter = Parameter::Buffer { stride: scalar.bytes(), writable: number >= 6 };
            (Self::with(|builder| builder.parameter(parameter)), *scalar)
        });
        let buffers = buffers.collect();
        let id = Self::with(|builder| builder.compute(Operation::Id(mibri::ir::Axis::X)));
        let array = Self::with(|builder| builder.array(Scalar::I32, Self::ARRAY));
        let mut kernel = Self {
            random: Random::new(seed),
            abilities,
            values: vec![(Scalar::U32, id)],
            variables: Vec::new(),
            depth: 0,
            counters: Vec::new(),
            id,
            buffers,
            array,
        };
        for index in 0..Self::ARRAY {
            let (index, zero) =
                (kernel.constant(Scalar::U32, index as u64), kernel.constant(Scalar::I32, index as u64 * 3));
            Self::with(|builder| builder.store_element(array, index, zero));
        }
        for _ in 0..3 {
            let scalar = kernel.scalar();
            let value = kernel.value(scalar);
            kernel.variables.push(value);
        }
        kernel.statements(14);
        for result in 0..Self::RESULTS {
            let scalar = kernel.scalar();
            let value = match result < kernel.variables.len() {
                true => kernel.variables[result],
                false => kernel.value(scalar),
            };
            let bits = kernel.bits(value);
            let results = kernel.constant(Scalar::U32, Self::RESULTS as u64);
            let index = kernel.binary(BinaryOp::Mul, kernel.id, results);
            let offset = kernel.constant(Scalar::U32, result as u64);
            let index = kernel.binary(BinaryOp::Add, index, offset);
            let out = kernel.buffers[8].0;
            Self::with(|builder| builder.store(out, index, 0, bits));
        }
    }

    fn scalars(&self) -> Vec<Scalar> {
        let mut scalars = Scalar::ALL.to_vec();
        scalars.retain(|scalar| self.abilities.float64 || *scalar != Scalar::F64);
        scalars
    }

    fn scalar(&mut self) -> Scalar {
        let scalars = self.scalars();
        let mut scalar = self.random.pick(&scalars);
        while scalar == Scalar::Bool {
            scalar = self.random.pick(&scalars);
        }
        scalar
    }

    fn constant(&mut self, scalar: Scalar, bits: u64) -> Value {
        Self::with(|builder| builder.constant(scalar, bits))
    }

    fn unary(&mut self, op: UnaryOp, a: Value) -> Value {
        Self::with(|builder| builder.unary(op, a))
    }

    fn binary(&mut self, op: BinaryOp, a: Value, b: Value) -> Value {
        Self::with(|builder| builder.binary(op, a, b))
    }

    fn kind(value: Value) -> Scalar {
        Self::with(|builder| builder.scalar(value))
    }

    /// A float with every NaN replaced by one NaN.
    fn one_nan(&mut self, value: Value) -> Value {
        let scalar = Self::kind(value);
        let nan = self.binary(BinaryOp::Ne, value, value);
        let one =
            self.constant(scalar, if scalar == Scalar::F32 { f32::NAN.to_bits() as u64 } else { f64::NAN.to_bits() });
        Self::with(|builder| builder.select(nan, one, value))
    }

    /// A value as 64 bits that are the same wherever the value is computed.
    fn bits(&mut self, value: Value) -> Value {
        let scalar = Self::kind(value);
        let value = match scalar.is_float() {
            true => {
                let value = self.one_nan(value);
                Self::with(|builder| builder.bitcast(value, scalar.unsigned()))
            }
            false => value,
        };
        Self::with(|builder| builder.cast(value, Scalar::U64))
    }

    /// A constant that operations have something to do with.
    fn literal(&mut self, scalar: Scalar) -> Value {
        let bits = match scalar {
            Scalar::Bool => self.random.next() & 1,
            Scalar::F32 => {
                (self.random.pick(&[0.0f32, 1.0, -1.0, 0.5, 3.0, -2.5, 100.0, 1.0e10, f32::INFINITY, f32::NAN]))
                    .to_bits() as u64
            }
            Scalar::F64 => {
                (self.random.pick(&[0.0f64, 1.0, -1.0, 0.5, 3.0, -2.5, 100.0, 1.0e100, f64::NEG_INFINITY, f64::NAN]))
                    .to_bits()
            }
            _ => match self.random.below(3) {
                0 => {
                    self.random.pick(&[0, 1, 2, 3, 7, 8, 31, 32, 33, 63, 64, 255, u64::MAX, 1 << 15, 1 << 31, 1 << 63])
                }
                1 => self.random.next() % 16,
                _ => self.random.next(),
            },
        };
        self.constant(scalar, bits)
    }

    /// A value of a type: one that exists, or a new one.
    fn value(&mut self, scalar: Scalar) -> Value {
        let existing: Vec<Value> =
            self.values.iter().filter(|(kind, _)| *kind == scalar).map(|(_, value)| *value).collect();
        if !existing.is_empty() && !self.random.chance(3) {
            return self.random.pick(&existing);
        }
        if self.depth > 5 {
            return self.literal(scalar);
        }
        self.depth += 1;
        let value = self.compute(scalar);
        let value = self.settled(value);
        self.depth -= 1;
        self.values.push((scalar, value));
        value
    }

    /// A float whose very small values are zeros of the same sign, for devices that
    /// do not keep them: so no operation ever gets one, and what an operation
    /// makes of one is the same everywhere. (Decided by the bits: such a device
    /// may also compare a very small float as zero.)
    fn settled(&mut self, value: Value) -> Value {
        let scalar = Self::kind(value);
        if self.abilities.subnormals || !scalar.is_float() {
            return value;
        }
        let (unsigned, sign) = (scalar.unsigned(), 1u64 << (scalar.bits() - 1));
        let exponent = if scalar == Scalar::F32 { 0x7f80_0000 } else { 0x7ff0_0000_0000_0000 };
        let (exponent, sign, zero) =
            (self.constant(unsigned, exponent), self.constant(unsigned, sign), self.constant(unsigned, 0));
        let bits = Self::with(|builder| builder.bitcast(value, unsigned));
        let exponent = self.binary(BinaryOp::And, bits, exponent);
        let small = self.binary(BinaryOp::Eq, exponent, zero);
        let sign = self.binary(BinaryOp::And, bits, sign);
        let bits = Self::with(|builder| builder.select(small, sign, bits));
        Self::with(|builder| builder.bitcast(bits, scalar))
    }

    /// An index that is mostly inside of the data, and sometimes not.
    fn index(&mut self, length: usize) -> Value {
        if self.random.chance(3) {
            return self.steps();
        }
        let index = self.value(Scalar::U32);
        if self.random.chance(6) {
            return index;
        }
        let length = self.constant(Scalar::U32, length as u64);
        self.binary(BinaryOp::Rem, index, length)
    }

    /// An index that goes in steps with the position of the invocation or with a
    /// loop around this point: what loops are divided for.
    fn steps(&mut self) -> Value {
        let mut bases = self.counters.clone();
        bases.push(self.id);
        let mut index = self.random.pick(&bases);
        let scale = self.random.pick(&[1u64, 1, 1, 2, 3, 0xffff_ffff, 0x8000_0001]);
        if scale != 1 {
            let scale = self.constant(Scalar::U32, scale);
            index = self.binary(BinaryOp::Mul, index, scale);
        }
        let offsets = [
            0u64,
            0,
            1,
            2,
            5,
            40,
            47,
            48,
            0xffff_ffff,
            0xffff_fffe,
            0xffff_ffd0,
            0x8000_0000,
            0x7fff_ffff,
            0xffff_0000,
        ];
        let offset = self.random.pick(&offsets);
        if offset != 0 {
            let offset = self.constant(Scalar::U32, offset);
            let op = if self.random.chance(4) { BinaryOp::Sub } else { BinaryOp::Add };
            index = self.binary(op, index, offset);
        }
        if self.random.chance(4) {
            let other = self.value(Scalar::U32);
            index = self.binary(BinaryOp::Add, index, other);
        }
        index
    }

    fn load(&mut self, scalar: Scalar) -> Option<Value> {
        let buffers: Vec<_> = self.buffers[..6].iter().copied().filter(|(_, kind)| *kind == scalar).collect();
        let (buffer, _) = *buffers.first()?;
        let index = self.index(Data::ELEMENTS);
        Some(Self::with(|builder| builder.load(buffer, index, 0, scalar)))
    }

    /// A new value of a type, from one of the operations that give it.
    fn compute(&mut self, scalar: Scalar) -> Value {
        if scalar == Scalar::Bool {
            let of = self.scalar();
            let (a, b) = (self.value(of), self.value(of));
            return match self.random.below(6) {
                0 => self.binary(BinaryOp::Eq, a, b),
                1 => self.binary(BinaryOp::Ne, a, b),
                2 => self.binary(BinaryOp::Lt, a, b),
                3 => self.binary(BinaryOp::Le, a, b),
                4 => {
                    let (a, b) = (self.value(Scalar::Bool), self.value(Scalar::Bool));
                    let op =
                        self.random.pick(&[BinaryOp::And, BinaryOp::Or, BinaryOp::Xor, BinaryOp::Eq, BinaryOp::Ne]);
                    self.binary(op, a, b)
                }
                _ => {
                    let a = self.value(Scalar::Bool);
                    self.unary(UnaryOp::Not, a)
                }
            };
        }
        match self.random.below(12) {
            0 => self.literal(scalar),
            1 => self.load(scalar).unwrap_or_else(|| self.literal(scalar)),
            2 | 3 => {
                // A conversion, from a type that is not this one.
                let mut from = self.scalar();
                if from == scalar {
                    from = if scalar == Scalar::U32 { Scalar::I16 } else { Scalar::U32 };
                }
                let value = self.value(from);
                if !(self.random.chance(4) && from.bytes() == scalar.bytes()) {
                    return Self::with(|builder| builder.cast(value, scalar));
                }
                // Which NaN an operation gives is undefined, so its bits are not
                // looked at before it is the one NaN.
                let value = if from.is_float() { self.one_nan(value) } else { value };
                Self::with(|builder| builder.bitcast(value, scalar))
            }
            4 => {
                let (condition, a, b) = (self.value(Scalar::Bool), self.value(scalar), self.value(scalar));
                Self::with(|builder| builder.select(condition, a, b))
            }
            5 => {
                let a = self.value(scalar);
                let mut ops = vec![UnaryOp::Neg];
                if scalar.is_float() {
                    ops.extend([UnaryOp::Abs, UnaryOp::Floor, UnaryOp::Ceil, UnaryOp::Trunc, UnaryOp::RoundEven]);
                    if self.abilities.exact_division {
                        ops.push(UnaryOp::Sqrt);
                    }
                } else {
                    ops.extend([UnaryOp::Not, UnaryOp::CountOnes, UnaryOp::LeadingZeros, UnaryOp::TrailingZeros]);
                    if scalar.is_signed() {
                        ops.push(UnaryOp::Abs);
                    }
                }
                let op = self.random.pick(&ops);
                self.unary(op, a)
            }
            6 if scalar == Scalar::I32 => {
                let index = self.index(Self::ARRAY as usize);
                let array = self.array;
                Self::with(|builder| builder.load_element(array, index))
            }
            _ => {
                let (a, b) = (self.value(scalar), self.value(scalar));
                let mut ops = vec![BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Min, BinaryOp::Max];
                if scalar.is_float() {
                    if self.abilities.exact_division {
                        ops.push(BinaryOp::Div);
                    }
                } else {
                    ops.extend([
                        BinaryOp::Div,
                        BinaryOp::Rem,
                        BinaryOp::And,
                        BinaryOp::Or,
                        BinaryOp::Xor,
                        BinaryOp::Shl,
                        BinaryOp::Shr,
                    ]);
                }
                let op = self.random.pick(&ops);
                self.binary(op, a, b)
            }
        }
    }

    /// Statements, which each change something that the results depend on.
    fn statements(&mut self, count: usize) {
        for _ in 0..count {
            self.statement();
        }
    }

    fn assign(&mut self) {
        let variable = self.random.below(self.variables.len());
        let scalar = Self::kind(self.variables[variable]);
        self.variables[variable] = self.value(scalar);
    }

    fn statement(&mut self) {
        let nested = self.depth < 3;
        match self.random.below(10) {
            0 | 1 if nested => self.branch(),
            2 if nested => self.counted(),
            3 if nested => self.repeated(),
            4 => {
                let (index, value) = (self.index(Self::ARRAY as usize), self.value(Scalar::I32));
                let array = self.array;
                Self::with(|builder| builder.store_element(array, index, value));
            }
            5 => self.atomic(),
            _ => self.assign(),
        }
    }

    /// A block: what it adds to the values is gone at its end.
    fn block(&mut self, statements: usize) {
        let visible = self.values.len();
        self.depth += 1;
        self.statements(statements);
        self.depth -= 1;
        self.values.truncate(visible);
    }

    fn branch(&mut self) {
        let condition = self.value(Scalar::Bool);
        let saved = self.variables.clone();
        let mut branch = Self::with(|builder| Branch::new(builder, condition));
        let count = 1 + self.random.below(3);
        self.block(count);
        let then = std::mem::replace(&mut self.variables, saved);
        Self::with(|builder| branch.otherwise(builder, then));
        if self.random.chance(2) {
            let count = 1 + self.random.below(3);
            self.block(count);
        }
        let other = self.variables.clone();
        self.variables = Self::with(|builder| branch.finish(builder, other));
    }

    /// A `For` over a few rounds, which is sometimes left early.
    fn counted(&mut self) {
        let scalar = self.random.pick(&[Scalar::U32, Scalar::U32, Scalar::I32, Scalar::U8, Scalar::U64]);
        // Loops that count with `u32` are sometimes longer than the data.
        let long = scalar == Scalar::U32 && self.depth < 2 && self.random.chance(2);
        let (start, rounds) = (self.random.below(3) as u64, self.random.below(if long { 60 } else { 5 }) as u64);
        let (start, end) = (self.constant(scalar, start), self.constant(scalar, start + rounds));
        let mut variables = self.variables.clone();
        let repeat = Self::with(|builder| Repeat::counted(builder, start, end, &mut variables));
        self.variables = variables;
        let visible = self.values.len();
        self.values.push((scalar, repeat.counter()));
        if scalar == Scalar::U32 {
            self.counters.push(repeat.counter());
        }
        let count = 1 + self.random.below(3);
        self.block(count);
        if self.random.chance(3) {
            let variables = self.variables.clone();
            self.leave(&repeat, &variables);
        }
        self.block(1);
        if scalar == Scalar::U32 {
            self.counters.pop();
        }
        self.values.truncate(visible);
        let mut variables = self.variables.clone();
        Self::with(|builder| repeat.finish(builder, &mut variables));
        self.variables = variables;
    }

    /// A `Loop` that counts down in a variable of its own, which nothing else
    /// assigns to.
    fn repeated(&mut self) {
        let rounds = 1 + self.random.below(4) as u64;
        let rounds = self.constant(Scalar::U32, rounds);
        let with = |variables: &[Value], counter: Value| variables.iter().copied().chain([counter]).collect::<Vec<_>>();
        let mut variables = with(&self.variables, rounds);
        let repeat = Self::with(|builder| Repeat::new(builder, &mut variables));
        let counter = variables.pop().expect("pushed above");
        self.variables = variables;
        let visible = self.values.len();

        let (zero, one) = (self.constant(Scalar::U32, 0), self.constant(Scalar::U32, 1));
        let done = self.binary(BinaryOp::Eq, counter, zero);
        let variables = with(&self.variables, counter);
        Self::with(|builder| {
            builder.open();
            repeat.leave(builder, &variables, Statement::Break);
            let (leave, _) = builder.close();
            builder.push(Statement::If(done, leave, Vec::new()));
        });
        let counter = self.binary(BinaryOp::Sub, counter, one);
        let count = 1 + self.random.below(3);
        self.block(count);
        if self.random.chance(3) {
            let variables = with(&self.variables, counter);
            self.leave(&repeat, &variables);
        }
        self.values.truncate(visible);
        let mut variables = with(&self.variables, counter);
        Self::with(|builder| repeat.finish(builder, &mut variables));
        variables.pop();
        self.variables = variables;
    }

    /// Leaves or repeats the loop around this point, under a condition.
    fn leave(&mut self, repeat: &Repeat, variables: &[Value]) {
        let condition = self.value(Scalar::Bool);
        let statement = if self.random.chance(2) { Statement::Break } else { Statement::Continue };
        Self::with(|builder| {
            builder.open();
            repeat.leave(builder, variables, statement);
            let (leave, _) = builder.close();
            builder.push(Statement::If(condition, leave, Vec::new()));
        });
    }

    /// An atomic operation whose effect does not depend on the order of the
    /// invocations.
    fn atomic(&mut self) {
        let value = self.value(Scalar::U32);
        if self.random.chance(2) {
            // Each counter has one operation, so that the order does not matter.
            let ops = [AtomicOp::Add, AtomicOp::And, AtomicOp::Or, AtomicOp::Xor, AtomicOp::Min, AtomicOp::Max];
            let counter = self.random.below(Data::COUNTERS + 2);
            let op = ops[counter % ops.len()];
            let index = self.constant(Scalar::U32, counter as u64);
            let counters = self.buffers[6].0;
            Self::with(|builder| builder.atomic(op, counters, index, 0, value));
            return;
        }
        // On the element of this invocation alone, the value from before counts.
        let (own, id) = (self.buffers[7].0, self.id);
        let old = match self.random.chance(2) {
            true => {
                let op = self.random.pick(&[AtomicOp::Add, AtomicOp::Exchange, AtomicOp::Max, AtomicOp::Xor]);
                Self::with(|builder| builder.atomic(op, own, id, 0, value))
            }
            false => {
                let expected = self.value(Scalar::U32);
                Self::with(|builder| builder.compare_exchange(own, id, 0, expected, value))
            }
        };
        self.values.push((Scalar::U32, old));
    }
}

/// Runs the kernels of the seeds on a device, and compares what they write with
/// the reference.
pub struct Comparison;

impl Comparison {
    pub const INVOCATIONS: usize = 40;
    const THREADS: usize = 8;

    /// The results of one kernel on one device. A kernel that is recorded
    /// `plainly` is taken as it is written, without the simplifications of the
    /// builder.
    pub fn run(device: &Device, seed: u64, abilities: Abilities, plainly: bool) -> Result<Vec<u64>> {
        let data = Data::new(device, seed, Self::INVOCATIONS, abilities)?;
        let run = || device.run(Kernel::invocation(seed, abilities, &data), Self::INVOCATIONS as u32);
        if plainly { Builder::plainly(run) } else { run() }?;
        data.results()
    }

    /// Compares a device with the reference for each seed, and gives the seeds
    /// whose results differ. Several threads share the seeds, and the devices.
    pub fn check(device: &Device, reference: &Device, seeds: std::ops::Range<u64>) -> Vec<u64> {
        let mut abilities = Abilities::of(device);
        abilities.float64 &= reference.info().float64;
        let (next, wrong) = (AtomicU64::new(seeds.start), Mutex::new(Vec::new()));
        let work = || {
            while let Some(seed) = Some(next.fetch_add(1, Ordering::Relaxed)).filter(|seed| *seed < seeds.end) {
                let expected = Self::run(reference, seed, abilities, true).expect("the reference runs every kernel");
                let problem = match Self::run(device, seed, abilities, false) {
                    Ok(results) if results == expected => continue,
                    Ok(results) => {
                        let at = results.iter().zip(&expected).position(|(a, b)| a != b);
                        format!("result {at:?} differs")
                    }
                    Err(error) => error.to_string(),
                };
                eprintln!("seed {seed}: {problem}");
                wrong.lock().expect("no thread panics here").push(seed);
            }
        };
        std::thread::scope(|scope| (0..Self::THREADS).for_each(|_| drop(scope.spawn(work))));
        let mut wrong = wrong.into_inner().expect("no thread panicked");
        wrong.sort_unstable();
        wrong
    }
}
