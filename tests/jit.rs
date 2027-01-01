//! The engine that makes machine code, against what `.docs/engines.md` says about
//! kernels. Its operations are compared with their definition by
//! `tests/operations.rs`, run with `MIBRI_BACKEND=cpu MIBRI_ENGINE=jit`.
#![cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]

mod common;

use common::Devices;
use mibri::compile::{interpreter, jit};
use mibri::ir::{
    Access, Arithmetic, Array, AtomicOp, Axis, BinaryOp, Block, Bound, Builder, Kernel, Local, Operation, Parameter,
    Repeat, Scalar, Shape, Statement, Target, Validator, Value,
};
use mibri::{Buffer, Device, Engine, Error, Invocation};

/// Numbers that look random, and are the same on every machine.
struct Mix;

impl Mix {
    fn of(number: u64) -> u64 {
        let mut x = number.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
}

/// Short names for what the builder of the kernel in work records.
struct Record;

impl Record {
    const ATOMIC: [AtomicOp; 7] =
        [AtomicOp::Add, AtomicOp::And, AtomicOp::Or, AtomicOp::Xor, AtomicOp::Min, AtomicOp::Max, AtomicOp::Exchange];

    fn with<R>(work: impl FnOnce(&mut Builder) -> R) -> R {
        Builder::with(work)
    }

    /// A parameter that is a buffer of elements of `stride` bytes.
    fn buffer(stride: u32, writable: bool) -> u32 {
        Self::with(|builder| builder.parameter(Parameter::Buffer { stride, writable }))
    }

    /// A parameter that is a value.
    fn parameter(scalar: Scalar) -> Value {
        let parameter = Self::with(|builder| builder.parameter(Parameter::Value(scalar)));
        Self::with(|builder| builder.compute(Operation::Parameter(parameter)))
    }

    fn id() -> Value {
        Self::with(|builder| builder.compute(Operation::Id(Axis::X)))
    }

    fn constant(scalar: Scalar, bits: u64) -> Value {
        Self::with(|builder| builder.constant(scalar, bits))
    }

    fn index(index: u32) -> Value {
        Self::constant(Scalar::U32, index as u64)
    }

    fn binary(op: BinaryOp, a: Value, b: Value) -> Value {
        Self::with(|builder| builder.binary(op, a, b))
    }

    fn cast(a: Value, to: Scalar) -> Value {
        Self::with(|builder| builder.cast(a, to))
    }

    fn bitcast(a: Value, to: Scalar) -> Value {
        Self::with(|builder| builder.bitcast(a, to))
    }

    fn load(buffer: u32, index: Value, offset: u32, scalar: Scalar) -> Value {
        Self::with(|builder| builder.load(buffer, index, offset, scalar))
    }

    fn store(buffer: u32, index: Value, offset: u32, value: Value) {
        Self::with(|builder| builder.store(buffer, index, offset, value));
    }

    fn array(scalar: Scalar, length: u32) -> Array {
        Self::with(|builder| builder.array(scalar, length))
    }

    fn get(array: Array, index: Value) -> Value {
        Self::with(|builder| builder.load_element(array, index))
    }

    fn set(array: Array, index: Value, value: Value) {
        Self::with(|builder| builder.store_element(array, index, value));
    }

    fn atomic(op: AtomicOp, buffer: u32, index: Value, value: Value) -> Value {
        Self::with(|builder| builder.atomic(op, buffer, index, 0, value))
    }

    fn compare_exchange(buffer: u32, index: Value, offset: u32, expected: Value, new: Value) -> Value {
        Self::with(|builder| builder.compare_exchange(buffer, index, offset, expected, new))
    }

    fn scalar(value: Value) -> Scalar {
        Self::with(|builder| builder.scalar(value))
    }

    /// The value of a type that has the low bits of a `u64`.
    fn from_bits(bits: Value, scalar: Scalar) -> Value {
        if scalar == Scalar::Bool {
            return Self::binary(BinaryOp::Ne, bits, Self::constant(Scalar::U64, 0));
        }
        Self::bitcast(Self::cast(bits, scalar.unsigned()), scalar)
    }

    /// The bits of a value as a `u64`, with zeros above.
    fn to_bits(value: Value) -> Value {
        let scalar = Self::scalar(value);
        match scalar {
            Scalar::Bool => Self::cast(value, Scalar::U64),
            _ => Self::cast(Self::bitcast(value, scalar.unsigned()), Scalar::U64),
        }
    }

    /// The element of this invocation of a buffer of `u64`, as a value of a type.
    fn input(buffer: u32, scalar: Scalar) -> Value {
        Self::from_bits(Self::load(buffer, Self::id(), 0, Scalar::U64), scalar)
    }

    /// Stores the bits of a value to the element of this invocation of a buffer
    /// of `u64`.
    fn output(buffer: u32, value: Value) {
        Self::store(buffer, Self::id(), 0, Self::to_bits(value));
    }

    /// An `If` without a second block, around what `then` records.
    fn when(condition: Value, then: impl FnOnce()) {
        Self::with(|builder| builder.open());
        then();
        Self::with(|builder| {
            let (block, _) = builder.close();
            builder.push(Statement::If(condition, block, Vec::new()));
        });
    }

    /// A `Break`, `Continue` or `Return` under a condition. `variables` are what
    /// the loop carries.
    fn leave(repeat: Option<&Repeat>, condition: Value, variables: &[Value], statement: Statement) {
        Self::when(condition, || {
            Self::with(|builder| match repeat {
                Some(repeat) => repeat.leave(builder, variables, statement),
                None => builder.exit(statement),
            });
        });
    }

    /// A `For` from `start` to below `end` around what `body` records with the
    /// counter. The loop carries `variables`.
    fn count(start: Value, end: Value, variables: &mut [Value], body: impl FnOnce(Value, &mut [Value], &Repeat)) {
        let repeat = Self::with(|builder| Repeat::counted(builder, start, end, variables));
        body(repeat.counter(), variables, &repeat);
        Self::with(|builder| repeat.finish(builder, variables));
    }

    /// A `Loop` around what `body` records. The loop carries `variables`.
    fn repeat(variables: &mut [Value], body: impl FnOnce(&mut [Value], &Repeat)) {
        let repeat = Self::with(|builder| Repeat::new(builder, variables));
        body(variables, &repeat);
        Self::with(|builder| repeat.finish(builder, variables));
    }
}

/// An argument of a kernel that is called without a device.
#[derive(Clone)]
enum Argument {
    Value(u64),
    /// The memory in words, and the number of elements.
    Buffer(Vec<u64>, u32),
}

impl Argument {
    /// A buffer of `u64` with these elements.
    fn words(words: &[u64]) -> Self {
        Self::Buffer(words.to_vec(), words.len() as u32)
    }

    /// A buffer of `length` elements of `stride` bytes, which all are `fill`.
    fn bytes(stride: u32, length: u32, fill: u8) -> Self {
        let words = (stride as usize * length as usize).div_ceil(8);
        Self::Buffer(vec![u64::from_ne_bytes([fill; 8]); words], length)
    }
}

/// A kernel for rows that is called as a device would call it.
struct Call {
    kernel: Kernel,
    arguments: Vec<Argument>,
    /// The number of invocations along x, y and z.
    size: [u32; 3],
}

impl Call {
    /// The kernel that `record` records, lowered as devices do it.
    fn new(record: impl FnOnce(), arguments: Vec<Argument>, invocations: u32) -> Self {
        let mut kernel = Builder::record(record);
        Validator::check(&kernel, &Target::processor()).expect("the kernel of a test is valid");
        kernel.lower(&Target::processor());
        Self { kernel, arguments, size: [invocations, 1, 1] }
    }

    /// The memory of the buffers after an engine ran the kernel.
    fn run(&self, engine: Engine) -> Vec<Vec<u64>> {
        let mut arguments = self.arguments.clone();
        let [width, height, depth] = self.size;
        let mut slots = vec![width as u64 | (height as u64) << 32, depth as u64, 0, 0];
        for argument in &mut arguments {
            match argument {
                Argument::Value(bits) => slots.push(*bits),
                Argument::Buffer(memory, length) => slots.extend([memory.as_mut_ptr() as u64, *length as u64]),
            }
        }
        let code =
            (engine == Engine::JIT).then(|| jit::Code::new(&self.kernel).expect("the kernel becomes machine code"));
        let steps = interpreter::Program::new(&self.kernel).expect("the interpreter takes every kernel");
        // Rows come in pieces, as from the threads of a device.
        let middle = width / 3;
        for (y, z) in (0..depth).flat_map(|z| (0..height).map(move |y| (y, z))) {
            for (start, end) in [(0, middle), (middle, width)] {
                // SAFETY: the slots are those of the kernel, with the addresses and
                // lengths of memory that lives until the end of this function.
                match &code {
                    Some(code) => unsafe { code.function()(slots.as_ptr(), start, end, y, z) },
                    None => unsafe { steps.run(slots.as_ptr(), start, end, y, z) }.expect("the interpreter runs"),
                }
            }
        }
        let buffers = arguments.into_iter().filter_map(|argument| match argument {
            Argument::Buffer(memory, _) => Some(memory),
            Argument::Value(_) => None,
        });
        buffers.collect()
    }

    /// The memory of the buffers after the kernel ran as machine code, which has
    /// to be what the interpreter leaves.
    fn buffers(&self) -> Vec<Vec<u64>> {
        let made = self.run(Engine::JIT);
        assert!(made == self.run(Engine::Interpreter), "machine code and the interpreter differ");
        made
    }
}

#[test]
fn scalars_are_loaded_and_stored_at_their_place_and_size() {
    for scalar in Scalar::ALL.into_iter().filter(|scalar| *scalar != Scalar::Bool) {
        // The stride and the offset of the source, and of the destination:
        // elements that are the scalar, and scalars in larger elements.
        let alone = scalar.bytes();
        let layouts = [(alone, 0, alone, 0), (24, 8, 40, 16), (4096, 2000, 24, 0), (65536, 40000, 65536, 48000)];
        for (from_stride, from_offset, to_stride, to_offset) in layouts {
            const ELEMENTS: u32 = 5;
            let record = move || {
                let (x, out) = (Record::buffer(from_stride, false), Record::buffer(to_stride, true));
                let i = Record::id();
                Record::store(out, i, to_offset, Record::load(x, i, from_offset, scalar));
            };
            let source = Argument::bytes(from_stride, ELEMENTS, 0x5a);
            let Argument::Buffer(mut words, _) = source else { unreachable!() };
            let mut bytes: Vec<u8> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
            let values: Vec<u64> = (0..ELEMENTS as u64).map(|element| Mix::of(element) & scalar.mask()).collect();
            let size = scalar.bytes() as usize;
            for (element, value) in values.iter().enumerate() {
                let at = element * from_stride as usize + from_offset as usize;
                // (The low bytes of the value, in the order of this machine.)
                let low = if cfg!(target_endian = "little") { 0 } else { 8 - size };
                bytes[at..at + size].copy_from_slice(&value.to_ne_bytes()[low..low + size]);
            }
            for (word, chunk) in words.iter_mut().zip(bytes.chunks(8)) {
                *word = u64::from_ne_bytes(chunk.try_into().expect("whole words"));
            }
            let arguments = vec![Argument::Buffer(words, ELEMENTS), Argument::bytes(to_stride, ELEMENTS, 0xa5)];
            let results = Call::new(record, arguments, ELEMENTS).buffers().remove(1);
            let results: Vec<u8> = results.iter().flat_map(|word| word.to_ne_bytes()).collect();
            // Every byte is what it was, but those of the scalars.
            let mut expected = vec![0xa5u8; results.len()];
            for (element, value) in values.iter().enumerate() {
                let at = element * to_stride as usize + to_offset as usize;
                let low = if cfg!(target_endian = "little") { 0 } else { 8 - size };
                expected[at..at + size].copy_from_slice(&value.to_ne_bytes()[low..low + size]);
            }
            let layout = (from_stride, from_offset, to_stride, to_offset);
            assert!(results == expected, "a {} at {layout:?} is copied to another place, or not whole", scalar.name());
        }
    }
}

#[test]
fn arguments_arrive_from_every_slot() {
    // Many values before the ones that are read: their slots are far from the
    // start of the block.
    const BEFORE: usize = 5000;
    let read = [Scalar::Bool, Scalar::U8, Scalar::I8, Scalar::U16, Scalar::I16, Scalar::U32, Scalar::I32];
    let read: Vec<Scalar> = read.into_iter().chain([Scalar::U64, Scalar::I64, Scalar::F32, Scalar::F64]).collect();
    let values: Vec<u64> =
        read.iter().enumerate().map(|(number, scalar)| Mix::of(number as u64) & scalar.mask()).collect();
    for before in [0, BEFORE] {
        let kinds = read.clone();
        let record = move || {
            for _ in 0..before {
                Record::parameter(Scalar::U32);
            }
            let parameters: Vec<Value> = kinds.iter().map(|scalar| Record::parameter(*scalar)).collect();
            let (x, out) = (Record::buffer(8, false), Record::buffer(8, true));
            let i = Record::id();
            let count = Record::index(parameters.len() as u32 + 7);
            let base = Record::binary(BinaryOp::Mul, i, count);
            let mut results: Vec<Value> = parameters.into_iter().map(Record::to_bits).collect();
            let grid = [Operation::Size(Axis::X), Operation::Size(Axis::Y), Operation::Size(Axis::Z)];
            let grid = grid.into_iter().chain([Operation::Id(Axis::Y), Operation::Id(Axis::Z), Operation::Length(x)]);
            results.extend(grid.map(|operation| Record::with(|builder| builder.compute(operation))));
            results.push(Record::load(x, Record::index(1), 0, Scalar::U64));
            for (number, result) in results.into_iter().enumerate() {
                let index = Record::binary(BinaryOp::Add, base, Record::index(number as u32));
                Record::store(out, index, 0, Record::cast(result, Scalar::U64));
            }
        };
        let (size, each) = ([5u32, 3, 2], read.len() + 7);
        let mut arguments = vec![Argument::Value(0); before];
        arguments.extend(values.iter().map(|bits| Argument::Value(*bits)));
        arguments.extend([Argument::words(&[11, 22, 33]), Argument::words(&vec![0; each * 5])]);
        let mut call = Call::new(record, arguments, size[0]);
        call.size = size;
        let results = call.buffers().remove(1);
        // The last row that ran was at the highest y and z.
        let grid = [5, 3, 2, 2, 1, 3, 22];
        for (invocation, results) in results.chunks(each).enumerate() {
            let expected: Vec<u64> = values.iter().copied().chain(grid).collect();
            assert!(results == expected, "with {before} values before, invocation {invocation} sees {results:x?}");
        }
    }
}

#[test]
fn many_values_at_once_keep_their_bits() {
    const LIVE: usize = 150;
    const INVOCATIONS: u32 = 7;
    let inputs: Vec<u64> = (0..LIVE as u64).map(Mix::of).collect();
    let record = || {
        let (x, out) = (Record::buffer(8, false), Record::buffer(8, true));
        let i = Record::id();
        let wide = Record::cast(i, Scalar::U64);
        let (mut integers, mut floats) = (Vec::new(), Vec::new());
        for number in 0..LIVE {
            let loaded = Record::load(x, Record::index(number as u32), 0, Scalar::U64);
            let integer = Record::binary(BinaryOp::Xor, loaded, wide);
            integers.push(Record::binary(BinaryOp::Add, integer, Record::constant(Scalar::U64, number as u64)));
            let float = Record::cast(Record::cast(integer, Scalar::U16), Scalar::F64);
            floats.push(Record::binary(BinaryOp::Mul, float, Record::constant(Scalar::F64, 1.5f64.to_bits())));
        }
        // From here on, all of them are needed.
        let (mut sum, mut total) = (integers[LIVE - 1], floats[LIVE - 1]);
        let factor = Record::constant(Scalar::U64, 31);
        for number in (0..LIVE - 1).rev() {
            sum = Record::binary(BinaryOp::Add, Record::binary(BinaryOp::Mul, sum, factor), integers[number]);
            total = Record::binary(BinaryOp::Sub, total, floats[number]);
        }
        let first = Record::binary(BinaryOp::Mul, i, Record::index(2));
        Record::store(out, first, 0, sum);
        Record::store(out, Record::binary(BinaryOp::Add, first, Record::index(1)), 0, Record::to_bits(total));
    };
    let arguments = vec![Argument::words(&inputs), Argument::words(&[0; 2 * INVOCATIONS as usize])];
    let results = Call::new(record, arguments, INVOCATIONS).buffers().remove(1);
    for (i, results) in results.chunks(2).enumerate() {
        let integers: Vec<u64> =
            inputs.iter().enumerate().map(|(number, x)| (x ^ i as u64).wrapping_add(number as u64)).collect();
        let floats: Vec<f64> = inputs.iter().map(|x| ((x ^ i as u64) as u16) as f64 * 1.5).collect();
        let (mut sum, mut total) = (integers[LIVE - 1], floats[LIVE - 1]);
        for number in (0..LIVE - 1).rev() {
            sum = sum.wrapping_mul(31).wrapping_add(integers[number]);
            total -= floats[number];
        }
        assert_eq!(results, [sum, total.to_bits()], "invocation {i}");
    }
}

#[test]
fn loops_carry_more_variables_than_there_are_registers() {
    const VARIABLES: usize = 48;
    const INVOCATIONS: u32 = 6;
    let inputs: Vec<u64> = (0..VARIABLES as u64).map(|number| Mix::of(number + 100)).collect();
    let record = || {
        let (x, out) = (Record::buffer(8, false), Record::buffer(8, true));
        let i = Record::id();
        let mut variables = Vec::new();
        for number in 0..VARIABLES {
            let loaded = Record::load(x, Record::index(number as u32), 0, Scalar::U64);
            // Half of them are integers, half are floats.
            variables.push(match number % 2 {
                0 => loaded,
                _ => Record::cast(Record::cast(loaded, Scalar::U8), Scalar::F64),
            });
        }
        let rounds = Record::binary(BinaryOp::Add, i, Record::index(2));
        Record::count(Record::index(0), rounds, &mut variables, |round, variables, _| {
            let round = Record::cast(round, Scalar::U64);
            let before = variables.to_vec();
            for number in 0..VARIABLES {
                let next = before[(number + 2) % VARIABLES];
                variables[number] = match number % 2 {
                    0 => {
                        let tripled = Record::binary(BinaryOp::Mul, before[number], Record::constant(Scalar::U64, 3));
                        Record::binary(BinaryOp::Add, Record::binary(BinaryOp::Add, tripled, next), round)
                    }
                    _ => {
                        let half = Record::constant(Scalar::F64, 0.5f64.to_bits());
                        Record::binary(BinaryOp::Add, Record::binary(BinaryOp::Mul, before[number], half), next)
                    }
                };
            }
        });
        let (mut sum, mut total) = (variables[0], variables[1]);
        for number in (2..VARIABLES).step_by(2) {
            sum = Record::binary(
                BinaryOp::Xor,
                Record::binary(BinaryOp::Shl, sum, Record::constant(Scalar::U64, 1)),
                variables[number],
            );
            total = Record::binary(BinaryOp::Add, total, variables[number + 1]);
        }
        let first = Record::binary(BinaryOp::Mul, i, Record::index(2));
        Record::store(out, first, 0, sum);
        Record::store(out, Record::binary(BinaryOp::Add, first, Record::index(1)), 0, Record::to_bits(total));
    };
    let arguments = vec![Argument::words(&inputs), Argument::words(&[0; 2 * INVOCATIONS as usize])];
    let results = Call::new(record, arguments, INVOCATIONS).buffers().remove(1);
    for (i, results) in results.chunks(2).enumerate() {
        let mut integers: Vec<u64> = inputs.iter().step_by(2).copied().collect();
        let mut floats: Vec<f64> = inputs.iter().skip(1).step_by(2).map(|x| *x as u8 as f64).collect();
        for round in 0..i as u64 + 2 {
            let (before, half) = (integers.clone(), floats.clone());
            for number in 0..VARIABLES / 2 {
                let next = (number + 1) % (VARIABLES / 2);
                integers[number] = before[number].wrapping_mul(3).wrapping_add(before[next]).wrapping_add(round);
                floats[number] = half[number] * 0.5 + half[next];
            }
        }
        let sum = integers.iter().copied().reduce(|sum, x| sum << 1 ^ x).expect("there are variables");
        let total = floats.iter().copied().reduce(|total, x| total + x).expect("there are variables");
        assert_eq!(results, [sum, total.to_bits()], "invocation {i}");
    }
}

#[test]
fn blocks_nest_as_deep_as_kernels_may() {
    // The body of the kernel is the first of the blocks.
    const DEPTH: u32 = Validator::DEPTH - 1;
    fn nest(level: u32, value: Value, out: u32, i: Value) {
        if level == DEPTH {
            return;
        }
        let reached = Record::binary(BinaryOp::Lt, Record::constant(Scalar::U64, level as u64), value);
        Record::when(reached, || {
            Record::store(out, i, 0, Record::constant(Scalar::U64, level as u64 + 1));
            nest(level + 1, value, out, i);
        });
    }
    let inputs: Vec<u64> = (0..DEPTH as u64 + 40).step_by(3).chain([u64::MAX]).collect();
    // With indices that are checked, each store stands in a block of its own.
    for checked in [false, true] {
        let record = move || {
            let (x, out) = (Record::buffer(8, false), Record::buffer(8, true));
            let i = Record::id();
            let value = Record::load(x, i, 0, Scalar::U64);
            if !checked {
                // SAFETY: every index of the kernel is inside of its buffer.
                Record::with(|builder| unsafe { builder.set_unchecked(true) });
            }
            nest(0, value, out, i);
        };
        let arguments = vec![Argument::words(&inputs), Argument::words(&vec![0; inputs.len()])];
        let results = Call::new(record, arguments, inputs.len() as u32).buffers().remove(1);
        let expected: Vec<u64> = inputs.iter().map(|value| (*value).min(DEPTH as u64)).collect();
        assert_eq!(results, expected, "checked: {checked}");
    }
}

#[test]
fn loops_nest_as_deep_as_kernels_may() {
    const DEPTH: u32 = Validator::DEPTH - 1;
    /// Loops inside of loops: every third is a `Loop` that is left after one
    /// round, and the outer ones of the others go around twice.
    fn nest(level: u32, rounds: Value, variables: &mut [Value]) {
        if level == DEPTH {
            variables[0] = Record::binary(BinaryOp::Add, variables[0], Record::constant(Scalar::U64, 1));
            return;
        }
        if level % 3 == 2 {
            return Record::repeat(variables, |variables, repeat| {
                nest(level + 1, rounds, variables);
                Record::with(|builder| repeat.leave(builder, variables, Statement::Break));
            });
        }
        let end = if level < 12 { rounds } else { Record::index(1) };
        Record::count(Record::index(0), end, variables, |_, variables, _| nest(level + 1, rounds, variables));
    }
    let inputs = [0u64, 1, 2];
    let record = || {
        let (x, out) = (Record::buffer(8, false), Record::buffer(8, true));
        let rounds = Record::cast(Record::input(x, Scalar::U64), Scalar::U32);
        let mut variables = [Record::constant(Scalar::U64, 0)];
        nest(0, rounds, &mut variables);
        Record::output(out, variables[0]);
    };
    let arguments = vec![Argument::words(&inputs), Argument::words(&[0; 3])];
    let results = Call::new(record, arguments, 3).buffers().remove(1);
    // Eight of the first twelve loops count to `rounds`.
    assert_eq!(results, [0, 1, 256]);
}

#[test]
fn loops_count_with_every_type_of_integer() {
    let cases: [(Scalar, i128, i128); 26] = [
        (Scalar::I8, -3, 4),
        (Scalar::I8, 120, 127),
        (Scalar::I8, -128, -125),
        (Scalar::I8, 5, -5),
        (Scalar::I8, 7, 7),
        (Scalar::U8, 250, 255),
        (Scalar::U8, 126, 130),
        (Scalar::U8, 3, 2),
        (Scalar::I16, -2, 2),
        (Scalar::I16, 32760, 32767),
        (Scalar::I16, -32768, -32760),
        (Scalar::U16, 65530, 65535),
        (Scalar::U16, 32766, 32770),
        (Scalar::I32, -2, 3),
        (Scalar::I32, i32::MAX as i128 - 2, i32::MAX as i128),
        (Scalar::I32, 3, -2),
        (Scalar::U32, u32::MAX as i128 - 3, u32::MAX as i128),
        (Scalar::U32, 0x7fff_fffe, 0x8000_0002),
        (Scalar::U32, 9, 0),
        (Scalar::I64, -2, 2),
        (Scalar::I64, i64::MIN as i128, i64::MIN as i128 + 3),
        (Scalar::I64, 0xffff_fffe, 0x1_0000_0002),
        (Scalar::I64, 1, -1),
        (Scalar::U64, u64::MAX as i128 - 3, u64::MAX as i128),
        (Scalar::U64, i64::MAX as i128 - 1, i64::MAX as i128 + 3),
        (Scalar::U64, 0xffff_fffe, 0x1_0000_0002),
    ];
    for (scalar, start, end) in cases {
        let (start, end) = (start as u64 & scalar.mask(), end as u64 & scalar.mask());
        let record = move || {
            let (x, out) = (Record::buffer(8, false), Record::buffer(8, true));
            let i = Record::id();
            let start = Record::from_bits(Record::load(x, Record::index(0), 0, Scalar::U64), scalar);
            let end = Record::from_bits(Record::load(x, Record::index(1), 0, Scalar::U64), scalar);
            let mut variables = [Record::constant(Scalar::U64, 0), Record::constant(Scalar::U64, 0)];
            Record::count(start, end, &mut variables, |counter, variables, _| {
                variables[0] = Record::binary(BinaryOp::Add, variables[0], Record::constant(Scalar::U64, 1));
                variables[1] = Record::binary(BinaryOp::Add, variables[1], Record::to_bits(counter));
            });
            let first = Record::binary(BinaryOp::Mul, i, Record::index(2));
            Record::store(out, first, 0, variables[0]);
            Record::store(out, Record::binary(BinaryOp::Add, first, Record::index(1)), 0, variables[1]);
        };
        let arguments = vec![Argument::words(&[start, end]), Argument::words(&[0; 4])];
        let results = Call::new(record, arguments, 2).buffers().remove(1);
        // A `For` runs while `counter < end`, compared by the sign of the type.
        let (mut counter, mut rounds, mut sum) = (start, 0u64, 0u64);
        while Arithmetic::binary(BinaryOp::Lt, scalar, counter, end) == Some(1) {
            (rounds, sum) = (rounds + 1, sum.wrapping_add(counter));
            counter = Arithmetic::binary(BinaryOp::Add, scalar, counter, 1).expect("integers are added");
        }
        assert_eq!(results, [rounds, sum, rounds, sum], "{} from {start:#x} to {end:#x}", scalar.name());
    }
}

#[test]
fn loops_are_left_repeated_and_returned_from() {
    const MARK: u64 = 0xfeed;
    let inputs: Vec<u64> = (0..14).collect();
    let record = || {
        let (x, out, early) = (Record::buffer(8, false), Record::buffer(8, true), Record::buffer(8, true));
        let i = Record::id();
        let value = Record::load(x, i, 0, Scalar::U64);
        let number = |number: u64| Record::constant(Scalar::U64, number);
        // Nothing is written for zero.
        Record::leave(None, Record::binary(BinaryOp::Eq, value, number(0)), &[], Statement::Return);
        let mut variables = [number(0)];
        Record::count(number(0), number(10), &mut variables, |j, variables, outer| {
            Record::leave(Some(outer), Record::binary(BinaryOp::Eq, j, value), variables, Statement::Break);
            let odd = Record::binary(BinaryOp::Eq, Record::binary(BinaryOp::Rem, j, number(2)), number(1));
            Record::leave(Some(outer), odd, variables, Statement::Continue);
            variables[0] = Record::binary(BinaryOp::Add, variables[0], j);
            let mut inner = [number(0), variables[0]];
            Record::repeat(&mut inner, |inner, repeat| {
                inner[0] = Record::binary(BinaryOp::Add, inner[0], number(1));
                Record::leave(Some(repeat), Record::binary(BinaryOp::Lt, j, inner[0]), inner, Statement::Break);
                inner[1] = Record::binary(BinaryOp::Add, inner[1], number(100));
                // From inside of two loops, straight to the next invocation.
                let thirteen = Record::binary(BinaryOp::Eq, value, number(13));
                let late = Record::binary(BinaryOp::Eq, inner[0], number(3));
                Record::when(Record::binary(BinaryOp::And, thirteen, late), || {
                    Record::store(early, i, 0, inner[1]);
                    Record::with(|builder| builder.exit(Statement::Return));
                });
            });
            variables[0] = inner[1];
        });
        Record::store(out, i, 0, variables[0]);
    };
    let marks = vec![MARK; inputs.len()];
    let arguments = vec![Argument::words(&inputs), Argument::words(&marks), Argument::words(&marks)];
    let mut results = Call::new(record, arguments, inputs.len() as u32).buffers();
    let (early, out) = (results.remove(2), results.remove(1));
    for (value, (out, early)) in inputs.iter().zip(out.into_iter().zip(early)) {
        let expected = (|| {
            if *value == 0 {
                return (MARK, MARK);
            }
            let mut sum = 0;
            for j in 0..10 {
                if j == *value {
                    break;
                }
                if j % 2 == 1 {
                    continue;
                }
                sum += j;
                let mut k = 0;
                loop {
                    k += 1;
                    if j < k {
                        break;
                    }
                    sum += 100;
                    if *value == 13 && k == 3 {
                        return (MARK, sum);
                    }
                }
            }
            (sum, MARK)
        })();
        assert_eq!((out, early), expected, "the value {value}");
    }
}

#[test]
fn arrays_hold_every_type_and_fill_the_stack() {
    // The arrays of a kernel may take this many bytes.
    let most = Target::processor().arrays;
    for scalar in Scalar::ALL.into_iter().filter(|scalar| *scalar != Scalar::Bool) {
        let length = (most - 4096) / scalar.bytes();
        let record = move || {
            let (x, out) = (Record::buffer(8, false), Record::buffer(8, true));
            let seed = Record::input(x, Scalar::U64);
            let small = Record::array(Scalar::U16, 3);
            let large = Record::array(scalar, length);
            let other = Record::array(Scalar::U64, 500);
            // The arrays around the large one show what is written outside of it.
            for index in 0..3 {
                Record::set(small, Record::index(index), Record::constant(Scalar::U16, 7));
            }
            Record::count(Record::index(0), Record::index(500), &mut [], |j, _, _| {
                Record::set(other, j, Record::constant(Scalar::U64, 9));
            });
            let element = |j: Value| {
                let mixed = Record::binary(
                    BinaryOp::Mul,
                    Record::binary(BinaryOp::Add, Record::cast(j, Scalar::U64), seed),
                    seed,
                );
                Record::from_bits(mixed, scalar)
            };
            Record::count(Record::index(0), Record::index(length), &mut [], |j, _, _| {
                Record::set(large, j, element(j));
            });
            let mut variables = [Record::constant(Scalar::U64, 0)];
            Record::count(Record::index(0), Record::index(length), &mut variables, |j, variables, _| {
                let loaded = Record::get(large, j);
                let same = Record::binary(BinaryOp::Eq, Record::to_bits(loaded), Record::to_bits(element(j)));
                variables[0] = Record::binary(BinaryOp::Add, variables[0], Record::cast(same, Scalar::U64));
            });
            Record::count(Record::index(0), Record::index(500), &mut variables, |j, variables, _| {
                let loaded = Record::get(other, j);
                variables[0] = Record::binary(BinaryOp::Add, variables[0], loaded);
            });
            for index in 0..3 {
                let loaded = Record::get(small, Record::index(index));
                variables[0] = Record::binary(BinaryOp::Add, variables[0], Record::cast(loaded, Scalar::U64));
            }
            Record::output(out, variables[0]);
        };
        let arguments = vec![Argument::words(&[3, 0x9e37_79b9_7f4a_7c15]), Argument::words(&[0; 2])];
        let results = Call::new(record, arguments, 2).buffers().remove(1);
        let expected = length as u64 + 500 * 9 + 3 * 7;
        assert_eq!(results, [expected; 2], "an array of {length} {}", scalar.name());
    }
}

/// A kernel that needs `live` values of 64 bits at once, next to an array that
/// is as large as arrays may be.
fn live(live: u32) -> Kernel {
    let mut kernel = Builder::record(move || {
        let (x, out) = (Record::buffer(8, false), Record::buffer(8, true));
        let array = Record::array(Scalar::U64, Target::processor().arrays / 8);
        let i = Record::id();
        let wide = Record::cast(i, Scalar::U64);
        // SAFETY: every index of the kernel is inside of its buffer.
        Record::with(|builder| unsafe { builder.set_unchecked(true) });
        let load =
            |number: u32| Record::binary(BinaryOp::Add, Record::load(x, Record::index(number), 0, Scalar::U64), wide);
        let values: Vec<Value> = (0..live).map(load).collect();
        Record::set(array, Record::index(0), values[0]);
        let mut sum = Record::get(array, Record::index(0));
        for value in values.into_iter().skip(1) {
            sum = Record::binary(
                BinaryOp::Add,
                Record::binary(BinaryOp::Mul, sum, Record::constant(Scalar::U64, 3)),
                value,
            );
        }
        Record::store(out, i, 0, sum);
    });
    Validator::check(&kernel, &Target::processor()).expect("the kernel of a test is valid");
    kernel.lower(&Target::processor());
    kernel
}

#[test]
fn frames_have_a_bound() {
    let arrays = Target::processor().arrays;
    // Values without a register take 8 bytes each. Up to the bound the kernel is
    // translated, and beyond it refused.
    let fits = (jit::Code::FRAME - arrays) / 8;
    let expected = |live: u32, i: u64| {
        (0..live as u64).fold(0u64, |sum, x| sum.wrapping_mul(3).wrapping_add(Mix::of(x).wrapping_add(i)))
    };
    let inputs: Vec<u64> = (0..2 * fits as u64).map(Mix::of).collect();
    let arguments = vec![Argument::words(&inputs), Argument::words(&[0; 3])];

    let call = Call { kernel: live(fits), arguments: arguments.clone(), size: [3, 1, 1] };
    assert_eq!(call.buffers().remove(1), [expected(fits, 0), expected(fits, 1), expected(fits, 2)]);

    let too_many = fits + 64;
    let call = Call { kernel: live(too_many), arguments, size: [3, 1, 1] };
    let refused = jit::Code::new(&call.kernel);
    assert!(matches!(refused, Err(Error::Compile(_))), "{:?}", refused.map(|_| "translated"));
    assert_eq!(
        call.run(Engine::Interpreter).remove(1),
        [expected(too_many, 0), expected(too_many, 1), expected(too_many, 2)]
    );
}

#[test]
fn a_kernel_that_is_refused_runs_in_another_way() -> mibri::Result<()> {
    struct Marker;
    let live = (jit::Code::FRAME - Target::processor().arrays) / 8 + 64;
    let inputs: Vec<u64> = (0..live as u64).map(Mix::of).collect();
    let invocation = |x: &Buffer<u64>, out: &Buffer<u64>| {
        Invocation::new::<Marker>().read(x).write(out).body(move || {
            let (x, out) = (Record::buffer(8, false), Record::buffer(8, true));
            let array = Record::array(Scalar::U64, Target::processor().arrays / 8);
            let load = |number: u32| Record::load(x, Record::index(number), 0, Scalar::U64);
            let values: Vec<Value> = (0..live).map(load).collect();
            Record::set(array, Record::index(0), values[0]);
            let mut sum = Record::get(array, Record::index(0));
            for value in values.into_iter().skip(1) {
                sum = Record::binary(BinaryOp::Xor, sum, value);
            }
            Record::store(out, Record::id(), 0, sum);
        })
    };
    let expected = inputs.iter().fold(0, |sum, x| sum ^ x);

    // With machine code alone, the kernel is an error.
    let device = Devices::processor(Engine::JIT);
    let (x, out) = (device.buffer_from(&inputs)?, device.buffer::<u64>(4)?);
    let refused = device.run(invocation(&x, &out), 4);
    assert!(matches!(refused, Err(Error::Compile(_))), "{refused:?}");
    assert_eq!(out.read()?, [0; 4]);

    // With every engine, the interpreter takes it.
    let device = Device::cpu()?;
    let (x, out) = (device.buffer_from(&inputs)?, device.buffer::<u64>(4)?);
    device.run(invocation(&x, &out), 4)?;
    assert_eq!(out.read()?, [expected; 4]);
    Ok(())
}

#[test]
fn kernels_may_be_longer_than_short_jumps_reach() {
    const STEPS: u32 = 100_000;
    let inputs: Vec<u64> = vec![0, 1, 77, 0, 200];
    let record = || {
        let (x, out) = (Record::buffer(8, false), Record::buffer(8, true));
        let i = Record::id();
        let loaded = Record::load(x, i, 0, Scalar::U64);
        let start = Record::cast(loaded, Scalar::U8);
        // SAFETY: every index of the kernel is inside of its buffer.
        Record::with(|builder| unsafe { builder.set_unchecked(true) });
        Record::store(out, i, 0, Record::constant(Scalar::U64, 1000));
        // The steps stand in an `If` and in a `Loop`, so that jumps over them
        // and back go far, under a condition and without one.
        let long = Record::binary(BinaryOp::Ne, loaded, Record::constant(Scalar::U64, 0));
        Record::when(long, || {
            let mut variables = [start, Record::constant(Scalar::U32, 0)];
            Record::repeat(&mut variables, |variables, repeat| {
                let (three, one) = (Record::constant(Scalar::U8, 3), Record::constant(Scalar::U8, 1));
                for _ in 0..STEPS {
                    variables[0] =
                        Record::binary(BinaryOp::Add, Record::binary(BinaryOp::Mul, variables[0], three), one);
                }
                variables[1] = Record::binary(BinaryOp::Add, variables[1], Record::index(1));
                let done = Record::binary(BinaryOp::Eq, variables[1], Record::index(2));
                Record::leave(Some(repeat), done, variables, Statement::Break);
            });
            Record::store(out, i, 0, Record::cast(variables[0], Scalar::U64));
        });
    };
    let arguments = vec![Argument::words(&inputs), Argument::words(&vec![0; inputs.len()])];
    let call = Call::new(record, arguments, inputs.len() as u32);
    let code = jit::Code::new(&call.kernel).expect("long kernels are translated");
    // (Short jumps under a condition reach a mebibyte on AArch64.)
    assert!(code.memory().len() > 1 << 20, "the code has only {} bytes", code.memory().len());
    let results = call.buffers().remove(1);
    let expected = inputs.iter().map(|value| match value {
        0 => 1000,
        _ => (0..2 * STEPS).fold(*value as u8, |value, _| value.wrapping_mul(3).wrapping_add(1)) as u64,
    });
    assert_eq!(results, expected.collect::<Vec<u64>>());
}

/// The kernel of the atomic operation `op` on cells of a type: each invocation
/// applies the element of `values` that is its own to one of the cells.
fn atomic(op: AtomicOp, scalar: Scalar, cells: u32) -> impl FnOnce() + 'static {
    move || {
        let (values, target) = (Record::buffer(8, false), Record::buffer(scalar.bytes(), true));
        let i = Record::id();
        let value = Record::input(values, scalar);
        let cell = Record::binary(BinaryOp::Rem, i, Record::index(cells));
        Record::atomic(op, target, cell, value);
    }
}

/// Runs an atomic operation from all threads on few cells, and compares what is
/// left with the operation applied one after the other. `bits` and `cells` hold
/// the same numbers, as bits and as the type of the cells.
fn contend<T: mibri::kernel::KernelType + PartialEq + std::fmt::Debug>(
    device: &Device,
    (op, scalar): (AtomicOp, Scalar),
    bits: &[u64],
    cells: &[T],
    as_bits: impl Fn(&T) -> u64,
) -> mibri::Result<()> {
    struct Marker;
    const INVOCATIONS: u32 = 200_000;
    let values: Vec<u64> = (0..INVOCATIONS as u64).map(|i| Mix::of(i) & scalar.mask()).collect();
    let (input, target) = (device.buffer_from(&values)?, device.buffer_from(cells)?);
    let key = (Record::ATOMIC.iter().position(|other| *other == op), scalar.name());
    let invocation = Invocation::new::<Marker>().constant(&key).read(&input).write(&target);
    device.run(invocation.body(atomic(op, scalar, cells.len() as u32)), INVOCATIONS)?;
    let mut expected = bits.to_vec();
    for (i, value) in values.iter().enumerate() {
        let cell = &mut expected[i % cells.len()];
        *cell = match op {
            AtomicOp::Add => Arithmetic::binary(BinaryOp::Add, scalar, *cell, *value),
            AtomicOp::And => Arithmetic::binary(BinaryOp::And, scalar, *cell, *value),
            AtomicOp::Or => Arithmetic::binary(BinaryOp::Or, scalar, *cell, *value),
            AtomicOp::Xor => Arithmetic::binary(BinaryOp::Xor, scalar, *cell, *value),
            AtomicOp::Min => Arithmetic::binary(BinaryOp::Min, scalar, *cell, *value),
            AtomicOp::Max => Arithmetic::binary(BinaryOp::Max, scalar, *cell, *value),
            AtomicOp::Exchange => Some(*cell),
        }
        .expect("the operation exists for integers");
    }
    let left: Vec<u64> = target.read()?.iter().map(as_bits).collect();
    assert_eq!(left, expected, "{op:?} of {}", scalar.name());
    Ok(())
}

#[test]
fn atomic_operations_lose_nothing_between_threads() -> mibri::Result<()> {
    let device = Devices::processor(Engine::JIT);
    // `Exchange` leaves what came last, which threads do not agree on.
    for op in Record::ATOMIC.into_iter().filter(|op| *op != AtomicOp::Exchange) {
        // The cells start in the middle of the numbers, so that the largest and
        // the least are found by the sign of the type.
        let start = match op {
            AtomicOp::And => [u64::MAX, u64::MAX >> 1, u64::MAX << 7],
            _ => [0x8000_0000_7fff_fff0, 0x7fff_ffff_8000_0010, 3],
        };
        let of = |scalar: Scalar| start.map(|bits| bits & scalar.mask());
        contend(&device, (op, Scalar::U32), &of(Scalar::U32), &start.map(|bits| bits as u32), |cell| *cell as u64)?;
        contend(&device, (op, Scalar::I32), &of(Scalar::I32), &start.map(|bits| bits as i32), |cell| {
            *cell as u32 as u64
        })?;
        contend(&device, (op, Scalar::U64), &start, &start, |cell| *cell)?;
        contend(&device, (op, Scalar::I64), &start, &start.map(|bits| bits as i64), |cell| *cell as u64)?;
    }
    Ok(())
}

#[test]
fn an_exchange_gives_every_value_to_one_invocation() -> mibri::Result<()> {
    struct Marker;
    const INVOCATIONS: u32 = 100_000;
    let device = Devices::processor(Engine::JIT);
    for scalar in [Scalar::U32, Scalar::I64] {
        let record = move || {
            let (cell, out) = (Record::buffer(scalar.bytes(), true), Record::buffer(8, true));
            let i = Record::id();
            let own = Record::cast(Record::binary(BinaryOp::Add, i, Record::index(1)), scalar);
            let old = Record::atomic(AtomicOp::Exchange, cell, Record::index(0), own);
            Record::store(out, i, 0, Record::cast(old, Scalar::U64));
        };
        let out = device.buffer::<u64>(INVOCATIONS as usize)?;
        let invocation = Invocation::new::<Marker>().constant(&scalar.name());
        let last = match scalar {
            Scalar::U32 => {
                let cell = device.buffer::<u32>(1)?;
                device.run(invocation.write(&cell).write(&out).body(record), INVOCATIONS)?;
                cell.read()?[0] as u64
            }
            _ => {
                let cell = device.buffer::<i64>(1)?;
                device.run(invocation.write(&cell).write(&out).body(record), INVOCATIONS)?;
                cell.read()?[0] as u64
            }
        };
        // Zero was there first, and every invocation brought its own number:
        // each of them was taken once, or is left.
        let mut seen = out.read()?;
        seen.push(last);
        seen.sort_unstable();
        assert!(
            seen.into_iter().eq(0..=INVOCATIONS as u64),
            "an exchange of {} lost or doubled a value",
            scalar.name()
        );
    }
    Ok(())
}

/// The kernel that adds one to a cell with `CompareExchange`, until no other
/// invocation came between.
fn increment(scalar: Scalar) -> impl FnOnce() + 'static {
    move || {
        let cell = Record::buffer(scalar.bytes(), true);
        let zero = Record::index(0);
        let one = match scalar {
            Scalar::F32 => Record::constant(scalar, 1f32.to_bits() as u64),
            Scalar::F64 => Record::constant(scalar, 1f64.to_bits()),
            _ => Record::constant(scalar, 1),
        };
        Record::repeat(&mut [], |_, repeat| {
            let old = Record::load(cell, zero, 0, scalar);
            let new = Record::binary(BinaryOp::Add, old, one);
            let seen = Record::compare_exchange(cell, zero, 0, old, new);
            let done = Record::binary(BinaryOp::Eq, Record::to_bits(seen), Record::to_bits(old));
            Record::leave(Some(repeat), done, &[], Statement::Break);
        });
    }
}

#[test]
fn compare_exchange_counts_across_threads() -> mibri::Result<()> {
    struct Marker;
    const INVOCATIONS: u32 = 100_000;
    let device = Devices::processor(Engine::JIT);
    let invocation = |scalar: Scalar| Invocation::new::<Marker>().constant(&scalar.name());

    let cell = device.buffer_from(&[u32::MAX - 5])?;
    device.run(invocation(Scalar::U32).write(&cell).body(increment(Scalar::U32)), INVOCATIONS)?;
    assert_eq!(cell.read()?, [INVOCATIONS - 6]);

    let cell = device.buffer_from(&[i32::MAX - 5])?;
    device.run(invocation(Scalar::I32).write(&cell).body(increment(Scalar::I32)), INVOCATIONS)?;
    assert_eq!(cell.read()?, [(i32::MAX - 5).wrapping_add(INVOCATIONS as i32)]);

    let cell = device.buffer_from(&[u64::MAX - 5])?;
    device.run(invocation(Scalar::U64).write(&cell).body(increment(Scalar::U64)), INVOCATIONS)?;
    assert_eq!(cell.read()?, [INVOCATIONS as u64 - 6]);

    let cell = device.buffer_from(&[-7i64])?;
    device.run(invocation(Scalar::I64).write(&cell).body(increment(Scalar::I64)), INVOCATIONS)?;
    assert_eq!(cell.read()?, [INVOCATIONS as i64 - 7]);

    // Floats are compared by their bits: -0 is not +0.
    let cell = device.buffer_from(&[-0.0f32])?;
    device.run(invocation(Scalar::F32).write(&cell).body(increment(Scalar::F32)), INVOCATIONS)?;
    assert_eq!(cell.read()?, [INVOCATIONS as f32]);

    let cell = device.buffer_from(&[0.5f64])?;
    device.run(invocation(Scalar::F64).write(&cell).body(increment(Scalar::F64)), INVOCATIONS)?;
    assert_eq!(cell.read()?, [INVOCATIONS as f64 + 0.5]);
    Ok(())
}

#[test]
fn compare_exchange_compares_bits_and_gives_the_old_value() {
    for scalar in [Scalar::U32, Scalar::I32, Scalar::F32, Scalar::U64, Scalar::I64, Scalar::F64] {
        // Zeros of both signs and two NaNs are equal or not as numbers, and
        // differ in their bits.
        let special: [u64; 5] = match scalar {
            Scalar::F32 | Scalar::U32 | Scalar::I32 => [0, 0x8000_0000, 0x7fc0_0000, 0x7fc0_0001, 0x3f80_0000],
            _ => [0, 1 << 63, 0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_0001, 0x3ff0_0000_0000_0000],
        };
        let pairs = special.iter().flat_map(|cell| special.iter().map(|expected| (*cell, *expected)));
        let (cells, expected): (Vec<u64>, Vec<u64>) = pairs.unzip();
        let count = cells.len();
        let record = move || {
            let (cell, out) = (Record::buffer(8, true), Record::buffer(8, true));
            let x = Record::buffer(8, false);
            let i = Record::id();
            let expected = Record::input(x, scalar);
            let new = Record::from_bits(Record::constant(Scalar::U64, 0x1234), scalar);
            // (On a machine that stores the low bytes last, they are the second half of the word.)
            let low = if cfg!(target_endian = "little") { 0 } else { 8 - scalar.bytes() };
            let old = Record::compare_exchange(cell, i, low, expected, new);
            Record::output(out, old);
        };
        // (The constant folds into the bits of the type.)
        let arguments = vec![Argument::words(&cells), Argument::words(&vec![0; count]), Argument::words(&expected)];
        let mut results = Call::new(record, arguments, count as u32).buffers();
        let (old, left) = (results.remove(1), results.remove(0));
        for number in 0..count {
            let stored = if cells[number] == expected[number] { 0x1234 } else { cells[number] };
            let seen = (old[number], left[number]);
            assert_eq!(
                seen,
                (cells[number], stored),
                "{}: {:#x} for {:#x}",
                scalar.name(),
                cells[number],
                expected[number]
            );
        }
    }
}

#[test]
fn a_value_that_was_loaded_does_not_change() -> mibri::Result<()> {
    struct Marker;
    const INVOCATIONS: u32 = 200_000;
    let device = Devices::processor(Engine::JIT);
    let (cell, out) = (device.buffer::<u32>(1)?, device.buffer::<u32>(INVOCATIONS as usize)?);
    let invocation = Invocation::new::<Marker>().write(&cell).write(&out).body(|| {
        let (cell, out) = (Record::buffer(4, true), Record::buffer(4, true));
        let i = Record::id();
        // Other invocations change the cell all the time.
        Record::atomic(AtomicOp::Add, cell, Record::index(0), Record::index(1));
        let loaded = Record::load(cell, Record::index(0), 0, Scalar::U32);
        // More values than registers stay needed between two uses of it.
        let others: Vec<Value> =
            (0..64).map(|number| Record::binary(BinaryOp::Add, i, Record::index(number + 1))).collect();
        // The same sum in two orders, which the builder takes for two values.
        let first = others.iter().fold(loaded, |sum, other| Record::binary(BinaryOp::Add, sum, *other));
        let again = others.iter().rev().fold(loaded, |sum, other| Record::binary(BinaryOp::Add, sum, *other));
        let twice = Record::binary(BinaryOp::Sub, Record::binary(BinaryOp::Add, loaded, loaded), loaded);
        let differ = Record::binary(
            BinaryOp::Or,
            Record::binary(BinaryOp::Xor, first, again),
            Record::binary(BinaryOp::Xor, twice, loaded),
        );
        Record::store(out, i, 0, differ);
    });
    device.run(invocation, INVOCATIONS)?;
    assert!(out.read()?.iter().all(|differ| *differ == 0), "a value was read twice");
    assert_eq!(cell.read()?, [INVOCATIONS]);
    Ok(())
}

/// A kernel for rows that is written statement by statement: forms that are
/// right, and that the builder does not happen to give.
struct Hand {
    kernel: Kernel,
    /// The counter of the loop along the row.
    i: Value,
}

impl Hand {
    /// More values than a processor has registers.
    const MANY: u32 = 40;

    fn new(parameters: Vec<Parameter>) -> Self {
        let mut kernel = Kernel {
            shape: Shape::Row,
            parameters,
            types: Vec::new(),
            locals: Vec::new(),
            arrays: Vec::new(),
            body: Block::new(),
            trusted: true,
        };
        let i = kernel.value(Scalar::U32);
        Self { kernel, i }
    }

    fn compute(&mut self, block: &mut Block, operation: Operation) -> Value {
        let value = self.kernel.value(self.kernel.result(&operation));
        block.push(Statement::Compute(value, operation));
        value
    }

    fn constant(&mut self, block: &mut Block, scalar: Scalar, bits: u64) -> Value {
        self.compute(block, Operation::Constant(scalar, bits))
    }

    fn binary(&mut self, block: &mut Block, op: BinaryOp, a: Value, b: Value) -> Value {
        self.compute(block, Operation::Binary(op, a, b))
    }

    fn local(&mut self, scalar: Scalar) -> Local {
        self.kernel.locals.push(scalar);
        Local(self.kernel.locals.len() as u32 - 1)
    }

    /// The place of the element `index + displacement` of a buffer.
    fn access(buffer: u32, index: Value, displacement: i32, offset: u32) -> Access {
        Access { buffer, index, displacement, offset, checked: false }
    }

    /// `out[i] = out[i] * 31 + value`, for buffers of `u64`.
    fn collect(&mut self, block: &mut Block, out: u32, value: Value) {
        let access = Self::access(out, self.i, 0, 0);
        let old = self.compute(block, Operation::Load { access, scalar: Scalar::U64, volatile: false });
        let factor = self.constant(block, Scalar::U64, 31);
        let scaled = self.binary(block, BinaryOp::Mul, old, factor);
        let new = self.binary(block, BinaryOp::Add, scaled, value);
        block.push(Statement::Store { access, value: new });
    }

    /// Statements that need more registers than there are: the first elements of
    /// a buffer of `u64` plus `with`, which are all computed before their sum is.
    fn crowd(&mut self, block: &mut Block, buffer: u32, with: Value) -> Value {
        let values = (0..Self::MANY).map(|number| {
            let index = self.constant(block, Scalar::U32, number as u64);
            let access = Self::access(buffer, index, 0, 0);
            let loaded = self.compute(block, Operation::Load { access, scalar: Scalar::U64, volatile: false });
            self.binary(block, BinaryOp::Add, loaded, with)
        });
        let values: Vec<Value> = values.collect();
        let first = values[0];
        values.into_iter().skip(1).fold(first, |sum, value| self.binary(block, BinaryOp::Xor, sum, value))
    }

    /// What `crowd` gives for these elements.
    fn crowded(elements: &[u64], with: u64) -> u64 {
        elements[..Self::MANY as usize].iter().fold(0, |sum, element| sum ^ element.wrapping_add(with))
    }

    /// A `Loop` of `rounds` rounds around `body`, which gets the number of the
    /// round. The loop counts in a variable of its own.
    fn rounds(&mut self, block: &mut Block, rounds: u64, body: impl FnOnce(&mut Self, &mut Block, Value)) {
        let counter = self.local(Scalar::U64);
        let zero = self.constant(block, Scalar::U64, 0);
        block.push(Statement::StoreLocal(counter, zero));
        let mut inner = Block::new();
        let round = self.compute(&mut inner, Operation::LoadLocal(counter));
        body(self, &mut inner, round);
        let one = self.constant(&mut inner, Scalar::U64, 1);
        let next = self.binary(&mut inner, BinaryOp::Add, round, one);
        inner.push(Statement::StoreLocal(counter, next));
        let last = self.constant(&mut inner, Scalar::U64, rounds);
        let done = self.binary(&mut inner, BinaryOp::Eq, next, last);
        inner.push(Statement::If(done, vec![Statement::Break], Block::new()));
        block.push(Statement::Loop(inner));
    }

    /// The kernel whose invocations are `body`, which has to be one that devices
    /// may give to an engine.
    fn rows(mut self, body: Block) -> Kernel {
        let mut start = Block::new();
        let first = self.compute(&mut start, Operation::Bound(Bound::Start));
        let end = self.compute(&mut start, Operation::Bound(Bound::End));
        start.push(Statement::For { counter: self.i, start: first, end, body });
        self.kernel.body = start;
        Validator::check(&self.kernel, &Target::processor()).expect("the kernel of a test is valid");
        self.kernel
    }
}

#[test]
fn variables_keep_what_was_stored_in_an_earlier_round() {
    const ROUNDS: u64 = 6;
    let elements: Vec<u64> = (0..Hand::MANY as u64).map(Mix::of).collect();
    let buffers =
        vec![Parameter::Buffer { stride: 8, writable: false }, Parameter::Buffer { stride: 8, writable: true }];
    let fold = |values: &[u64]| values.iter().fold(0u64, |sum, value| sum.wrapping_mul(31).wrapping_add(*value));
    let crowded = |round: u64| Hand::crowded(&elements, round);
    let run = |kernel: Kernel| {
        let arguments = vec![Argument::words(&elements), Argument::words(&[0; 4])];
        Call { kernel, arguments, size: [4, 1, 1] }.buffers().remove(1)
    };

    // Stored at the start of a round, loaded in the next, and not named between.
    let mut hand = Hand::new(buffers.clone());
    let (mut body, variable) = (Block::new(), hand.local(Scalar::U64));
    let zero = hand.constant(&mut body, Scalar::U64, 0);
    body.push(Statement::StoreLocal(variable, zero));
    hand.rounds(&mut body, ROUNDS, |hand, block, round| {
        let loaded = hand.compute(block, Operation::LoadLocal(variable));
        let three = hand.constant(block, Scalar::U64, 3);
        let more = hand.binary(block, BinaryOp::Add, loaded, three);
        block.push(Statement::StoreLocal(variable, more));
        hand.collect(block, 1, loaded);
        let crowd = hand.crowd(block, 0, round);
        hand.collect(block, 1, crowd);
    });
    let expected: Vec<u64> = (0..ROUNDS).flat_map(|round| [3 * round, crowded(round)]).collect();
    assert_eq!(run(hand.rows(body)), [fold(&expected); 4], "a store at the start of a round");

    // Stored in some rounds only, under a condition.
    let mut hand = Hand::new(buffers.clone());
    let (mut body, variable) = (Block::new(), hand.local(Scalar::U64));
    let seven = hand.constant(&mut body, Scalar::U64, 7);
    body.push(Statement::StoreLocal(variable, seven));
    hand.rounds(&mut body, ROUNDS, |hand, block, round| {
        let (one, zero) = (hand.constant(block, Scalar::U64, 1), hand.constant(block, Scalar::U64, 0));
        let low = hand.binary(block, BinaryOp::And, round, one);
        let odd = hand.binary(block, BinaryOp::Ne, low, zero);
        let mut then = Block::new();
        let ten = hand.constant(&mut then, Scalar::U64, 10);
        let tens = hand.binary(&mut then, BinaryOp::Mul, round, ten);
        then.push(Statement::StoreLocal(variable, tens));
        block.push(Statement::If(odd, then, Block::new()));
        let loaded = hand.compute(block, Operation::LoadLocal(variable));
        hand.collect(block, 1, loaded);
        let crowd = hand.crowd(block, 0, round);
        hand.collect(block, 1, crowd);
    });
    let stored = |round: u64| if round == 0 { 7 } else { 10 * (round - (1 - round % 2)) };
    let expected: Vec<u64> = (0..ROUNDS).flat_map(|round| [stored(round), crowded(round)]).collect();
    assert_eq!(run(hand.rows(body)), [fold(&expected); 4], "a store in some rounds");

    // Stored in a loop that has no rounds for some invocations, and loaded in
    // every round of the loop after it.
    let mut hand = Hand::new(buffers);
    let (mut body, variable) = (Block::new(), hand.local(Scalar::U64));
    let five = hand.constant(&mut body, Scalar::U64, 5);
    body.push(Statement::StoreLocal(variable, five));
    let (counter, zero) = (hand.kernel.value(Scalar::U32), hand.constant(&mut body, Scalar::U32, 0));
    let two = hand.constant(&mut body, Scalar::U32, 2);
    let end = hand.binary(&mut body, BinaryOp::Rem, hand.i, two);
    let mut inner = Block::new();
    let hundred = hand.constant(&mut inner, Scalar::U64, 100);
    inner.push(Statement::StoreLocal(variable, hundred));
    body.push(Statement::For { counter, start: zero, end, body: inner });
    hand.rounds(&mut body, ROUNDS, |hand, block, round| {
        let loaded = hand.compute(block, Operation::LoadLocal(variable));
        hand.collect(block, 1, loaded);
        let crowd = hand.crowd(block, 0, round);
        hand.collect(block, 1, crowd);
    });
    let expected =
        |i: u64| (0..ROUNDS).flat_map(|round| [if i % 2 == 0 { 5 } else { 100 }, crowded(round)]).collect::<Vec<u64>>();
    let results = run(hand.rows(body));
    assert_eq!(results, [0, 1, 2, 3].map(|i| fold(&expected(i))), "a store in a loop before");
}

#[test]
fn elements_are_reached_from_an_index_and_a_distance() {
    // The elements that are read and written lie this far into their buffers, so
    // that an index before them exists for every distance.
    const FAR: u32 = 70_000;
    const INVOCATIONS: u32 = 5;
    let distances: [i32; 15] = [-70_000, -4097, -300, -129, -33, -5, -1, 0, 1, 7, 31, 300, 4096, 5000, 70_000];
    // (the size of a scalar, the stride of the elements, the offset in them)
    let layouts: [(u32, u32, u32); 7] =
        [(1, 1, 0), (2, 2, 0), (4, 4, 0), (8, 8, 0), (4, 24, 8), (8, 40, 16), (8, 65536, 256)];
    for (bytes, stride, offset) in layouts {
        // Strides that take the constant part of the address beyond 2^24 are
        // tried with few distances: their buffers are large.
        let distances: Vec<i32> =
            distances.into_iter().filter(|distance| stride < 65536 || distance.abs() <= 300).collect();
        let far = if stride < 65536 { FAR } else { 300 };
        let scalar = [Scalar::U8, Scalar::U16, Scalar::U32, Scalar::U64][bytes.trailing_zeros() as usize];
        let length = far + INVOCATIONS;
        for distance in distances {
            let buffer = |writable: bool| Parameter::Buffer { stride, writable };
            let mut hand = Hand::new(vec![buffer(false), buffer(true), buffer(true)]);
            let mut body = Block::new();
            let before = hand.constant(&mut body, Scalar::U32, (far as i64 - distance as i64) as u64);
            let index = hand.binary(&mut body, BinaryOp::Add, hand.i, before);
            let access = |buffer: u32| Hand::access(buffer, index, distance, offset);
            let loaded = hand.compute(&mut body, Operation::Load { access: access(0), scalar, volatile: false });
            body.push(Statement::Store { access: access(1), value: loaded });
            // Atomic operations take the same places.
            if bytes >= 4 {
                let old =
                    hand.compute(&mut body, Operation::Atomic { op: AtomicOp::Add, access: access(2), value: loaded });
                let sum = hand.binary(&mut body, BinaryOp::Add, old, loaded);
                let one = hand.constant(&mut body, scalar, 1);
                let new = hand.binary(&mut body, BinaryOp::Add, sum, one);
                hand.compute(&mut body, Operation::CompareExchange { access: access(2), expected: sum, new });
            }
            let kernel = hand.rows(body);

            // Every scalar of the source says where it lies.
            let words = (stride as usize * length as usize).div_ceil(8);
            let mut source = vec![0u8; words * 8];
            let low = if cfg!(target_endian = "little") { 0 } else { 8 - bytes as usize };
            let value = |element: u32| Mix::of(element as u64) & scalar.mask();
            for element in 0..length {
                let at = element as usize * stride as usize + offset as usize;
                source[at..at + bytes as usize]
                    .copy_from_slice(&value(element).to_ne_bytes()[low..low + bytes as usize]);
            }
            let source = source.chunks(8).map(|chunk| u64::from_ne_bytes(chunk.try_into().expect("whole words")));
            let arguments = vec![
                Argument::Buffer(source.collect(), length),
                Argument::bytes(stride, length, 0xa5),
                Argument::bytes(stride, length, 0),
            ];
            let mut results = Call { kernel, arguments, size: [INVOCATIONS, 1, 1] }.buffers();
            let (changed, stored) = (results.remove(2), results.remove(1));
            let bytes_of = |words: Vec<u64>| words.into_iter().flat_map(u64::to_ne_bytes).collect::<Vec<u8>>();
            let (changed, stored) = (bytes_of(changed), bytes_of(stored));
            let (mut expected_stored, mut expected_changed) = (vec![0xa5u8; stored.len()], vec![0u8; changed.len()]);
            for element in far..far + INVOCATIONS {
                let at = element as usize * stride as usize + offset as usize;
                let bits = value(element);
                expected_stored[at..at + bytes as usize]
                    .copy_from_slice(&bits.to_ne_bytes()[low..low + bytes as usize]);
                if bytes >= 4 {
                    // Zero plus the value, which is what was expected there: so
                    // one more is stored.
                    let bits = Arithmetic::binary(BinaryOp::Add, scalar, bits, 1).expect("integers are added");
                    expected_changed[at..at + bytes as usize]
                        .copy_from_slice(&bits.to_ne_bytes()[low..low + bytes as usize]);
                }
            }
            let layout = (bytes, stride, offset, distance);
            assert!(stored == expected_stored, "scalars at {layout:?} are loaded or stored at another place");
            assert!(changed == expected_changed, "scalars at {layout:?} are changed at another place");
        }
    }
}
