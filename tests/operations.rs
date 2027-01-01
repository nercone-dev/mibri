//! Every operation on the device that is tested, compared with its definition
//! (`ir::Arithmetic`): with operands that the kernel loads, that it knows, that
//! it made of smaller or larger ones, and that another operation gave.
//!
//! `MIBRI_BACKEND` and `MIBRI_ENGINE` choose what is tested (`common::Devices`).

mod common;

use common::Devices;
use common::random::{Abilities, Random};
use mibri::ir::{Arithmetic, Axis, BinaryOp, Builder, Operation, Parameter, Scalar, UnaryOp, Value};
use mibri::{Buffer, Device, Invocation};

const UNARY: [UnaryOp; 11] = [
    UnaryOp::Neg,
    UnaryOp::Not,
    UnaryOp::Abs,
    UnaryOp::Sqrt,
    UnaryOp::Floor,
    UnaryOp::Ceil,
    UnaryOp::Trunc,
    UnaryOp::RoundEven,
    UnaryOp::CountOnes,
    UnaryOp::LeadingZeros,
    UnaryOp::TrailingZeros,
];

const BINARY: [BinaryOp; 16] = [
    BinaryOp::Add,
    BinaryOp::Sub,
    BinaryOp::Mul,
    BinaryOp::Div,
    BinaryOp::Rem,
    BinaryOp::And,
    BinaryOp::Or,
    BinaryOp::Xor,
    BinaryOp::Shl,
    BinaryOp::Shr,
    BinaryOp::Min,
    BinaryOp::Max,
    BinaryOp::Eq,
    BinaryOp::Ne,
    BinaryOp::Lt,
    BinaryOp::Le,
];

/// The device with what it can do, and the kernels that are run on it.
struct Operations {
    device: Device,
    abilities: Abilities,
}

impl Operations {
    fn new() -> Self {
        let device = Devices::tested();
        let abilities = Abilities::of(&device);
        Self { device, abilities }
    }

    /// The types that the device computes with.
    fn scalars(&self) -> Vec<Scalar> {
        Scalar::ALL.into_iter().filter(|scalar| self.abilities.float64 || *scalar != Scalar::F64).collect()
    }

    fn is_subnormal(scalar: Scalar, bits: u64) -> bool {
        match scalar {
            Scalar::F32 => f32::from_bits(bits as u32).is_subnormal(),
            Scalar::F64 => f64::from_bits(bits).is_subnormal(),
            _ => false,
        }
    }

    /// Values of a type that operations have something to do with: the edges of
    /// every type, what lies beside them, and where rounding changes.
    fn samples(&self, scalar: Scalar) -> Vec<u64> {
        let mut random = Random::new(scalar as u64 + 1);
        #[rustfmt::skip]
        let floats = [
            0.0f64, -0.0, 0.1, 0.25, 0.3, 0.5, -0.5, -0.7, 0.75, -0.75, 1.0, -1.0, 1.5, -1.5, 2.0, 2.5, -2.5, 3.0,
            3.5, 7.0, -7.0, 100.0, -100.0, 126.5, 127.0, 127.5, 128.0, -128.0, -128.5, -129.0, 255.0, 255.5, 256.0,
            32767.5, 32768.0, -32768.5, -32769.0, 65535.5, 65536.0, 16777216.0, 16777217.0, 2147483520.0,
            2147483647.0, 2147483648.0, -2147483648.0, -2147483649.0, -2147483904.0, 4294967040.0, 4294967295.0,
            4294967296.0, -3.0e9, 9.2233715e18, 9223371487098961920.0, 9223372036854775808.0,
            -9223372036854775808.0, -9223372036854777856.0, -9223373136366403584.0, 1.8446743e19,
            18446742974197923840.0, 18446744073709551616.0, 9007199254740993.0, 4503599627370495.5,
            4503599627370497.5, 0.49999999999999994, 1.0e30, -1.0e30, 1.0e-30, 1.0e-10, 1.0e-40, f64::MAX, f64::MIN,
            f64::MIN_POSITIVE, f64::EPSILON, 5.0e-324, f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
        ];
        #[rustfmt::skip]
        let integers: [i128; 64] = [
            0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 126, 127, 128, 129, 200, 254, 255,
            256, 257, 32767, 32768, 32769, 65535, 65536, 0x00ff_ffff, 0x0100_0001, 0x7fff_ffff, 0x8000_0000,
            0x8000_0001, 0xffff_ff80, 0xffff_ffff, 0x1_0000_0000, 0x0020_0000_0000_0001, i64::MAX as i128, 1 << 63,
            (1 << 63) + 1, (1 << 63) + 1025, (1 << 63) + (1 << 39) + 1, -1, -2, -3, -127, -128, -129, -32768, -32769,
            -(1 << 31), -(1 << 31) - 1, -(1 << 32),
            0x1234_5678_9abc_def0, 0x0f0f_0f0f_0f0f_0f0f, -0x0123_4567_89ab_cdef, 0x5555_5555_5555_5555,
            0xffff_e6ad, 0xafb8,
        ];
        let mask = scalar.mask();
        let mut samples: Vec<u64> = match scalar {
            Scalar::Bool => vec![0, 1],
            Scalar::F32 => {
                // The largest and the smallest numbers, halves that round to
                // either side, and NaNs of every kind.
                let single = [f32::MAX, f32::MIN, f32::MIN_POSITIVE, f32::EPSILON, 0.49999997, 8388609.5];
                let bits = [1, 0x3eff_ffff, 0x7fa0_0000, 0xffc0_0001, 0x7fc1_2345];
                let floats = floats.iter().map(|float| *float as f32).chain(single).map(|float| float.to_bits() as u64);
                floats.chain(bits).chain((0..6).map(|_| random.next() & mask)).collect()
            }
            Scalar::F64 => {
                let bits = [0x7ff4_0000_0000_0000, 0xfff8_0000_0000_0001, 0x7ff8_0000_1234_5678];
                floats.iter().map(|float| float.to_bits()).chain(bits).chain((0..6).map(|_| random.next())).collect()
            }
            _ => {
                let near = [mask - 127, mask >> 1, 1 << (scalar.bits() - 1)];
                let near = near.into_iter().flat_map(|number| [number.wrapping_sub(1), number, number.wrapping_add(1)]);
                let integers = integers.iter().map(|number| *number as u64);
                integers.chain(near).chain((0..6).map(|_| random.next())).map(|number| number & mask).collect()
            }
        };
        samples.retain(|bits| self.abilities.subnormals || !Self::is_subnormal(scalar, *bits));
        samples.sort_unstable();
        samples.dedup();
        samples
    }

    /// Runs a kernel that loads one operand of each of `operands` in every
    /// invocation, and stores the `results` values that `body` makes of them.
    /// Gives the bits of the results, invocation after invocation. `name` tells
    /// the kernel from all others.
    fn run(
        &self,
        name: String,
        operands: &[(Scalar, Vec<u64>)],
        results: usize,
        body: impl FnOnce(&mut Builder, &[Value]) -> Vec<Value> + 'static,
    ) -> Vec<u64> {
        struct Kernel;
        // A scalar lies at the low end of an element of 64 bits.
        let place = |scalar: Scalar| if cfg!(target_endian = "big") { 8 - scalar.bytes() } else { 0 };
        let invocations = operands[0].1.len();
        let inputs: Vec<Buffer<u64>> =
            operands.iter().map(|(_, bits)| self.device.buffer_from(bits).expect("a buffer")).collect();
        let out = self.device.buffer::<u64>(invocations * results).expect("a buffer");
        let kinds: Vec<Scalar> = operands.iter().map(|(scalar, _)| *scalar).collect();
        let invocation = Invocation::new::<Kernel>().constant(&name);
        let invocation = inputs.iter().fold(invocation, |invocation, input| invocation.read(input)).write(&out);
        let record = move |builder: &mut Builder| {
            let buffers: Vec<u32> =
                kinds.iter().map(|_| builder.parameter(Parameter::Buffer { stride: 8, writable: false })).collect();
            let out = builder.parameter(Parameter::Buffer { stride: 8, writable: true });
            let id = builder.compute(Operation::Id(Axis::X));
            let mut loaded = Vec::new();
            for (kind, buffer) in kinds.iter().zip(buffers) {
                // Buffers hold no `bool`: it is made of a byte.
                loaded.push(match kind {
                    Scalar::Bool => {
                        let (byte, zero) =
                            (builder.load(buffer, id, place(Scalar::U8), Scalar::U8), builder.constant(Scalar::U8, 0));
                        builder.binary(BinaryOp::Ne, byte, zero)
                    }
                    _ => builder.load(buffer, id, place(*kind), *kind),
                });
            }
            let values = body(builder, &loaded);
            assert_eq!(values.len(), results, "{} values are stored", values.len());
            let each = builder.constant(Scalar::U32, results as u64);
            let first = builder.binary(BinaryOp::Mul, id, each);
            for (number, value) in values.into_iter().enumerate() {
                let value = if builder.scalar(value) == Scalar::Bool { builder.cast(value, Scalar::U8) } else { value };
                let number = builder.constant(Scalar::U32, number as u64);
                let index = builder.binary(BinaryOp::Add, first, number);
                builder.store(out, index, place(builder.scalar(value)), value);
            }
        };
        let invocation = invocation.body(move || Builder::with(record));
        self.device.run(invocation, invocations as u32).unwrap_or_else(|error| panic!("{name}: {error}"));
        out.read().expect("the results")
    }

    /// Whether the device may differ from the definition here: in which NaN it
    /// gives, and with floats that are too small for it.
    fn is_open(&self, scalar: Scalar, got: u64, expected: u64) -> bool {
        let is_nan = |bits: u64| match scalar {
            Scalar::F32 => f32::from_bits(bits as u32).is_nan(),
            Scalar::F64 => f64::from_bits(bits).is_nan(),
            _ => false,
        };
        (is_nan(got) && is_nan(expected)) || (!self.abilities.subnormals && Self::is_subnormal(scalar, expected))
    }

    /// How far a result of an operation may be from the definition, in units of
    /// the last place: devices that are not exact divide and take roots in their
    /// own way.
    fn tolerance(&self, unary: Option<UnaryOp>, binary: Option<BinaryOp>, scalar: Scalar) -> u64 {
        let rounded = unary == Some(UnaryOp::Sqrt) || (binary == Some(BinaryOp::Div) && scalar.is_float());
        if rounded && !self.abilities.exact_division { 3 } else { 0 }
    }

    /// Whether a quotient by this divisor is left out: a device that is not exact
    /// may multiply with the reciprocal, which for huge divisors is one of the
    /// floats that are too small for it.
    fn is_beyond(&self, op: BinaryOp, scalar: Scalar, divisor: u64) -> bool {
        let reciprocal = match scalar {
            Scalar::F32 => (1.0 / f32::from_bits(divisor as u32)).to_bits() as u64,
            Scalar::F64 => (1.0 / f64::from_bits(divisor)).to_bits(),
            _ => return false,
        };
        op == BinaryOp::Div && !self.abilities.exact_division && Self::is_subnormal(scalar, reciprocal)
    }
}

/// The differences that a test found.
#[derive(Default)]
struct Differences(Vec<String>);

impl Differences {
    fn compare(
        &mut self,
        operations: &Operations,
        scalar: Scalar,
        got: u64,
        expected: u64,
        what: impl FnOnce() -> String,
    ) {
        self.compare_loosely(operations, scalar, 0, got, expected, what);
    }

    /// As `compare`, for a result that may be `tolerance` units of the last place
    /// away.
    fn compare_loosely(
        &mut self,
        operations: &Operations,
        scalar: Scalar,
        tolerance: u64,
        got: u64,
        expected: u64,
        what: impl FnOnce() -> String,
    ) {
        if got.abs_diff(expected) > tolerance && !operations.is_open(scalar, got, expected) {
            self.0.push(format!("{}: {got:#x}, not {expected:#x}", what()));
        }
    }

    fn finish(self) {
        let shown: Vec<&String> = self.0.iter().take(40).collect();
        assert!(self.0.is_empty(), "{} results differ from the definition, such as {shown:#?}", self.0.len());
    }
}

/// Every pair of two lists, as two columns.
fn pairs(first: &[u64], second: &[u64]) -> (Vec<u64>, Vec<u64>) {
    let a = first.iter().flat_map(|a| std::iter::repeat_n(*a, second.len())).collect();
    let b = std::iter::repeat_n(second, first.len()).flatten().copied().collect();
    (a, b)
}

/// The type of what a binary operation gives.
fn result(op: BinaryOp, scalar: Scalar) -> Scalar {
    if op.is_comparison() { Scalar::Bool } else { scalar }
}

#[test]
fn operations_on_loaded_operands() {
    let operations = Operations::new();
    let mut differences = Differences::default();
    for scalar in operations.scalars() {
        let samples = operations.samples(scalar);
        for op in UNARY {
            if Arithmetic::unary(op, scalar, 0).is_none() {
                continue;
            }
            let name = format!("{op:?} of a {}", scalar.name());
            let got = operations.run(name.clone(), &[(scalar, samples.clone())], 1, move |builder, loaded| {
                vec![builder.unary(op, loaded[0])]
            });
            let tolerance = operations.tolerance(Some(op), None, scalar);
            for (a, got) in samples.iter().zip(got) {
                let expected = Arithmetic::unary(op, scalar, *a).expect("checked above");
                differences.compare_loosely(&operations, scalar, tolerance, got, expected, || format!("{name} {a:#x}"));
            }
        }
        let (a, b) = pairs(&samples, &samples);
        for op in BINARY {
            if Arithmetic::binary(op, scalar, 0, 0).is_none() {
                continue;
            }
            let name = format!("{op:?} of two {}", scalar.name());
            let operands = [(scalar, a.clone()), (scalar, b.clone())];
            let got = operations
                .run(name.clone(), &operands, 1, move |builder, loaded| vec![builder.binary(op, loaded[0], loaded[1])]);
            let (to, tolerance) = (result(op, scalar), operations.tolerance(None, Some(op), scalar));
            for ((a, b), got) in a.iter().zip(&b).zip(got) {
                if operations.is_beyond(op, scalar, *b) {
                    continue;
                }
                let expected = Arithmetic::binary(op, scalar, *a, *b).expect("checked above");
                let what = || format!("{name} {a:#x} and {b:#x}");
                differences.compare_loosely(&operations, to, tolerance, got, expected, what);
            }
        }
    }
    differences.finish();
}

/// Compilers compute differently with what they know.
#[test]
fn operations_with_a_known_operand() {
    let operations = Operations::new();
    let mut differences = Differences::default();
    for scalar in operations.scalars() {
        let samples = operations.samples(scalar);
        for op in BINARY {
            if Arithmetic::binary(op, scalar, 0, 0).is_none() {
                continue;
            }
            let (to, tolerance) = (result(op, scalar), operations.tolerance(None, Some(op), scalar));
            for known_first in [true, false] {
                let name = format!(
                    "{op:?} of two {}, the {} known",
                    scalar.name(),
                    if known_first { "first" } else { "second" }
                );
                let known = samples.clone();
                let got = operations.run(
                    name.clone(),
                    &[(scalar, samples.clone())],
                    samples.len(),
                    move |builder, loaded| {
                        let compute = |known: &u64| {
                            let known = builder.constant(scalar, *known);
                            if known_first {
                                builder.binary(op, known, loaded[0])
                            } else {
                                builder.binary(op, loaded[0], known)
                            }
                        };
                        known.iter().map(compute).collect()
                    },
                );
                let (loaded, known) = pairs(&samples, &samples);
                for ((loaded, known), got) in loaded.iter().zip(&known).zip(got) {
                    let (a, b) = if known_first { (known, loaded) } else { (loaded, known) };
                    if operations.is_beyond(op, scalar, *b) {
                        continue;
                    }
                    let expected = Arithmetic::binary(op, scalar, *a, *b).expect("checked above");
                    let what = || format!("{name} {a:#x} and {b:#x}");
                    differences.compare_loosely(&operations, to, tolerance, got, expected, what);
                }
            }
        }
    }
    differences.finish();
}

#[test]
fn conversions() {
    let operations = Operations::new();
    let mut differences = Differences::default();
    for from in operations.scalars() {
        let samples = operations.samples(from);
        let targets: Vec<Scalar> = operations.scalars().into_iter().filter(|to| *to != Scalar::Bool).collect();
        let name = format!("a {} as", from.name());
        let to = targets.clone();
        let got = operations.run(name.clone(), &[(from, samples.clone())], targets.len(), move |builder, loaded| {
            to.iter().map(|to| builder.cast(loaded[0], *to)).collect()
        });
        for ((a, to), got) in samples.iter().flat_map(|a| targets.iter().map(move |to| (a, to))).zip(got) {
            let expected = Arithmetic::cast(from, *to, *a).expect("no conversion to bool");
            differences.compare(&operations, *to, got, expected, || format!("{name} {} of {a:#x}", to.name()));
        }

        let targets: Vec<Scalar> = targets.into_iter().filter(|to| Arithmetic::can_bitcast(from, *to)).collect();
        if targets.is_empty() {
            continue;
        }
        let name = format!("the bits of a {} as", from.name());
        let to = targets.clone();
        let got = operations.run(name.clone(), &[(from, samples.clone())], targets.len(), move |builder, loaded| {
            to.iter().map(|to| builder.bitcast(loaded[0], *to)).collect()
        });
        for ((a, to), got) in samples.iter().flat_map(|a| targets.iter().map(move |to| (a, to))).zip(got) {
            assert_eq!(got, *a, "{name} {}", to.name());
        }
    }
    differences.finish();
}

/// Compilers leave out the cutting of a number where they think that the bits
/// above do not matter.
#[test]
fn operations_on_operands_that_were_larger() {
    let operations = Operations::new();
    let mut differences = Differences::default();
    let integers: Vec<Scalar> = operations.scalars().into_iter().filter(|scalar| scalar.is_integer()).collect();
    for small in &integers {
        for wide in integers.iter().filter(|wide| wide.bytes() > small.bytes()) {
            let (wide, small) = (*wide, *small);
            let samples = operations.samples(wide);
            let cut = |a: &u64| Arithmetic::cast(wide, small, *a).expect("an integer");
            let unary: Vec<UnaryOp> =
                UNARY.into_iter().filter(|op| Arithmetic::unary(*op, small, 0).is_some()).collect();
            let name = format!("of a {} that was a {}", small.name(), wide.name());
            let ops = unary.clone();
            let got = operations.run(name.clone(), &[(wide, samples.clone())], unary.len(), move |builder, loaded| {
                let cut = builder.cast(loaded[0], small);
                ops.iter().map(|op| builder.unary(*op, cut)).collect()
            });
            for ((a, op), got) in samples.iter().flat_map(|a| unary.iter().map(move |op| (a, op))).zip(got) {
                let expected = Arithmetic::unary(*op, small, cut(a)).expect("checked above");
                differences.compare(&operations, small, got, expected, || format!("{op:?} {name}: {a:#x}"));
            }

            let (a, b) = pairs(&samples, &samples);
            let name = format!("of two {} that were {}", small.name(), wide.name());
            let got = operations.run(
                name.clone(),
                &[(wide, a.clone()), (wide, b.clone())],
                BINARY.len(),
                move |builder, loaded| {
                    let (a, b) = (builder.cast(loaded[0], small), builder.cast(loaded[1], small));
                    BINARY.iter().map(|op| builder.binary(*op, a, b)).collect()
                },
            );
            for (((a, b), op), got) in
                a.iter().zip(&b).flat_map(|pair| BINARY.iter().map(move |op| (pair, op))).zip(got)
            {
                let expected = Arithmetic::binary(*op, small, cut(a), cut(b)).expect("integers have every operation");
                differences.compare(&operations, result(*op, small), got, expected, || {
                    format!("{op:?} {name}: {a:#x} and {b:#x}")
                });
            }
        }
    }
    differences.finish();
}

/// Compilers remember what a number was made of, and compute with fewer bits
/// where they think that this is enough.
#[test]
fn operations_on_operands_that_were_smaller() {
    let operations = Operations::new();
    let mut differences = Differences::default();
    let integers: Vec<Scalar> = operations.scalars().into_iter().filter(|scalar| scalar.is_integer()).collect();
    for wide in &integers {
        for small in integers.iter().filter(|small| small.bytes() < wide.bytes()) {
            let (wide, small) = (*wide, *small);
            let samples = operations.samples(small);
            let widened: Vec<u64> =
                samples.iter().map(|a| Arithmetic::cast(small, wide, *a).expect("an integer")).collect();
            let unary: Vec<UnaryOp> =
                UNARY.into_iter().filter(|op| Arithmetic::unary(*op, wide, 0).is_some()).collect();
            let name = format!("of a {} that was a {}", wide.name(), small.name());
            let ops = unary.clone();
            let got = operations.run(name.clone(), &[(small, samples.clone())], unary.len(), move |builder, loaded| {
                let widened = builder.cast(loaded[0], wide);
                ops.iter().map(|op| builder.unary(*op, widened)).collect()
            });
            for ((a, op), got) in widened.iter().flat_map(|a| unary.iter().map(move |op| (a, op))).zip(got) {
                let expected = Arithmetic::unary(*op, wide, *a).expect("checked above");
                differences.compare(&operations, wide, got, expected, || format!("{op:?} {name}: {a:#x}"));
            }

            let (a, b) = pairs(&samples, &samples);
            let name = format!("of two {} that were {}", wide.name(), small.name());
            let got = operations.run(
                name.clone(),
                &[(small, a.clone()), (small, b.clone())],
                BINARY.len(),
                move |builder, loaded| {
                    let (a, b) = (builder.cast(loaded[0], wide), builder.cast(loaded[1], wide));
                    BINARY.iter().map(|op| builder.binary(*op, a, b)).collect()
                },
            );
            let widen = |a: &u64| Arithmetic::cast(small, wide, *a).expect("an integer");
            for (((a, b), op), got) in
                a.iter().zip(&b).flat_map(|pair| BINARY.iter().map(move |op| (pair, op))).zip(got)
            {
                let (a, b) = (widen(a), widen(b));
                let expected = Arithmetic::binary(*op, wide, a, b).expect("integers have every operation");
                differences.compare(&operations, result(*op, wide), got, expected, || {
                    format!("{op:?} {name}: {a:#x} and {b:#x}")
                });
            }

            // A dividend that is known, over a divisor that is known to be small.
            for op in [BinaryOp::Div, BinaryOp::Rem] {
                let name = format!("{op:?} of a known {} by one that was a {}", wide.name(), small.name());
                let known = widened.clone();
                let got =
                    operations.run(name.clone(), &[(small, samples.clone())], widened.len(), move |builder, loaded| {
                        let divisor = builder.cast(loaded[0], wide);
                        let divide = |known: &u64| {
                            let known = builder.constant(wide, *known);
                            builder.binary(op, known, divisor)
                        };
                        known.iter().map(divide).collect()
                    });
                let (divisors, dividends) = pairs(&widened, &widened);
                for ((b, a), got) in divisors.iter().zip(&dividends).zip(got) {
                    let expected = Arithmetic::binary(op, wide, *a, *b).expect("integers have every operation");
                    differences.compare(&operations, wide, got, expected, || format!("{name}: {a:#x} and {b:#x}"));
                }
            }
        }
    }
    differences.finish();
}

#[test]
fn select_chooses_between_values_of_every_type() {
    let operations = Operations::new();
    let mut differences = Differences::default();
    for scalar in operations.scalars() {
        let samples = operations.samples(scalar);
        let count = samples.len();
        // Each value once as the first and once as the second, with another one.
        let conditions: Vec<u64> = (0..2 * count as u64).map(|number| number % 2).collect();
        let a: Vec<u64> = (0..2 * count).map(|number| samples[number / 2]).collect();
        let b: Vec<u64> = (0..2 * count).map(|number| samples[(number / 2 + 7) % count]).collect();
        let name = format!("select of two {}", scalar.name());
        let operands = [(Scalar::Bool, conditions.clone()), (scalar, a.clone()), (scalar, b.clone())];
        let got = operations.run(name.clone(), &operands, 1, move |builder, loaded| {
            vec![builder.select(loaded[0], loaded[1], loaded[2])]
        });
        for (number, got) in got.into_iter().enumerate() {
            // The bits are moved, also those of a NaN.
            let expected = if conditions[number] != 0 { a[number] } else { b[number] };
            if got != expected {
                differences.0.push(format!("{name}, case {number}: {got:#x}, not {expected:#x}"));
            }
        }
    }
    differences.finish();
}

/// What one operation gives is the operand of the next: a compiler that keeps a
/// small integer in a wider register has to cut it off in between.
#[test]
fn operations_on_small_integers_follow_each_other() {
    let operations = Operations::new();
    let mut differences = Differences::default();
    let chains = [
        (BinaryOp::Add, BinaryOp::Div),
        (BinaryOp::Mul, BinaryOp::Shr),
        (BinaryOp::Sub, BinaryOp::Lt),
        (BinaryOp::Shl, BinaryOp::Rem),
        (BinaryOp::Div, BinaryOp::Rem),
        (BinaryOp::Add, BinaryOp::Max),
        (BinaryOp::Mul, BinaryOp::Eq),
        (BinaryOp::Shl, BinaryOp::Shr),
    ];
    for scalar in [Scalar::U8, Scalar::I8, Scalar::U16, Scalar::I16] {
        let samples = operations.samples(scalar);
        let (a, b) = pairs(&samples, &samples);
        let name = format!("after another one, of two {}", scalar.name());
        let operands = [(scalar, a.clone()), (scalar, b.clone())];
        let got = operations.run(name.clone(), &operands, chains.len(), move |builder, loaded| {
            let chain = |(first, second): &(BinaryOp, BinaryOp)| {
                let between = builder.binary(*first, loaded[0], loaded[1]);
                builder.binary(*second, between, loaded[1])
            };
            chains.iter().map(chain).collect()
        });
        for (((a, b), (first, second)), got) in
            a.iter().zip(&b).flat_map(|pair| chains.iter().map(move |chain| (pair, chain))).zip(got)
        {
            let between = Arithmetic::binary(*first, scalar, *a, *b).expect("integers have every operation");
            let expected = Arithmetic::binary(*second, scalar, between, *b).expect("integers have every operation");
            differences.compare(&operations, result(*second, scalar), got, expected, || {
                format!("{second:?} after {first:?} {name}: {a:#x} and {b:#x}")
            });
        }
    }
    differences.finish();
}

/// A quotient by a known number, used again: compilers that divide by shifting
/// have to give a number that also compares and divides as what it is. (RADV took
/// the quotient of an `i16` and its least number for something else than zero.)
#[test]
fn quotients_by_known_numbers_are_numbers_like_all_others() {
    let operations = Operations::new();
    let mut differences = Differences::default();
    let again = [BinaryOp::Rem, BinaryOp::Div, BinaryOp::Eq, BinaryOp::Lt, BinaryOp::Mul];
    for scalar in operations.scalars().into_iter().filter(|scalar| scalar.is_integer()) {
        let samples = operations.samples(scalar);
        let known =
            [1, 2, 7, 10, u64::MAX, 1 << (scalar.bits() - 1), scalar.mask() >> 1].map(|number| number & scalar.mask());
        let cases: Vec<(u64, BinaryOp)> =
            known.iter().flat_map(|known| again.iter().map(move |op| (*known, *op))).collect();
        let name = format!("of a known {} and its quotient of", scalar.name());
        let recorded = cases.clone();
        let got = operations.run(name.clone(), &[(scalar, samples.clone())], cases.len(), move |builder, loaded| {
            let case = |(known, op): &(u64, BinaryOp)| {
                let known = builder.constant(scalar, *known);
                let quotient = builder.binary(BinaryOp::Div, loaded[0], known);
                builder.binary(*op, known, quotient)
            };
            recorded.iter().map(case).collect()
        });
        for ((a, (known, op)), got) in samples.iter().flat_map(|a| cases.iter().map(move |case| (a, case))).zip(got) {
            let quotient = Arithmetic::binary(BinaryOp::Div, scalar, *a, *known).expect("integers are divided");
            let expected = Arithmetic::binary(*op, scalar, *known, quotient).expect("integers have every operation");
            differences.compare(&operations, result(*op, scalar), got, expected, || {
                format!("{op:?} {name} {a:#x}: {known:#x}")
            });
        }
    }
    differences.finish();
}
