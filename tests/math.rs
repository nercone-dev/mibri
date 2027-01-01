//! The functions of floats, against those of Rust's standard library.

mod common;

use common::Devices;
use mibri::prelude::*;

#[kernel]
fn apply<T: Float>(x: &[T], y: &[T], out: &mut [T], #[constant] function: &'static str) {
    let i = Grid::id().x;
    let (x, y) = (x[i], y[i]);
    out[i] = match function {
        "exp" => x.exp(),
        "exp2" => x.exp2(),
        "ln" => x.ln(),
        "log2" => x.log2(),
        "log10" => x.log10(),
        "powf" => x.powf(y),
        "sin" => x.sin(),
        "cos" => x.cos(),
        "tan" => x.tan(),
        "asin" => x.asin(),
        "acos" => x.acos(),
        "atan" => x.atan(),
        "atan2" => x.atan2(y),
        "sinh" => x.sinh(),
        "cosh" => x.cosh(),
        "tanh" => x.tanh(),
        "round" => x.round(),
        "fract" => x.fract(),
        "signum" => x.signum(),
        "copysign" => x.copysign(y),
        "rem" => x % y,
        _ => x.powi(-3),
    };
}

/// A float type whose results can be compared.
trait Tested: Float + PartialEq + std::fmt::Debug {
    fn from(value: f64) -> Self;
    fn to(self) -> f64;
    /// How many values of the type lie between two of them.
    fn distance(self, other: Self) -> u64;
}

impl Tested for f32 {
    fn from(value: f64) -> Self {
        value as f32
    }

    fn to(self) -> f64 {
        self as f64
    }

    fn distance(self, other: Self) -> u64 {
        let line =
            |value: f32| if value < 0.0 { -((value.to_bits() & 0x7fff_ffff) as i64) } else { value.to_bits() as i64 };
        line(self).abs_diff(line(other))
    }
}

impl Tested for f64 {
    fn from(value: f64) -> Self {
        value
    }

    fn to(self) -> f64 {
        self
    }

    fn distance(self, other: Self) -> u64 {
        let line = |value: f64| {
            if value < 0.0 { -((value.to_bits() & (u64::MAX >> 1)) as i64) } else { value.to_bits() as i64 }
        };
        line(self).abs_diff(line(other))
    }
}

/// Runs a function for pairs of arguments, and gives the largest distance of a
/// result from `exact`, in units of the last place.
fn worst<T: Tested>(function: &'static str, arguments: &[(f64, f64)], exact: impl Fn(T, T) -> T) -> u64 {
    let device = Devices::tested();
    if T::SCALAR == mibri::ir::Scalar::F64 && !device.info().float64 {
        return 0;
    }
    let x: Vec<T> = arguments.iter().map(|pair| T::from(pair.0)).collect();
    let y: Vec<T> = arguments.iter().map(|pair| T::from(pair.1)).collect();
    let out = device.buffer::<T>(x.len()).expect("a buffer");
    let (xs, ys) = (device.buffer_from(&x).expect("a buffer"), device.buffer_from(&y).expect("a buffer"));
    device.run(apply(&xs, &ys, &out, function), x.len() as u32).expect("the kernel runs");
    let results = out.read().expect("the results");
    let mut worst = 0;
    for ((x, y), result) in x.into_iter().zip(y).zip(results) {
        let expected = exact(x, y);
        // GPUs take floats below the least normal one for zero.
        let tiny = |value: T| value.to() != 0.0 && value.to().abs() < T::from(f32::MIN_POSITIVE as f64).to();
        if device.info().backend != mibri::BackendKind::CPU && (tiny(x) || tiny(y) || tiny(expected)) {
            continue;
        }
        let distance = match (expected.to().is_nan(), result.to().is_nan()) {
            (true, true) => 0,
            (false, false) => expected.distance(result),
            _ => u64::MAX,
        };
        assert!(distance < 1 << 20, "{function}({x:?}, {y:?}) is {result:?}, and should be {expected:?}");
        worst = worst.max(distance);
    }
    worst
}

/// Numbers from `low` to `high` in equal steps, with nothing beside them.
fn range(low: f64, high: f64, count: usize) -> Vec<(f64, f64)> {
    (0..count).map(|i| (low + (high - low) * i as f64 / (count - 1) as f64, 0.0)).collect()
}

/// Checks a function of one argument for both float types.
fn check(
    function: &'static str,
    arguments: &[(f64, f64)],
    limit: u64,
    single: fn(f32, f32) -> f32,
    double: fn(f64, f64) -> f64,
) {
    let worst_single = worst::<f32>(function, arguments, single);
    let worst_double = worst::<f64>(function, arguments, double);
    // The last places of quotients are open on GPUs, and most functions divide once.
    let limit = if Devices::tested().info().backend == BackendKind::CPU { limit } else { limit + limit.min(1) * 3 };
    assert!(worst_single <= limit, "{function} of f32 is off by {worst_single} units in the last place");
    assert!(worst_double <= limit, "{function} of f64 is off by {worst_double} units in the last place");
}

const EDGES: [(f64, f64); 7] =
    [(0.0, 0.0), (-0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (f64::INFINITY, 0.0), (f64::NEG_INFINITY, 0.0), (f64::NAN, 0.0)];

#[test]
fn exponentials() {
    let mut arguments = range(-80.0, 80.0, 4001);
    arguments.extend(range(-1.0, 1.0, 2001));
    arguments.extend(EDGES);
    arguments.extend([(-200.0, 0.0), (200.0, 0.0), (-100.0, 0.0), (88.7, 0.0), (-1000.0, 0.0), (1000.0, 0.0)]);
    check("exp", &arguments, 2, |x, _| x.exp(), |x, _| x.exp());
    arguments.extend(range(-126.0, 127.0, 254));
    check("exp2", &arguments, 2, |x, _| x.exp2(), |x, _| x.exp2());
}

#[test]
fn logarithms() {
    let mut arguments = range(1.0e-3, 100.0, 5001);
    arguments.extend(range(0.5, 2.0, 3001));
    arguments.extend((-140..300).map(|power| (2f64.powi(power) * 1.37, 0.0)));
    arguments.extend(EDGES);
    arguments.extend([(1.0e-40, 0.0), (1.0e-45, 0.0), (3.0e38, 0.0), (-5.0, 0.0)]);
    check("ln", &arguments, 2, |x, _| x.ln(), |x, _| x.ln());
    check("log10", &arguments, 4, |x, _| x.log10(), |x, _| x.log10());
    arguments.extend((-120..120).map(|power| (2f64.powi(power), 0.0)));
    check("log2", &arguments, 3, |x, _| x.log2(), |x, _| x.log2());
}

#[test]
fn powers() {
    let mut arguments = Vec::new();
    for x in [0.1, 0.5, 0.9, 1.0, 1.1, 2.0, 3.0, 7.5, 10.0, 123.0] {
        for y in [-3.0, -1.5, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0, 2.5, 3.0, 7.0] {
            arguments.push((x, y));
        }
    }
    arguments.extend([(-2.0, 3.0), (-2.0, 2.0), (-8.0, -1.0), (-2.0, 0.5), (0.0, 2.0), (0.0, -2.0), (0.0, 0.0)]);
    arguments.extend([
        (f64::NAN, 0.0),
        (1.0, f64::NAN),
        (f64::INFINITY, 2.0),
        (f64::INFINITY, -2.0),
        (2.0, f64::INFINITY),
    ]);
    check("powf", &arguments, 16, |x, y| x.powf(y), |x, y| x.powf(y));
    check("powi", &range(-3.0, 3.0, 61)[1..], 4, |x, _| x.powi(-3), |x, _| x.powi(-3));
}

#[test]
fn sines() {
    let mut arguments = range(-10.0, 10.0, 8001);
    arguments.extend(range(-100.0, 100.0, 4001));
    arguments.extend(EDGES);
    check("sin", &arguments, 2, |x, _| x.sin(), |x, _| x.sin());
    check("cos", &arguments, 2, |x, _| x.cos(), |x, _| x.cos());
    // Next to its poles the tangent has no bound; these arguments stay away.
    let arguments: Vec<_> = arguments.into_iter().filter(|(x, _)| x.cos().abs() >= 0.05 || !x.is_finite()).collect();
    check("tan", &arguments, 4, |x, _| x.tan(), |x, _| x.tan());
}

#[test]
fn arcs() {
    let mut arguments = range(-1.0, 1.0, 4001);
    arguments.extend(EDGES);
    check("asin", &arguments, 4, |x, _| x.asin(), |x, _| x.asin());
    check("acos", &arguments, 4, |x, _| x.acos(), |x, _| x.acos());
    arguments.extend(range(-50.0, 50.0, 4001));
    arguments.extend([(1.0e10, 0.0), (-1.0e10, 0.0), (1.0e-10, 0.0)]);
    check("atan", &arguments, 2, |x, _| x.atan(), |x, _| x.atan());
    let mut points = Vec::new();
    for y in [-3.0, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 3.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        for x in [-3.0, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 3.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            points.push((y, x));
        }
    }
    check("atan2", &points, 2, |y, x| y.atan2(x), |y, x| y.atan2(x));
}

#[test]
fn hyperbolic_functions() {
    let mut arguments = range(-20.0, 20.0, 4001);
    arguments.extend(range(-1.0, 1.0, 2001));
    arguments.extend(EDGES);
    arguments.extend([(1.0e-6, 0.0), (-1.0e-6, 0.0), (50.0, 0.0), (-50.0, 0.0)]);
    check("sinh", &arguments, 3, |x, _| x.sinh(), |x, _| x.sinh());
    check("cosh", &arguments, 3, |x, _| x.cosh(), |x, _| x.cosh());
    check("tanh", &arguments, 3, |x, _| x.tanh(), |x, _| x.tanh());
}

#[test]
fn parts_of_numbers() {
    let mut arguments = range(-5.0, 5.0, 81);
    arguments.extend(EDGES);
    arguments.extend([
        (0.5, 0.0),
        (-0.5, 0.0),
        (1.5, 0.0),
        (2.5, 0.0),
        (-2.5, 0.0),
        (0.49999997, 0.0),
        (8388609.0, 0.0),
    ]);
    check("round", &arguments, 0, |x, _| x.round(), |x, _| x.round());
    check("fract", &arguments, 0, |x, _| x.fract(), |x, _| x.fract());
    let signs: Vec<_> =
        arguments.iter().map(|(x, _)| (*x, -1.0)).chain(arguments.iter().map(|(x, _)| (*x, 0.0))).collect();
    check("copysign", &signs, 0, |x, y| x.copysign(y), |x, y| x.copysign(y));
    // The sign of a zero is its own, where Rust says 1 or -1.
    let numbers: Vec<_> = arguments.iter().copied().filter(|(x, _)| *x != 0.0).collect();
    check("signum", &numbers, 0, |x, _| x.signum(), |x, _| x.signum());
    let pairs = [(7.5, 2.0), (-7.5, 2.0), (7.5, -2.0), (1.0, 0.25), (5.0, 3.0), (0.0, 3.0)];
    check("rem", &pairs, 0, |x, y| x % y, |x, y| x % y);
}

#[kernel]
fn halves(bits: &[u16], numbers: &[f32], unpacked: &mut [f32], packed: &mut [u16]) {
    let i = Grid::id().x;
    unpacked[i] = Expr::from_half(bits[i]);
    packed[i] = numbers[i].to_half();
}

/// The number that a float of 16 bits is, by its definition.
fn half(bits: u16) -> f64 {
    let (exponent, fraction) = ((bits >> 10 & 31) as i32, (bits & 1023) as f64);
    let size = match exponent {
        0 => fraction * 2f64.powi(-24),
        31 if fraction == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1024.0 + fraction) * 2f64.powi(exponent - 25),
    };
    if bits >> 15 == 1 { -size } else { size }
}

/// The nearest float of 16 bits, found by comparing.
fn nearest(number: f32) -> u16 {
    let (size, sign) = (number.abs() as f64, if number.is_sign_negative() { 0x8000 } else { 0 });
    if number.is_nan() {
        return 0x7e00 | sign;
    }
    // The last float that is not above, and the next. (The one after the greatest
    // counts as 65536, as if the exponents went on.)
    let (mut low, mut high) = (0u16, 0x7c00u16);
    while high - low > 1 {
        let middle = (low + high) / 2;
        if half(middle) <= size { low = middle } else { high = middle }
    }
    let next = if high == 0x7c00 { 65536.0 } else { half(high) };
    let (below, above) = (size - half(low), next - size);
    let up = above < below || (above == below && low & 1 == 1);
    sign | if up { high } else { low }
}

#[test]
fn halves_are_converted_exactly() -> mibri::Result<()> {
    let device = Devices::tested();
    let bits: Vec<u16> = (0..=u16::MAX).collect();
    // Every half, the middle to the next one, and what lies beside both.
    let near = |at: usize| {
        let (this, next) = (half(at as u16) as f32, half((at as u16).wrapping_add(1)) as f32);
        let middle = if next.is_finite() { (this + next) / 2.0 } else { this * 1.0002 };
        [this, middle, f32::from_bits(middle.to_bits() ^ 1), f32::from_bits((at as u32).wrapping_mul(0x9e37_79b9))]
            [at % 4]
    };
    let normal = |number: f32| if number.is_subnormal() { 0.0 } else { number };
    let numbers: Vec<f32> = (0..bits.len()).map(|at| normal(near(at / 4 * 4 + at % 4))).collect();
    let (unpacked, packed) = (device.buffer::<f32>(bits.len())?, device.buffer::<u16>(bits.len())?);
    device.run(
        halves(&device.buffer_from(&bits)?, &device.buffer_from(&numbers)?, &unpacked, &packed),
        bits.len() as u32,
    )?;
    for (bits, number) in bits.iter().zip(unpacked.read()?) {
        let exact = half(*bits) as f32;
        assert!(
            number.to_bits() == exact.to_bits() || (number.is_nan() && exact.is_nan()),
            "{bits:#x}: {number}, not {exact}"
        );
    }
    for (number, bits) in numbers.iter().zip(packed.read()?) {
        let exact = nearest(*number);
        let nan = |bits: u16| bits & 0x7fff > 0x7c00;
        assert!(bits == exact || (nan(bits) && nan(exact)), "{number:e}: {bits:#x}, not {exact:#x}");
    }
    Ok(())
}
