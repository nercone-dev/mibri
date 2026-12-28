//! Operations on every scalar type, against what Rust defines for them.

mod common;

use common::Devices;
use half::f16;
use mibri::prelude::*;
use std::fmt::Debug;

const INTEGER_RESULTS: usize = 16;

#[kernel]
fn integers<T: Integer>(a: &[T], b: &[T], out: &mut [T]) {
    let i = Global::id().x;
    let (a, b) = (a[i], b[i]);
    let at = i * 16;
    out[at] = a + b;
    out[at + 1] = a - b;
    out[at + 2] = a * b;
    out[at + 3] = a / b;
    out[at + 4] = a % b;
    out[at + 5] = a & b;
    out[at + 6] = a | b;
    out[at + 7] = a ^ b;
    out[at + 8] = a << (b & T::from_f64(7.0));
    out[at + 9] = a >> (b & T::from_f64(7.0));
    out[at + 10] = a.min(b);
    out[at + 11] = a.max(b);
    out[at + 12] = -a;
    out[at + 13] = !a;
    out[at + 14] = a.abs();
    out[at + 15] = a.reverse_bits();
}

/// The same with values that all invocations share, known only when the
/// kernel runs or already when it is compiled.
#[kernel]
fn shared_integers<T: Integer>(a: T, b: T, #[constant] c: i32, out: &mut [T]) {
    let c = c.constant().cast::<T>();
    let i = Global::id().x;
    if i == 0 {
        out[0] = a + b;
        out[1] = a - b;
        out[2] = a * b;
        out[3] = a / b;
        out[4] = a % b;
        out[5] = a.min(b);
        out[6] = a / c;
        out[7] = a % c;
        out[8] = a * c;
        out[9] = a.abs();
    }
    // Divisions by a constant are rewritten, also for whole vectors.
    out[10 + i] = (a + i.cast::<T>()) / c;
    out[42 + i] = (a + i.cast::<T>()) % c;
}

#[kernel]
fn bits_and_order<T: Integer>(a: &[T], b: &[T], out: &mut [u32]) {
    let i = Global::id().x;
    let (a, b) = (a[i], b[i]);
    out[i * 4] = a.count_ones().cast::<u32>();
    out[i * 4 + 1] = a.leading_zeros().cast::<u32>();
    out[i * 4 + 2] = a.trailing_zeros().cast::<u32>();
    out[i * 4 + 3] = (a == b) as u32
        | ((a != b) as u32) << 1
        | ((a < b) as u32) << 2
        | ((a <= b) as u32) << 3
        | ((a > b) as u32) << 4
        | ((a >= b) as u32) << 5;
}

/// All pairs of some values.
fn pairs<T: Copy>(values: &[T]) -> (Vec<T>, Vec<T>) {
    values.iter().flat_map(|a| values.iter().map(|b| (*a, *b))).unzip()
}

macro_rules! check_integers {
    ($($name:ident: $type:ident $abs:expr;)*) => {
        $(
            #[test]
            fn $name() {
                let mut values: Vec<$type> = vec![0, 1, 2, 3, 7, 10, 100, $type::MIN, $type::MAX, $type::MIN + 1];
                values.extend([$type::MAX - 1, $type::MAX / 2, (0x5a5a_5a5a_5a5a_5a5a_u64 as $type)]);
                values.extend([(-1i64 as $type), (-7i64 as $type), (0x1234_5678_9abc_def1_u64 as $type)]);
                let (a, b) = pairs(&values);
                Devices::each(|device| {
                    let (ab, bb) = (device.buffer_from(&a).unwrap(), device.buffer_from(&b).unwrap());
                    let out = device.buffer::<$type>(a.len() * INTEGER_RESULTS).unwrap();
                    device.run(integers(&ab, &bb, &out), a.len() as u32).unwrap();
                    let bits = device.buffer::<u32>(a.len() * 4).unwrap();
                    device.run(bits_and_order(&ab, &bb, &bits), a.len() as u32).unwrap();
                    let (out, bits) = (out.read().unwrap(), bits.read().unwrap());
                    for (i, (a, b)) in a.iter().copied().zip(b.iter().copied()).enumerate() {
                        let shift = (b & 7) as u32;
                        let expected: [$type; INTEGER_RESULTS] = [
                            a.wrapping_add(b),
                            a.wrapping_sub(b),
                            a.wrapping_mul(b),
                            if b == 0 { 0 } else { a.wrapping_div(b) },
                            if b == 0 { 0 } else { a.wrapping_rem(b) },
                            a & b,
                            a | b,
                            a ^ b,
                            a << shift,
                            a >> shift,
                            a.min(b),
                            a.max(b),
                            a.wrapping_neg(),
                            !a,
                            $abs(a),
                            a.reverse_bits(),
                        ];
                        let found = &out[i * INTEGER_RESULTS..][..INTEGER_RESULTS];
                        assert_eq!(found, expected, "{a} and {b}");
                        let order = (a == b) as u32
                            | ((a != b) as u32) << 1
                            | ((a < b) as u32) << 2
                            | ((a <= b) as u32) << 3
                            | ((a > b) as u32) << 4
                            | ((a >= b) as u32) << 5;
                        let expected = [a.count_ones(), a.leading_zeros(), a.trailing_zeros(), order];
                        assert_eq!(bits[i * 4..][..4], expected, "{a} and {b}");
                    }
                    let out = device.buffer::<$type>(74).unwrap();
                    for (a, b, c) in [
                        (100 as $type, 7 as $type, 7i32),
                        ($type::MIN, -1i64 as $type, -1),
                        ($type::MAX, 0, 3),
                        ($type::MIN, 3, 8),
                        (-77i64 as $type, 5, -5),
                        (0x1234_5678_9abc_def1_u64 as $type, 9, 10),
                        (1, 2, 0),
                    ] {
                        device.run(shared_integers(a, b, c, &out), 32).unwrap();
                        let out = out.read().unwrap();
                        let c = c as $type;
                        let div = |a: $type, b: $type| if b == 0 { 0 } else { a.wrapping_div(b) };
                        let rem = |a: $type, b: $type| if b == 0 { 0 } else { a.wrapping_rem(b) };
                        let expected = [
                            a.wrapping_add(b),
                            a.wrapping_sub(b),
                            a.wrapping_mul(b),
                            div(a, b),
                            rem(a, b),
                            a.min(b),
                            div(a, c),
                            rem(a, c),
                            a.wrapping_mul(c),
                            $abs(a),
                        ];
                        assert_eq!(out[..10], expected, "{a}, {b} and {c}");
                        for i in 0..32 {
                            let sum = a.wrapping_add(i as $type);
                            assert_eq!(out[10 + i], div(sum, c), "{sum} / {c}");
                            assert_eq!(out[42 + i], rem(sum, c), "{sum} % {c}");
                        }
                    }
                });
            }
        )*
    };
}

check_integers! {
    i8_operations: i8 i8::wrapping_abs;
    u8_operations: u8 std::convert::identity::<u8>;
    i16_operations: i16 i16::wrapping_abs;
    u16_operations: u16 std::convert::identity::<u16>;
    i32_operations: i32 i32::wrapping_abs;
    u32_operations: u32 std::convert::identity::<u32>;
    i64_operations: i64 i64::wrapping_abs;
    u64_operations: u64 std::convert::identity::<u64>;
}

#[kernel]
fn wide_products(a: &[u32], b: &[u32], out: &mut [u32]) {
    let i = Global::id().x;
    let (a, b) = (a[i], b[i]);
    out[i * 5] = a.mul_high(b);
    out[i * 5 + 1] = a.dot4_signed(b) as u32;
    out[i * 5 + 2] = a.dot4_unsigned(b);
    out[i * 5 + 3] = a.saturating_sub(b);
    out[i * 5 + 4] = a.max(1u32).div_ceil(b.max(1u32));
}

#[test]
fn products_of_words() {
    let values = [0, 1, 2, 0x7f80_ff01, 0x8080_8080, 0xffff_ffff, 0x0102_0304, 0xdead_beef, 0x7f7f_7f7f];
    let (a, b) = pairs(&values);
    Devices::each(|device| {
        let (ab, bb) = (device.buffer_from(&a).unwrap(), device.buffer_from(&b).unwrap());
        let out = device.buffer::<u32>(a.len() * 5).unwrap();
        device.run(wide_products(&ab, &bb, &out), a.len() as u32).unwrap();
        for ((a, b), found) in a.iter().zip(&b).zip(out.read().unwrap().chunks(5)) {
            let bytes = || a.to_le_bytes().into_iter().zip(b.to_le_bytes());
            let expected = [
                ((*a as u64 * *b as u64) >> 32) as u32,
                bytes().map(|(a, b)| a as i8 as i32 * b as i8 as i32).sum::<i32>() as u32,
                bytes().map(|(a, b)| a as u32 * b as u32).sum(),
                a.saturating_sub(*b),
                a.max(&1).div_ceil(*b.max(&1)),
            ];
            assert_eq!(found, expected, "{a:#x} and {b:#x}");
        }
    });
}

/// Numbers that a processor may know something about.
#[kernel]
fn masked(values: &[u32], floats: &mut [f32], dots: &mut [i32]) {
    let i = Global::id().x;
    let (a, b) = (values[i], values[values.len() - 1 - i]);
    let numbers = [a & 0x7fff_ffff, a >> 1, a >> 0, a & 0x8000_00ff, (a & 0xff) | (b & 0xff00), (a & 0xff) | b];
    #[unroll]
    for (k, number) in (0u32..).zip(numbers) {
        floats[i * 6 + k] = number as f32;
    }
    dots[i * 4] = (a & 0x7f7f_7f7f).dot4_signed(b);
    dots[i * 4 + 1] = a.dot4_signed(b & 0x0f0f_0f0f);
    dots[i * 4 + 2] = (a & 0x7f7f_7f80).dot4_signed(b);
    dots[i * 4 + 3] = ((a & 0x0f0f_0f0f) | (b & 0x7070_7070)).dot4_signed(a);
}

#[test]
fn masked_numbers_are_like_all_others() {
    let mut values = vec![0, 1, 0x7f7f_7f7f, 0x8080_8080, u32::MAX, 0x7fff_ffff, 0x8000_0000, 0x7f80_7f80, 0x0180_ff7f];
    values.extend((0..23u32).map(|i| i.wrapping_mul(0x9e37_79b9)));
    let dot4 = |a: u32, b: u32| -> i32 {
        a.to_le_bytes().into_iter().zip(b.to_le_bytes()).map(|(a, b)| a as i8 as i32 * b as i8 as i32).sum()
    };
    Devices::each(|device| {
        let length = values.len();
        let from = device.buffer_from(&values).unwrap();
        let (floats, dots) = (device.buffer::<f32>(length * 6).unwrap(), device.buffer::<i32>(length * 4).unwrap());
        device.run(masked(&from, &floats, &dots), length as u32).unwrap();
        let (floats, dots) = (floats.read().unwrap(), dots.read().unwrap());
        for (i, a) in values.iter().enumerate() {
            let b = values[length - 1 - i];
            let numbers = [a & 0x7fff_ffff, a >> 1, *a, a & 0x8000_00ff, (a & 0xff) | (b & 0xff00), (a & 0xff) | b];
            assert_eq!(floats[i * 6..][..6], numbers.map(|number| number as f32), "{a:#x} and {b:#x}");
            let products = [
                dot4(a & 0x7f7f_7f7f, b),
                dot4(*a, b & 0x0f0f_0f0f),
                dot4(a & 0x7f7f_7f80, b),
                dot4((a & 0x0f0f_0f0f) | (b & 0x7070_7070), *a),
            ];
            assert_eq!(dots[i * 4..][..4], products, "{a:#x} and {b:#x}");
        }
    });
}

#[kernel]
fn conversions<From: Number, To: Number>(from: &[From], to: &mut [To]) {
    let i = Global::id().x;
    to[i] = from[i].cast::<To>();
}

/// Converts on the device and compares with `as`.
fn check_cast<A: Number + Element + Debug, B: Number + Element + Debug>(
    device: &Device,
    values: &[A],
    cast: impl Fn(A) -> B,
) {
    let from = device.buffer_from(values).unwrap();
    let to = device.buffer::<B>(values.len()).unwrap();
    device.run(conversions(&from, &to), values.len() as u32).unwrap();
    for (from, to) in values.iter().zip(to.read().unwrap()) {
        let expected = cast(*from);
        let (from_name, to_name) = (std::any::type_name::<A>(), std::any::type_name::<B>());
        let is_nan = |value: &B| value.partial_cmp(value).is_none();
        let both_nan = is_nan(&expected) && is_nan(&to);
        assert!(to == expected || both_nan, "{from:?}: {from_name} as {to_name} is {expected:?}, not {to:?}");
    }
}

macro_rules! check_casts {
    ($device:ident $from:ident $values:ident: $($to:ident)*) => {
        $(check_cast::<$from, $to>($device, &$values, |v| v as $to);)*
        check_cast::<$from, f16>($device, &$values, |v| {
            // One rounding for what fits in f32 and two as documented for the
            // rest.
            f16::from_f32(v as f32)
        });
    };
}

macro_rules! check_integer_casts {
    ($($name:ident $from:ident;)*) => {
        $(
            #[test]
            fn $name() {
                let mut values: Vec<$from> = vec![0, 1, 2, 5, 127, $from::MIN, $from::MAX, $from::MAX / 3];
                values.extend([1000u64, 65535, 65537, 16_777_217, 0x8000_0001, 1 << 40, u64::MAX - 5].map(|v| v as $from));
                values.extend([(-1i64) as $from, (-300i64) as $from, (-70_000i64) as $from]);
                Devices::each(|device| {
                    check_casts!(device $from values: i8 u8 i16 u16 i32 u32 i64 u64 f32);
                    if device.info().float64 {
                        check_cast::<$from, f64>(device, &values, |v| v as f64);
                    }
                });
            }
        )*
    };
}

check_integer_casts! {
    casts_from_i8 i8;
    casts_from_u8 u8;
    casts_from_i16 i16;
    casts_from_u16 u16;
    casts_from_i32 i32;
    casts_from_u32 u32;
    casts_from_i64 i64;
    casts_from_u64 u64;
}

const FLOATS: [f64; 40] = [
    0.0,
    -0.0,
    0.5,
    -0.5,
    0.99,
    1.0,
    -1.0,
    1.5,
    2.5,
    -2.5,
    3.7,
    -3.7,
    126.9,
    127.0,
    128.0,
    -128.0,
    -129.0,
    255.0,
    256.0,
    32767.4,
    32768.0,
    -32769.0,
    65504.0,
    65519.0,
    65520.0,
    65536.0,
    2147483520.0,
    2147483648.0,
    -2147483648.0,
    4294967040.0,
    4294967296.0,
    1.0e19,
    -1.0e19,
    9.223372036854775e18,
    1.0e30,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    6.0e-8,
    6.1e-5,
];

#[test]
fn casts_from_f32() {
    let values: Vec<f32> = FLOATS.iter().map(|v| *v as f32).collect();
    Devices::each(|device| {
        check_casts!(device f32 values: i8 u8 i16 u16 i32 u32 i64 u64);
        if device.info().float64 {
            check_cast::<f32, f64>(device, &values, |v| v as f64);
        }
    });
}

#[test]
fn casts_from_f64() {
    Devices::each(|device| {
        if device.info().float64 {
            check_casts!(device f64 FLOATS: i8 u8 i16 u16 i32 u32 i64 u64 f32);
        }
    });
}

/// Every half can be told from every other, so all of them are tried.
#[test]
fn casts_from_f16() {
    let values: Vec<f16> = (0..=u16::MAX).map(f16::from_bits).collect();
    Devices::each(|device| {
        check_cast::<f16, f32>(device, &values, f16::to_f32);
        check_cast::<f16, i32>(device, &values, |v| v.to_f32() as i32);
        check_cast::<f16, u8>(device, &values, |v| v.to_f32() as u8);
        check_cast::<f16, i64>(device, &values, |v| v.to_f32() as i64);
        check_cast::<f16, f16>(device, &values, |v| v);
    });
}

#[test]
fn rounding_to_f16() {
    // Around every half: itself, the middle to the next, and both sides of it.
    let values: Vec<f32> = (0..0x7c00u16)
        .flat_map(|bits| {
            let (here, next) = (f16::from_bits(bits).to_f32(), f16::from_bits(bits + 1).to_f32());
            let middle = if next.is_infinite() { 65520.0 } else { (here + next) / 2.0 };
            let around = [middle, f32::from_bits(middle.to_bits() - 1), f32::from_bits(middle.to_bits() + 1)];
            around.into_iter().flat_map(|v| [v, -v])
        })
        .collect();
    Devices::each(|device| check_cast::<f32, f16>(device, &values, f16::from_f32));
}

const FLOAT_RESULTS: usize = 20;

#[kernel]
fn floats<T: Float>(a: &[T], b: &[T], out: &mut [T]) {
    let i = Global::id().x;
    let (a, b) = (a[i], b[i]);
    let at = i * 20;
    out[at] = a + b;
    out[at + 1] = a - b;
    out[at + 2] = a * b;
    out[at + 3] = a / b;
    out[at + 4] = a % b;
    out[at + 5] = a.min(b);
    out[at + 6] = a.max(b);
    out[at + 7] = a.floor();
    out[at + 8] = a.ceil();
    out[at + 9] = a.trunc();
    out[at + 10] = a.round_ties_even();
    out[at + 11] = a.abs();
    out[at + 12] = -a;
    out[at + 13] = a.abs().sqrt();
    out[at + 14] = a.mul_add(b, b);
    out[at + 15] = a.signum();
    let order = (a == b) as u32
        | ((a != b) as u32) << 1
        | ((a < b) as u32) << 2
        | ((a <= b) as u32) << 3
        | ((a > b) as u32) << 4
        | ((a >= b) as u32) << 5;
    out[at + 16] = order.cast::<T>();
    out[at + 17] = (a.is_nan() as u32).cast::<T>();
    out[at + 18] = (a < b).select::<T>(a, b);
    out[at + 19] = a * b - a;
}

/// Whether two results are the same, or as close as `units` in the last place
/// of a number with `digits` bits after the leading one.
fn close(found: f64, expected: f64, units: f64, digits: i32) -> bool {
    if expected.is_nan() || found.is_nan() {
        return expected.is_nan() && found.is_nan();
    }
    if found == expected {
        return true;
    }
    if expected.is_infinite() || found.is_infinite() {
        return false;
    }
    (found - expected).abs() <= units * expected.abs() * 2f64.powi(-digits)
}

macro_rules! check_floats {
    ($device:ident $type:ident $values:expr, $digits:expr, $to:expr, $from:expr) => {{
        let values: Vec<$type> = $values.iter().map(|v| $from(*v)).collect();
        let (a, b) = pairs(&values);
        let (ab, bb) = ($device.buffer_from(&a).unwrap(), $device.buffer_from(&b).unwrap());
        let out = $device.buffer::<$type>(a.len() * FLOAT_RESULTS).unwrap();
        $device.run(floats(&ab, &bb, &out), a.len() as u32).unwrap();
        let out = out.read().unwrap();
        for (i, (a, b)) in a.iter().map(|v| $to(*v)).zip(b.iter().map(|v| $to(*v))).enumerate() {
            let round = |v: f64| $to($from(v));
            let order = (a == b) as u32
                | ((a != b) as u32) << 1
                | ((a < b) as u32) << 2
                | ((a <= b) as u32) << 3
                | ((a > b) as u32) << 4
                | ((a >= b) as u32) << 5;
            let minimum = if a.is_nan() || a < b || b.is_nan() { a } else { b };
            let minimum = if a.is_nan() { b } else { minimum };
            let maximum = if a.is_nan() {
                b
            } else if b.is_nan() || a > b {
                a
            } else {
                b
            };
            // (Some devices round the product, too.)
            let fused = if Devices::is_exact($device) { 0.0 } else { 2.5 };
            let expected = [
                (round(a + b), 0.0),
                (round(a - b), 0.0),
                (round(a * b), 0.0),
                (round(a / b), 2.5),
                (a % b, 0.0),
                (minimum, 0.0),
                (maximum, 0.0),
                (a.floor(), 0.0),
                (a.ceil(), 0.0),
                (a.trunc(), 0.0),
                (a.round_ties_even(), 0.0),
                (a.abs(), 0.0),
                (-a, 0.0),
                (round(a.abs().sqrt()), 2.5),
                (round(a.mul_add(b, b)), fused),
                (
                    if a.is_nan() {
                        a
                    } else if a < 0.0 {
                        -1.0
                    } else {
                        1.0
                    },
                    0.0,
                ),
                (order as f64, 0.0),
                (a.is_nan() as u32 as f64, 0.0),
                (if a < b { a } else { b }, 0.0),
                (round(a * b - a), f64::INFINITY),
            ];
            for (n, (expected, units)) in expected.into_iter().enumerate() {
                let found = $to(out[i * FLOAT_RESULTS + n]);
                assert!(close(found, expected, units, $digits), "result {n} of {a} and {b}: {found}, not {expected}");
            }
        }
    }};
}

#[test]
fn f32_operations() {
    // Without values whose sums need more than one rounding in f64.
    let values =
        [0.0, 1.0, -1.0, 0.5, 1.5, 2.5, -2.5, 3.25, -7.75, 1000.5, 0.1, -0.3, 8388609.0, f64::INFINITY, f64::NAN];
    Devices::each(|device| check_floats!(device f32 values, 23, |v: f32| v as f64, |v: f64| v as f32));
}

#[test]
fn f64_operations() {
    let values = [0.0, 1.0, -1.0, 0.5, 1.5, 2.5, -2.5, 3.25, -7.75, 1000.5, 0.1, -0.3, 1.0e15, f64::INFINITY, f64::NAN];
    Devices::each(|device| {
        if device.info().float64 && Devices::is_exact(device) {
            check_floats!(device f64 values, 52, |v: f64| v, |v: f64| v);
        }
    });
}

#[test]
fn f16_operations() {
    let values = [0.0, 1.0, -1.0, 0.5, 1.5, 2.5, -2.5, 3.25, -7.75, 100.5, 48.0, -0.375, f64::INFINITY, f64::NAN];
    Devices::each(|device| {
        if Devices::is_exact(device) {
            check_floats!(device f16 values, 10, |v: f16| v.to_f64(), |v: f64| f16::from_f64(v));
        }
    });
}

const FUNCTIONS: usize = 14;

#[kernel]
fn functions(x: &[f32], y: &[f32], out: &mut [f32]) {
    let i = Global::id().x;
    let (x, y) = (x[i], y[i]);
    let at = i * 14;
    out[at] = x.exp();
    out[at + 1] = x.exp2();
    out[at + 2] = x.ln();
    out[at + 3] = x.log2();
    out[at + 4] = x.sin();
    out[at + 5] = x.cos();
    out[at + 6] = x.tanh();
    out[at + 7] = x.abs().recip_sqrt();
    out[at + 8] = x.powf(y);
    out[at + 9] = x.atan2(y);
    out[at + 10] = x.tan();
    out[at + 11] = x.atan();
    out[at + 12] = x.clamp(-1.0, 1.0).asin();
    out[at + 13] = x.clamp(-1.0, 1.0).acos();
}

#[test]
fn elementary_functions() {
    const NAMES: [&str; FUNCTIONS] = [
        "exp",
        "exp2",
        "ln",
        "log2",
        "sin",
        "cos",
        "tanh",
        "recip_sqrt",
        "powf",
        "atan2",
        "tan",
        "atan",
        "asin",
        "acos",
    ];
    // The largest relative errors, in units of the last place, and absolute
    // ones, that the documentation promises.
    const LIMITS: [(f64, f64); FUNCTIONS] = [
        (4.0, 0.0),
        (4.0, 0.0),
        (4.0, 0.0),
        (4.0, 1.0e-7),
        (4.0, 5.0e-7),
        (4.0, 5.0e-7),
        (6.0, 0.0),
        (4.0, 0.0),
        (16.0, 0.0),
        (6.0, 0.0),
        (8.0, 1.0e-6),
        (6.0, 0.0),
        (8.0, 5.0e-7),
        (8.0, 5.0e-7),
    ];
    let mut xs = vec![0.0f32, 1.0, -1.0, 0.5, 2.0, 10.0, -10.0, 80.0, -80.0, 1.0e-10, 1.0e5, 0.999_999_94, 1.000_000_1];
    let mut ys = vec![2.0f32, 0.0, 3.0, -2.0, 0.5, 5.0, 2.0, 1.5, 3.0, 0.1, 2.0, 1.0e6, 1.0e6];
    let mut state = 1u32;
    let mut random = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 24) as f32
    };
    for scale in [0.01f32, 1.0, 10.0, 80.0] {
        for _ in 0..5000 {
            xs.push((random() * 2.0 - 1.0) * scale);
            ys.push((random() * 2.0 - 1.0) * 8.0);
        }
    }
    Devices::each(|device| {
        let (x, y) = (device.buffer_from(&xs).unwrap(), device.buffer_from(&ys).unwrap());
        let out = device.buffer::<f32>(xs.len() * FUNCTIONS).unwrap();
        device.run(functions(&x, &y, &out), xs.len() as u32).unwrap();
        let mut worst = [(0.0f64, 0.0f32, 0.0f32, 0.0f32); FUNCTIONS];
        for (found, (x32, y32)) in out.read().unwrap().chunks(FUNCTIONS).zip(xs.iter().zip(&ys)) {
            let (x, y) = (*x32 as f64, *y32 as f64);
            let unit = x.clamp(-1.0, 1.0);
            let expected = [
                x.exp(),
                x.exp2(),
                x.ln(),
                x.log2(),
                x.sin(),
                x.cos(),
                x.tanh(),
                1.0 / x.abs().sqrt(),
                x.powf(y),
                x.atan2(y),
                x.tan(),
                x.atan(),
                unit.asin(),
                unit.acos(),
            ];
            for (n, (found, expected)) in found.iter().zip(expected).enumerate() {
                let (units, absolute) = LIMITS[n];
                let rounded = expected as f32;
                // Results that f32 has no full precision for may be zero.
                if rounded != 0.0 && !rounded.is_normal() && rounded.is_finite() {
                    assert!((*found as f64 - expected).abs() <= f32::MIN_POSITIVE as f64);
                    continue;
                }
                let same = *found == rounded || found.is_nan() && rounded.is_nan();
                if same || (*found as f64 - expected).abs() <= absolute {
                    continue;
                }
                let error = (*found as f64 - expected).abs() / (expected.abs() * 2f64.powi(-23));
                let error = if error.is_nan() { f64::INFINITY } else { error / units };
                if error > worst[n].0 {
                    worst[n] = (error, *x32, *y32, *found);
                }
            }
        }
        for (name, (error, x, y, found)) in NAMES.iter().zip(worst) {
            assert!(error <= 1.0, "{name}({x:e}, {y:e}) = {found:e} is {error} times too far off");
        }
    });
}

#[test]
fn edges_of_functions() {
    let inputs: [(f32, f32); 15] = [
        (1.0e10, 0.0),
        (f32::INFINITY, 2.0),
        (f32::NEG_INFINITY, 3.0),
        (f32::NAN, 1.0),
        (0.0, -1.0),
        (0.0, 0.0),
        (-0.0, 3.0),
        (-8.0, 3.0),
        (-8.0, 0.5),
        (-8.0, -3.0),
        (2.0, f32::INFINITY),
        (0.5, f32::INFINITY),
        (1.0, f32::NAN),
        (100.0, 100.0),
        (1000.0, -1000.0),
    ];
    let (xs, ys): (Vec<_>, Vec<_>) = inputs.into_iter().unzip();
    Devices::each(|device| {
        let (x, y) = (device.buffer_from(&xs).unwrap(), device.buffer_from(&ys).unwrap());
        let out = device.buffer::<f32>(xs.len() * FUNCTIONS).unwrap();
        device.run(functions(&x, &y, &out), xs.len() as u32).unwrap();
        for (found, (x, y)) in out.read().unwrap().chunks(FUNCTIONS).zip(xs.iter().zip(&ys)) {
            let expected = [
                (0, x.exp()),
                (1, x.exp2()),
                (2, x.ln()),
                (3, x.log2()),
                (6, x.tanh()),
                (8, x.powf(*y)),
                (9, x.atan2(*y)),
            ];
            assert!(found[4..6].iter().all(|v| v.abs() <= 1.0 || x.is_nan() || x.is_infinite()), "sine of {x}");
            for (n, expected) in expected {
                let same = close(found[n] as f64, expected as f64, 16.0, 23);
                assert!(same, "function {n} of {x} and {y}: {}, not {expected}", found[n]);
            }
        }
    });
}

#[kernel]
fn remainders<T: Float>(a: &[T], b: &[T], out: &mut [T]) {
    let i = Global::id().x;
    out[i] = a[i] % b[i];
}

/// The remainder of a division is a number of the same type, so it is exact.
#[test]
fn remainders_of_far_numbers() {
    let mut state = 7u64;
    let mut random = || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        state >> 32
    };
    let mut singles: Vec<f32> = (0..20_000).map(|_| f32::from_bits(random() as u32)).collect();
    // Numbers of similar size, and some without full precision.
    singles.extend((0..10_000).map(|_| (random() % 100_000) as f32 * 0.37));
    singles.extend((0..2000).map(|_| f32::from_bits((random() % (1 << 23)) as u32)));
    let doubles: Vec<f64> = (0..20_000).map(|_| f64::from_bits(random() << 32 | random())).collect();
    fn halves<T: Copy>(values: &[T]) -> (Vec<T>, Vec<T>) {
        values.chunks(2).map(|pair| (pair[0], pair[1])).unzip()
    }
    Devices::each(|device| {
        let (a, b) = halves(&singles);
        let (ab, bb) = (device.buffer_from(&a).unwrap(), device.buffer_from(&b).unwrap());
        let out = device.buffer::<f32>(a.len()).unwrap();
        device.run(remainders(&ab, &bb, &out), a.len() as u32).unwrap();
        for ((a, b), found) in a.iter().zip(&b).zip(out.read().unwrap()) {
            // These APIs let devices take numbers without full precision for
            // zero.
            let flushes = matches!(device.info().backend, BackendKind::Metal | BackendKind::Vulkan);
            if flushes && [*a, *b, a % b].iter().any(|v| v.is_subnormal()) {
                continue;
            }
            assert!(close(found as f64, (a % b) as f64, 0.0, 0), "{a:e} % {b:e} is {:e}, not {found:e}", a % b);
        }
        if !device.info().float64 || !Devices::is_exact(device) {
            return;
        }
        let (a, b) = halves(&doubles);
        let (ab, bb) = (device.buffer_from(&a).unwrap(), device.buffer_from(&b).unwrap());
        let out = device.buffer::<f64>(a.len()).unwrap();
        device.run(remainders(&ab, &bb, &out), a.len() as u32).unwrap();
        for ((a, b), found) in a.iter().zip(&b).zip(out.read().unwrap()) {
            assert!(close(found, a % b, 0.0, 0), "{a:e} % {b:e} is {:e}, not {found:e}", a % b);
        }
    });
}

#[kernel]
fn negated_constants(out: &mut [f32]) {
    let mut a = -1.5f32;
    let b = -a;
    a = -b;
    out[Global::id().x] = b * 2.0 + a;
}

#[test]
fn negative_constants_can_be_negated() {
    Devices::each(|device| {
        let out = device.buffer::<f32>(1).unwrap();
        device.run(negated_constants(&out), 1).unwrap();
        assert_eq!(out.read().unwrap(), [1.5]);
    });
}

#[kernel]
fn powers(x: &[f32], y: &[f32], out: &mut [f32]) {
    let i = Global::id().x;
    out[i] = x[i].powf(y[i]);
}

/// Exponents beyond every range give zero, one or infinity.
#[test]
fn huge_exponents() {
    Devices::each(|device| {
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for base in [0.5f32, 0.9999999, 1.0, 1.0000001, 1.5, 3.0, 6.0, 1.0e30, 1.0e-30] {
            for exponent in [1.0e9f32, 2.5e9, 3.0e9, 1.0e10, 1.0e20, f32::MAX] {
                for sign in [1.0, -1.0] {
                    x.push(base);
                    y.push(exponent * sign);
                }
            }
        }
        let out = device.buffer::<f32>(x.len()).unwrap();
        let kernel = powers(&device.buffer_from(&x).unwrap(), &device.buffer_from(&y).unwrap(), &out);
        device.run(kernel, x.len() as u32).unwrap();
        for ((x, y), found) in x.iter().zip(&y).zip(out.read().unwrap()) {
            assert_eq!(found, x.powf(*y), "{x} to the power of {y}");
        }
    });
}

#[kernel]
fn thirds(numbers: &[f16], third: f16, out: &mut [f32], whole: &mut [i32]) {
    let i = Global::id().x;
    let mut products = [third; 4];
    products[i & 3] = numbers[i] * third;
    out[i] = products[i & 3] as f32;
    whole[i] = (numbers[i] * third) as i32;
}

/// A half is rounded when it becomes something else, also where it is computed
/// with more digits.
#[test]
fn halves_are_rounded_before_conversions() {
    Devices::each(|device| {
        let numbers: Vec<f16> = (1..200).map(|i| f16::from_f32(i as f32)).collect();
        let (out, whole) = (device.buffer(numbers.len()).unwrap(), device.buffer(numbers.len()).unwrap());
        let input = device.buffer_from(&numbers).unwrap();
        let third = f16::from_f32(1.0 / 3.0);
        device.run(thirds(&input, third, &out, &whole), numbers.len() as u32).unwrap();
        for ((x, out), whole) in numbers.iter().zip(out.read().unwrap()).zip(whole.read().unwrap()) {
            // The product of two halves is exact in `f32`.
            let expected = f16::from_f32(x.to_f32() * third.to_f32()).to_f32();
            assert_eq!((out, whole), (expected, expected as i32), "{x}");
        }
    });
}

#[kernel]
fn long_to_half(numbers: &[i64], signed: &mut [f16], unsigned: &mut [f16]) {
    let i = Global::id().x;
    signed[i] = numbers[i] as f16;
    unsigned[i] = (numbers[i] as u64) as f16;
}

#[test]
fn long_integers_to_halves() {
    Devices::each(|device| {
        let near = (65400..65600i64).chain(2040..2060).chain([0, 1, 1 << 24, (1 << 40) + 1, i64::MAX]);
        let numbers: Vec<i64> = near.flat_map(|n| [n, -n]).collect();
        let (signed, unsigned) = (device.buffer(numbers.len()).unwrap(), device.buffer(numbers.len()).unwrap());
        let input = device.buffer_from(&numbers).unwrap();
        device.run(long_to_half(&input, &signed, &unsigned), numbers.len() as u32).unwrap();
        for ((n, signed), unsigned) in numbers.iter().zip(signed.read().unwrap()).zip(unsigned.read().unwrap()) {
            // Everything a half can tell apart is exact in `f64`.
            assert_eq!(signed, f16::from_f64(*n as f64), "{n}");
            assert_eq!(unsigned, f16::from_f64(*n as u64 as f64), "{n}");
        }
    });
}

#[kernel]
fn precise_product(a: f32, b: f32, c: f32, out: &mut [f32]) {
    let product = Language::precise(|| a * b);
    out[0] = product + c;
    out[1] = c - product;
}

/// What was computed precisely stays so in what is made of it.
#[test]
fn precise_products_are_rounded() {
    Devices::each(|device| {
        let out = device.buffer::<f32>(2).unwrap();
        let (a, b) = (1.0000001f32, 1.0000001f32);
        device.run(precise_product(a, b, -1.0000002, &out), 1).unwrap();
        assert_eq!(out.read().unwrap(), [a * b - 1.0000002, -1.0000002 - a * b]);
    });
}

#[kernel]
fn order_of_bools(values: &[u32], out: &mut [u32]) {
    let i = Global::id().x;
    let (a, b) = (values[i / 2] != 0, values[i % 2] != 0);
    let bit = |is: Expr<bool>, place: u32| is.select::<u32>(1 << place, 0);
    out[i] = bit(a < b, 0) | bit(a <= b, 1) | bit(a > b, 2) | bit(a >= b, 3);
}

/// `false` is less than `true`, as in Rust.
#[test]
fn bools_have_an_order() {
    Devices::each(|device| {
        let values = device.buffer_from(&[0u32, 1]).unwrap();
        let out = device.buffer::<u32>(4).unwrap();
        device.run(order_of_bools(&values, &out), 4).unwrap();
        // `<`, `<=`, `>` and `>=` from the lowest bit on, for (false, false),
        // (false, true), (true, false) and (true, true).
        let expected = [0b1010, 0b0011, 0b1100, 0b1010];
        assert_eq!(out.read().unwrap(), expected);
    });
}

#[kernel]
fn divide_large(#[constant] large: u32, out: &mut [u32]) {
    let i = Global::id().x;
    let mut hidden = [0u32; 1];
    hidden[0] = large;
    out[i * 4] = large / i;
    out[i * 4 + 1] = large % i;
    out[i * 4 + 2] = hidden[i / 1000] / i;
    out[i * 4 + 3] = hidden[i / 1000] % i;
}

/// Metal's compiler divides some numbers wrongly when it knows them.
#[test]
fn large_constants_are_divided_exactly() {
    const COUNT: u32 = 70;
    Devices::each(|device| {
        let out = device.buffer::<u32>(COUNT as usize * 4).unwrap();
        for large in [1 << 31, u32::MAX - 128, u32::MAX - 127, u32::MAX - 5, u32::MAX - 1, u32::MAX] {
            device.run(divide_large(large, &out), COUNT).unwrap();
            for (i, found) in (0u32..).zip(out.read().unwrap().chunks(4)) {
                let [quotient, rest] = [large.checked_div(i), large.checked_rem(i)].map(Option::unwrap_or_default);
                assert_eq!(found, [quotient, rest, quotient, rest], "{large} / {i}");
            }
        }
    });
}

#[kernel(workgroup = 32)]
fn index_by_remainder(#[constant] large: u32, out: &mut [u32]) {
    let mut private = [7u32; 32];
    let place = large % Local::index();
    private[place] = 1;
    out[Global::id().x] = private[place] * 100 + place;
}

/// What the builder knows of a remainder has to hold, as it leaves out checks.
#[test]
fn remainders_are_as_small_as_they_should_be() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(32).unwrap();
        device.run(index_by_remainder(u32::MAX - 127, &out), 32).unwrap();
        let expected = |i: u32| 100 + (u32::MAX - 127).checked_rem(i).unwrap_or(0);
        assert_eq!(out.read().unwrap(), (0..32).map(expected).collect::<Vec<_>>());
    });
}

/// Divides what the kernel is compiled for by numbers that were shorter.
macro_rules! divisions {
    ($($name:ident: $type:ty;)*) => {
        $(
            #[kernel]
            fn $name(
                #[constant] dividends: [$type; 5],
                divisors: &[u32],
                quotients: &mut [$type],
                remainders: &mut [$type],
            ) {
                let i = Global::id().x;
                let divisor = divisors[i] as $type;
                #[unroll]
                for (n, dividend) in dividends.into_iter().enumerate() {
                    let at = i * 5 + n as u32;
                    quotients[at] = dividend.constant() / divisor;
                    remainders[at] = dividend.constant() % divisor;
                }
            }
        )*
    };
}

divisions! {
    divide_signed: i64;
    divide_unsigned: u64;
}

/// Compilers divide what they know in other ways than what they read.
#[test]
fn known_numbers_are_divided_as_others() {
    let divisors: Vec<u32> = (1..64).chain([127, 1 << 16, (1 << 31) - 1, 1 << 31, u32::MAX]).collect();
    Devices::each(|device| {
        let given = device.buffer_from(&divisors).unwrap();
        macro_rules! check {
            ($kernel:ident, $type:ty, $dividends:expr) => {
                let dividends: [$type; 5] = $dividends;
                let count = divisors.len() * dividends.len();
                let [quotients, remainders] = [(); 2].map(|()| device.buffer::<$type>(count).unwrap());
                device.run($kernel(dividends, &given, &quotients, &remainders), divisors.len() as u32).unwrap();
                let found: Vec<_> = quotients.read().unwrap().into_iter().zip(remainders.read().unwrap()).collect();
                let results = |divisor: $type| dividends.map(|dividend| (dividend / divisor, dividend % divisor));
                let expected: Vec<_> = divisors.iter().flat_map(|divisor| results(*divisor as $type)).collect();
                assert_eq!(found, expected, "{dividends:?}");
            };
        }
        for bits in [31, 32, 33, 34, 62] {
            let near = [-200i64, -2, -1, 0, 1].map(|n| (1i64 << bits) + n);
            check!(divide_signed, i64, near);
            check!(divide_signed, i64, near.map(|n| -n));
            check!(divide_unsigned, u64, near.map(|n| n as u64));
        }
    });
}

const DIVISORS: [u32; 16] =
    [2, 3, 5, 7, 10, 31, 125, 255, 641, 65535, 1000, 65537, 1 << 20, (1 << 31) - 1, (1 << 31) + 1, u32::MAX];

#[kernel]
fn divide_by_known(values: &[u32], out: &mut [u32]) {
    let i = Global::id().x;
    let value = values[i];
    #[unroll]
    for (n, divisor) in DIVISORS.into_iter().enumerate() {
        let at = (i * DIVISORS.len() as u32 + n as u32) * 2;
        out[at] = value / divisor;
        out[at + 1] = value % divisor;
    }
}

#[test]
fn numbers_are_divided_by_known_ones() {
    let near = |n: u32| [n.wrapping_sub(1), n, n.wrapping_add(1)];
    let multiples = DIVISORS.into_iter().flat_map(|divisor| near(u32::MAX / divisor * divisor));
    let values: Vec<u32> = (0..32).flat_map(|bit| near(1 << bit)).chain(multiples).chain(near(0)).collect();
    Devices::each(|device| {
        let given = device.buffer_from(&values).unwrap();
        let out = device.buffer::<u32>(values.len() * DIVISORS.len() * 2).unwrap();
        device.run(divide_by_known(&given, &out), values.len() as u32).unwrap();
        let expected = values.iter().flat_map(|value| DIVISORS.map(|divisor| [value / divisor, value % divisor]));
        assert_eq!(out.read().unwrap(), expected.flatten().collect::<Vec<_>>());
    });
}

#[kernel]
fn narrow_bits(values: &[u32], out: &mut [u32]) {
    let i = Global::id().x;
    let (short, byte) = (values[i] as i16, values[i] as i8);
    let at = i * 8;
    out[at] = (short as i32).count_ones() as u32;
    out[at + 1] = (short as u32).leading_zeros() as u32;
    out[at + 2] = (short as i64).count_ones() as u32;
    out[at + 3] = ((values[i] << 16) as i32 >> 16).leading_zeros() as u32;
    out[at + 4] = (byte as i32).count_ones() as u32;
    out[at + 5] = (byte as i32).leading_zeros() as u32;
    out[at + 6] = (short as i32).trailing_zeros() as u32;
    out[at + 7] = (short as i32).reverse_bits() as u32;
}

/// Numbers that were made of smaller ones have all of their bits.
#[test]
fn bits_of_extended_numbers() {
    Devices::each(|device| {
        let values = [0u32, 1, 0xffff, 0x8000, 0x7fff, 0xff, 0x80, 0xfffe, 0x1234_8001];
        let given = device.buffer_from(&values).unwrap();
        let out = device.buffer::<u32>(values.len() * 8).unwrap();
        device.run(narrow_bits(&given, &out), values.len() as u32).unwrap();
        let expected = values.into_iter().flat_map(|value| {
            let (short, byte) = (value as i16, value as i8);
            [
                (short as i32).count_ones(),
                (short as u32).leading_zeros(),
                (short as i64).count_ones(),
                ((value << 16) as i32 >> 16).leading_zeros(),
                (byte as i32).count_ones(),
                (byte as i32).leading_zeros(),
                (short as i32).trailing_zeros(),
                (short as i32).reverse_bits() as u32,
            ]
        });
        assert_eq!(out.read().unwrap(), expected.collect::<Vec<_>>());
    });
}

#[kernel(workgroup = 64)]
fn together<T: Number>(values: &[T], out: &mut [T], lanes: &mut [UInt2]) {
    let i = Global::id().x;
    let value = values[i];
    let at = i * 6;
    out[at] = Subgroup::add(value);
    out[at + 1] = Subgroup::mul(value);
    out[at + 2] = Subgroup::min(value);
    out[at + 3] = Subgroup::max(value);
    out[at + 4] = Subgroup::inclusive_add(value);
    out[at + 5] = Subgroup::exclusive_add(value);
    lanes[i] = uint2(Group::id().x * 64 + Subgroup::id(), Subgroup::lane());
}

/// Lanes put numbers of every type together, which wrap as others do.
#[test]
fn subgroups_of_every_type() {
    fn check<T: Number + PartialEq + PartialOrd + Debug>(
        device: &Device,
        make: impl Fn(u32) -> T,
        add: fn(T, T) -> T,
        mul: fn(T, T) -> T,
    ) {
        const COUNT: usize = 256;
        let values: Vec<T> = (0..COUNT as u32).map(make).collect();
        let given = device.buffer_from(&values).unwrap();
        let (out, lanes) = (device.buffer::<T>(COUNT * 6).unwrap(), device.buffer::<UInt2>(COUNT).unwrap());
        device.run(together(&given, &out, &lanes), COUNT as u32).unwrap();
        let (out, lanes) = (out.read().unwrap(), &lanes.read().unwrap());
        for i in 0..COUNT {
            // Which invocations are in a subgroup is up to the device.
            let mut own: Vec<usize> = (0..COUNT).filter(|other| lanes[*other].0[0] == lanes[i].0[0]).collect();
            own.sort_by_key(|other| lanes[*other].0[1]);
            let own_values = || own.iter().map(|other| values[*other]);
            let below =
                |last: u32| own.iter().filter(move |other| lanes[**other].0[1] < last).map(|other| values[*other]);
            let lane = lanes[i].0[1];
            let zero = T::from_f64(0.0);
            let expected = [
                own_values().reduce(add).unwrap(),
                own_values().reduce(mul).unwrap(),
                own_values().reduce(|a, b| if b < a { b } else { a }).unwrap(),
                own_values().reduce(|a, b| if b > a { b } else { a }).unwrap(),
                below(lane + 1).fold(zero, add),
                below(lane).fold(zero, add),
            ];
            assert_eq!(out[i * 6..][..6], expected, "{:?}: invocation {i}", T::SCALAR);
        }
    }
    Devices::each(|device| {
        macro_rules! integers {
            ($($type:ty),*) => {
                $(check::<$type>(
                    device,
                    |i| (i as $type).wrapping_mul(37).wrapping_add(11) | 1,
                    <$type>::wrapping_add,
                    <$type>::wrapping_mul,
                );)*
            };
        }
        integers!(i8, u8, i16, u16, i32, u32, i64, u64);
        // Small whole numbers, so that the order of sums and products does not count.
        let small = |i: u32| if i.is_multiple_of(9) { -2.0 } else { 1.0 };
        check::<f32>(device, |i| small(i) as f32, |a, b| a + b, |a, b| a * b);
        check::<f16>(device, |i| f16::from_f64(small(i)), |a, b| a + b, |a, b| a * b);
        if device.info().float64 {
            check::<f64>(device, small, |a, b| a + b, |a, b| a * b);
        }
    });
}

#[kernel]
fn signs_of_zero(x: &[f32], out: &mut [f32]) {
    let i = Global::id().x;
    out[i * 3] = x[i].sin();
    out[i * 3 + 1] = x[i].tan();
    out[i * 3 + 2] = x[i].tanh();
}

/// As in IEEE 754: these functions are odd.
#[test]
fn odd_functions_keep_the_sign_of_zero() {
    Devices::each(|device| {
        let x = device.buffer_from(&[0.0f32, -0.0]).unwrap();
        let out = device.buffer::<f32>(6).unwrap();
        device.run(signs_of_zero(&x, &out), 2).unwrap();
        let expected = [0.0f32, 0.0, 0.0, -0.0, -0.0, -0.0].map(f32::to_bits);
        let found: Vec<_> = out.read().unwrap().into_iter().map(f32::to_bits).collect();
        assert!(found == expected || !Devices::is_exact(device), "{found:x?}");
    });
}

#[kernel]
fn mixtures(from: &[Float3], out: &mut [f32]) {
    let i = Global::id().x;
    out[i] = from[i].x.mix(from[i].y, from[i].z);
}

/// `self * (1 - t) + other * t`, which is `other` itself for 1.
#[test]
fn mixtures_end_at_both_values() {
    Devices::each(|device| {
        let from = [[1.0e8f32, 1.0, 1.0], [1.0e8, 1.0, 0.0], [2.0, 4.0, 0.5]].map(Vector);
        let (from, out) = (device.buffer_from(&from).unwrap(), device.buffer::<f32>(3).unwrap());
        device.run(mixtures(&from, &out), 3).unwrap();
        assert_eq!(out.read().unwrap(), [1.0, 1.0e8, 3.0]);
    });
}

#[kernel]
fn halves(out: &mut [f16]) {
    let i = Global::id().x;
    out[i] = out[i] * (1.5 as f16) + (0.25f32 as f16);
}

#[test]
fn constants_of_halves() {
    Devices::each(|device| {
        let out = device.buffer_from(&[f16::from_f32(2.0)]).unwrap();
        device.run(halves(&out), 1).unwrap();
        assert_eq!(out.read().unwrap(), [f16::from_f32(3.25)]);
    });
}
