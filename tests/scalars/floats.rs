//! Arithmetic of floats, which IEEE 754 defines.

use super::*;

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
