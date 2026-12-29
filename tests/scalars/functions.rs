//! Functions whose results are only close.

use super::*;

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
    let mut random = Random::new(1);
    for scale in [0.01f32, 1.0, 10.0, 80.0] {
        for _ in 0..5000 {
            xs.push((random.fraction() * 2.0 - 1.0) * scale);
            ys.push((random.fraction() * 2.0 - 1.0) * 8.0);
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
fn sign_and_infinite_power(out: &mut [f32], x: f32) {
    out[0] = x.signum();
    out[1] = x.powf(f32::INFINITY);
}

#[test]
fn signs_and_infinite_powers() {
    Devices::each(|device| {
        let out = device.buffer::<f32>(2).unwrap();
        for x in [-0.0f32, 0.0, -1.0, 1.0, f32::NEG_INFINITY, 0.5, -3.0] {
            device.run(sign_and_infinite_power(&out, x), 1).unwrap();
            assert_eq!(out.read().unwrap(), [x.signum(), x.powf(f32::INFINITY)], "{x}");
        }
    });
}
