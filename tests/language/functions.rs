//! Functions: what they give, how they are left, and recursion.

use super::*;

#[function]
fn sign(n: i32) -> i32 {
    if n < 0 {
        return -1;
    } else if n > 0 {
        return 1;
    }
    return 0;
}

#[function]
fn half_of_even(n: i32) -> i32 {
    match n & 3 {
        0 => return n / 2,
        2 => n / 2,
        _ => return n,
    }
}

#[function]
fn both_leave(n: i32) -> i32 {
    if n > 2 { return n * 2 } else { return n * 3 }
}

#[kernel]
fn leaving(out: &mut [i32], #[constant] stop: bool) {
    let i = Global::id().x;
    let n = i as i32 - 4;
    let mut sum = 0i32;
    for j in 0..10u32 {
        let value = if j == i {
            continue;
        } else {
            j as i32
        };
        let value = if j < 8 {
            value
        } else {
            break;
        };
        sum += value;
    }
    out[i * 4] = sign(n);
    out[i * 4 + 1] = half_of_even(n);
    out[i * 4 + 2] = both_leave(n);
    out[i * 4 + 3] = sum;
    let last = if stop {
        return;
    } else {
        5i32
    };
    out[i * 4 + 3] = last;
}

/// `return`, `break` and `continue` can stand where a value would.
#[test]
fn leaving_needs_no_value() {
    Devices::each(|device| {
        let out = device.buffer::<i32>(40).unwrap();
        for stop in [true, false] {
            device.run(leaving(&out, stop), 10).unwrap();
            for (i, found) in (0i32..).zip(out.read().unwrap().chunks(4)) {
                let n = i - 4;
                let even = if n & 1 == 0 { n / 2 } else { n };
                let both = if n > 2 { n * 2 } else { n * 3 };
                let sum = if stop { (0..8).filter(|j| *j != i).sum() } else { 5 };
                assert_eq!(found, [n.signum(), even, both, sum], "{i}");
            }
        }
    });
}

#[function]
fn root(n: i32) -> i32 {
    let mut i = 0i32;
    loop {
        i += 1;
        if i * i > n {
            return i - 1;
        }
    }
}

#[kernel]
fn roots(out: &mut [i32]) {
    let i = Global::id().x;
    out[i] = root(i as i32);
    #[unroll]
    for (a, b) in (0..2u32).flat_map(|a| (0..2u32).map(move |b| (a, b))) {
        out[i] += (a * b) as i32;
    }
}

#[test]
fn endless_loops_can_be_the_end_of_a_function() {
    Devices::each(|device| {
        let out = device.buffer::<i32>(50).unwrap();
        device.run(roots(&out), 50).unwrap();
        assert_eq!(out.read().unwrap(), (0..50i32).map(|i| i.isqrt() + 1).collect::<Vec<_>>());
    });
}

#[function]
fn factorial(n: u32) -> u32 {
    if n == 0 { 1 } else { n * factorial(n - 1) }
}

#[kernel]
fn recursive(out: &mut [u32], n: u32) {
    out[0] = factorial(n);
}

#[test]
#[should_panic(expected = "end a recursion")]
fn endless_recursion_is_caught() {
    let device = Device::with_backend(Devices::all()[0].info().backend).unwrap();
    let out = device.buffer::<u32>(1).unwrap();
    let _ = device.run(recursive(&out, 3), 1);
}

#[kernel]
fn unrolled(out: &mut [u32], #[constant] n: u32) {
    out[0] = known_factorial(n);
    out[1] = known_sum(n);
    let mut last = 0u32;
    if n == 0 {
        out[2] = 7;
        return;
    } else {
        last = 100 / n;
    }
    out[2] = last;
}

#[function]
fn known_factorial(#[constant] n: u32) -> u32 {
    if n == 0 { 1 } else { n * known_factorial(n - 1) }
}

/// The way that is not taken would never end.
#[function]
fn known_sum(#[constant] n: u32) -> u32 {
    let below = if n == 0 {
        return 0;
    } else {
        known_sum(n - 1)
    };
    below + n
}

#[test]
fn constants_can_end_a_recursion() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(3).unwrap();
        for (n, expected) in [(0, [1, 0, 7]), (6, [720, 21, 16])] {
            device.run(unrolled(&out, n), 1).unwrap();
            assert_eq!(out.read().unwrap(), expected);
        }
    });
}

#[function]
fn after(_entered: u32) -> u32 {
    _entered + 1
}

#[kernel]
fn calls_after(out: &mut [u32]) {
    let i = Global::id().x;
    out[i] = after(i);
}

/// Names of the code that macros write are not those of the program.
#[test]
fn parameters_can_have_any_name() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(3).unwrap();
        device.run(calls_after(&out), 3).unwrap();
        assert_eq!(out.read().unwrap(), [1, 2, 3]);
    });
}
