//! Kernels mean what the same Rust would: each test has the result that Rust gives.

mod common;

use common::Devices;
use mibri::prelude::*;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Runs a kernel once for each of `invocations` on a buffer that starts as
/// `before`, and compares what it leaves there.
#[track_caller]
fn gives(make: impl Fn(&Buffer<u32>) -> Invocation, before: &[u32], invocations: u32, after: &[u32]) {
    let device = Devices::tested();
    let out = device.buffer_from(before).expect("a buffer");
    device.run(make(&out), invocations).expect("the kernel runs");
    assert_eq!(out.read().expect("the results"), after);
}

/// A kernel that cannot be recorded says so with a panic, and does nothing else.
#[track_caller]
fn refuses(make: impl Fn(&Buffer<u32>) -> Invocation, message: &str) {
    let device = Devices::tested();
    let out = device.buffer_from(&[7u32; 8]).expect("a buffer");
    let panic = catch_unwind(AssertUnwindSafe(|| device.run(make(&out), 2))).expect_err("the kernel is refused");
    let said = panic.downcast_ref::<String>().cloned().or(panic.downcast_ref::<&str>().map(|text| text.to_string()));
    assert!(said.as_deref().is_some_and(|said| said.contains(message)), "{said:?}");
    assert_eq!(out.read().expect("the buffer"), [7; 8]);
}

#[kernel]
fn early(out: &mut [u32]) {
    let i = Grid::id().x;
    let value = if i == 0 {
        return;
    } else {
        i + 5
    };
    out[i] = value;
}

#[kernel]
fn early_change(out: &mut [u32]) {
    let i = Grid::id().x;
    let mut value = i;
    if i > 0 {
        value += out[i];
    } else {
        return;
    }
    out[i] = value;
}

#[kernel]
fn early_round(out: &mut [u32]) {
    let i = Grid::id().x;
    let mut sum = 0u32;
    for k in 0..10u32 {
        let twice = if k % 3 == 0 { continue } else { k * 2 };
        sum += twice;
    }
    out[i] = sum;
}

#[kernel]
fn early_arm(out: &mut [u32]) {
    let i = Grid::id().x;
    let value = match i {
        0 => return,
        1 => 5u32,
        _ => i * 7,
    };
    out[i] = value;
}

#[test]
fn a_block_that_is_left_gives_no_value() {
    gives(early, &[1; 2], 2, &[1, 6]);
    gives(early_change, &[1; 2], 2, &[1, 2]);
    gives(early_round, &[1], 1, &[(1..10).filter(|k| k % 3 != 0).map(|k| k * 2).sum()]);
    gives(early_arm, &[1; 3], 3, &[1, 5, 14]);
}

#[kernel]
fn nested(out: &mut [u32]) {
    let i = Grid::id().x;
    let mut s = 1u32;
    let value = if i == 0 {
        s += 1;
        if s == 2 {
            return;
        } else {
            s += 5;
            3u32
        }
    } else if i == 1 {
        s += 2;
        s
    } else {
        out[i] = 50;
        s = 9;
        out[i] + 1
    };
    out[i] = value * 10 + s;
}

#[kernel]
fn found(out: &mut [u32]) {
    let i = Grid::id().x;
    for a in 0..10u32 {
        for b in 0..10u32 {
            if a * b == i {
                out[i] = a * 10 + b;
                return;
            }
        }
    }
    out[i] = 1000;
}

#[test]
fn blocks_nest_and_loops_are_left_from_inside() {
    gives(nested, &[7; 3], 3, &[7, 33, 519]);
    let pair = |i: u32| (0..100).find(|at| at / 10 * (at % 10) == i).unwrap_or(1000);
    gives(found, &[0; 30], 30, &(0..30).map(pair).collect::<Vec<_>>());
}

#[function]
fn next(state: &mut u32) -> u32 {
    *state = *state * 5 + 1;
    *state
}

#[kernel]
fn and_changes(out: &mut [u32]) {
    let i = Grid::id().x;
    let mut state = 1u32;
    if i == 1 && next(&mut state) > 0 {
        out[4] = 1;
    }
    out[i] = state;
}

#[kernel]
fn or_changes(out: &mut [u32]) {
    let i = Grid::id().x;
    let mut s = 1u32;
    let long = i == 1 || {
        s += 1;
        s *= 3;
        s < 5
    };
    out[i] = s * 10 + long as u32;
}

#[kernel]
fn condition_changes(out: &mut [u32]) {
    let i = Grid::id().x;
    let (mut n, mut rounds) = (i + 3, 0u32);
    while i < 5 && next(&mut n) < 1000 {
        rounds += 1;
    }
    out[i] = rounds * 10_000 + n;
}

#[test]
fn the_right_side_of_and_and_or_runs_where_it_decides() {
    gives(and_changes, &[0; 5], 2, &[1, 6, 0, 0, 1]);
    gives(or_changes, &[0; 2], 2, &[60, 11]);
    let rounds = |i: u32| {
        let (mut n, mut rounds) = (i + 3, 0);
        while i < 5 && {
            n = n * 5 + 1;
            n < 1000
        } {
            rounds += 1;
        }
        rounds * 10_000 + n
    };
    gives(condition_changes, &[0; 7], 7, &(0..7).map(rounds).collect::<Vec<_>>());
}

#[kernel]
fn value_first(out: &mut [u32]) {
    let mut n = 0u32;
    out[n] = {
        n += 1;
        n
    };
    out[n + 1] += {
        n += 1;
        5
    };
    out[4] += {
        out[4] = 100;
        1
    };
}

#[derive(Clone, Copy, PartialEq, Debug, KernelType)]
#[repr(C)]
struct Pair {
    first: u32,
    second: u32,
}

#[kernel]
fn field_after_value(pairs: &mut [Pair]) {
    pairs[0].first = {
        pairs[0].second = 9;
        Expr::new(1)
    };
}

fn choose(calls: &mut Expr<u32>, out: ViewMut<u32>) -> ViewMut<u32> {
    *calls += 1;
    out
}

#[kernel]
fn container_once(out: &mut [u32]) {
    let mut calls = 0u32;
    choose(&mut calls, out)[1] += 10;
    out[0] = calls;
}

#[test]
fn assignments_compute_the_value_first_and_everything_once() -> mibri::Result<()> {
    // Rust computes the value, then the index: 1 to element 1, 5 to element 3.
    let expected = [0, 1, 0, 5, 101];
    gives(value_first, &[0; 5], 1, &expected);
    gives(container_once, &[0; 2], 1, &[1, 10]);
    let device = Devices::tested();
    let pairs = device.buffer_from(&[Pair { first: 0, second: 0 }])?;
    device.run(field_after_value(&pairs), 1)?;
    assert_eq!(pairs.read()?, [Pair { first: 1, second: 9 }]);
    Ok(())
}

#[kernel]
fn shadows(out: &mut [u32]) {
    let i = Grid::id().x;
    let mut x = i;
    for k in 0..4u32 {
        let y = x;
        {
            let mut x = y * 2;
            if k == 1 {
                x += 100;
            }
            out[4] = x;
        }
        x += k;
    }
    let x = x * 3;
    out[i] = x;
}

#[kernel]
fn tuples(out: &mut [u32]) {
    #[function]
    fn swap_if(a: &mut u32, b: &mut u32, wanted: bool) {
        if wanted {
            let kept = *a;
            *a = *b;
            *b = kept;
        }
    }
    let i = Grid::id().x;
    let (mut a, mut b) = (i, i + 1);
    swap_if(&mut a, &mut b, i == 1);
    (a, b) = (b, a);
    let mut t = (a, (b, 3u32));
    if i == 0 {
        t.1.0 += 7;
        (t.0, t.1.1) = (t.1.1, t.0);
    }
    out[i] = t.0 * 100 + t.1.0 * 10 + t.1.1;
}

#[kernel]
fn end_changes(out: &mut [u32]) {
    let (mut n, mut sum) = (3u32, 0u32);
    for k in 0..n {
        n += 5;
        sum += k + 1;
    }
    out[0] = n * 100 + sum;
}

#[kernel]
fn raw_names(out: &mut [u32]) {
    let mut r#type = 1u32;
    if Grid::id().x == 0 {
        r#type = 4;
    }
    out[Grid::id().x] = r#type;
}

#[test]
fn names_scopes_and_tuples_are_those_of_rust() {
    gives(shadows, &[0; 5], 1, &[18, 0, 0, 0, 6]);
    gives(tuples, &[0; 2], 2, &[371, 123]);
    gives(end_changes, &[0], 1, &[1806]);
    gives(raw_names, &[0; 2], 2, &[4, 1]);
}

#[kernel]
fn literals(out: &mut [u32]) {
    let i = Grid::id().x;
    let (mut n, mut x, mut done) = (0u32, 1.5f32, false);
    if i == 1 {
        n = 3;
        x = -2.0;
        done = true;
    }
    let copy = n;
    n = copy;
    out[i] = n * 100 + (x + 10.0) as u32 * 10 + done as u32;
}

#[kernel]
fn arms(out: &mut [u32]) {
    let i = Grid::id().x;
    let value = match i {
        0 => {
            if out[i] == 1 {
                10u32
            } else {
                20
            }
        }
        1 => 30u32,
        2 => u32::max(1, 40),
        3 => (out[i] + 1).min(50),
        _ => 60u32,
    };
    out[i] = value;
}

#[test]
fn literals_and_arms_need_no_more_than_in_rust() {
    gives(literals, &[0; 2], 2, &[110, 381]);
    gives(arms, &[1; 5], 5, &[10, 30, 40, 2, 60]);
}

#[kernel]
fn unrolled(out: &mut [u32], #[constant] n: u32) {
    let i = Grid::id().x;
    let mut sum = 0u32;
    #[unroll]
    for k in 0..10u32 {
        if k == n {
            break;
        }
        if k % 2 == 0 {
            continue;
        }
        if i == 1 {
            sum += k;
        }
    }
    out[i] = sum;
}

#[kernel]
fn chain(out: &mut [u32], #[constant] length: u32, #[constant] used: bool) {
    let mut sum = Grid::id().x;
    #[unroll]
    for k in 0..length {
        sum = sum * 3 + k;
    }
    out[0] = if used { sum } else { Expr::new(1) };
}

#[test]
fn loops_of_the_host_unroll() {
    gives(|out| unrolled(out, 6), &[0; 2], 2, &[0, 9]);
    gives(|out| chain(out, 500, true), &[0], 1, &[(0..500u32).fold(0, |sum: u32, k| sum.wrapping_mul(3).wrapping_add(k))]);
    // What is not used is gone before a driver sees it, in time that grows with the
    // length alone.
    let begin = std::time::Instant::now();
    gives(|out| chain(out, 16_000, false), &[0], 1, &[1]);
    assert!(begin.elapsed().as_secs() < 5, "a long kernel took {:?}", begin.elapsed());
}

#[kernel]
fn swapped_arrays(out: &mut [u32]) {
    let (mut a, mut b) = ([1u32; 4], [2u32; 4]);
    if Grid::id().x == 0 {
        std::mem::swap(&mut a, &mut b);
    }
    out[0] = a[0] + b[0];
}

#[kernel]
fn swapped_rounds(out: &mut [u32]) {
    let (mut a, mut b) = ([1u32; 4], [2u32; 4]);
    for _ in 0..3u32 {
        std::mem::swap(&mut a, &mut b);
    }
    out[0] = a[0] + b[0];
}

#[kernel]
fn array_of_a_block(out: &mut [u32]) {
    let a = if Grid::id().x == 0 { Array::<u32, 4>::filled(1) } else { Array::<u32, 4>::filled(2) };
    out[0] = a[1];
}

#[test]
#[cfg_attr(target_family = "wasm", ignore = "a panic ends a program for WebAssembly")]
fn which_array_a_name_is_cannot_depend_on_the_kernel() {
    let message = "cannot depend on a value of the kernel";
    refuses(swapped_arrays, message);
    refuses(swapped_rounds, message);
    refuses(array_of_a_block, message);
}

struct Generic<T>(std::marker::PhantomData<T>);

impl<T: Number> Generic<T> {
    #[kernel]
    fn double(bits: &mut [u32]) {
        let i = Grid::id().x;
        let value = bits[i].bitcast::<T>();
        bits[i] = (value + value).bitcast::<u32>();
    }
}

trait Named {
    const NUMBER: u32;

    #[kernel]
    fn number(out: &mut [u32]) {
        out[Grid::id().x] = Self::NUMBER;
    }
}

struct One;
struct Two;

impl Named for One {
    const NUMBER: u32 = 1;
}

impl Named for Two {
    const NUMBER: u32 = 2;
}

#[test]
fn generics_around_a_kernel_make_kernels_of_their_own() -> mibri::Result<()> {
    let device = Devices::tested();
    let out = device.buffer_from(&[1u32])?;
    device.run(Generic::<u32>::double(&out), 1)?;
    assert_eq!(out.read()?, [2]);
    out.write(&[1.5f32.to_bits()])?;
    device.run(Generic::<f32>::double(&out), 1)?;
    assert_eq!(out.read()?, [3.0f32.to_bits()]);
    device.run(One::number(&out), 1)?;
    assert_eq!(out.read()?, [1]);
    device.run(Two::number(&out), 1)?;
    assert_eq!(out.read()?, [2]);
    Ok(())
}
