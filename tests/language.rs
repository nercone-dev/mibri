//! Kernels mean what the same Rust code means.

mod common;

use common::Devices;
use mibri::prelude::*;

macro_rules! constant_kernels {
    ($($name:ident $value:literal;)*) => {
        $(
            #[kernel]
            fn $name(out: &mut [u32]) {
                out[0] = $value;
            }
        )*
    };
}

constant_kernels! {
    one 1;
    two 2;
}

#[test]
fn kernels_of_one_macro_are_different_programs() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(1).unwrap();
        for (kernel, value) in [(one(&out), 1), (two(&out), 2)] {
            device.run(kernel, 1).unwrap();
            assert_eq!(out.read().unwrap(), [value]);
        }
    });
}

/// The names are ones that generated code could use too.
#[kernel]
fn names(place: u32, invocation: u32, out: &mut [u32]) {
    let mut target = 10u32;
    target += place;
    let value = target;
    let right = value + invocation;
    let result = right * 2;
    out[0] = target;
    out[1] = result;
}

#[test]
fn names_of_the_user_are_kept_apart() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(2).unwrap();
        device.run(names(3, 4, &out), 1).unwrap();
        assert_eq!(out.read().unwrap(), [13, 34]);
    });
}

#[kernel]
#[allow(unexpected_cfgs)]
fn conditional(out: &mut [u32]) {
    let mut sum = 0u32;
    #[cfg(any())]
    {
        sum += 1;
    }
    #[cfg(test)]
    {
        sum += 2;
    }
    #[cfg(any())]
    for i in 0..4 {
        sum += 4 + i;
    }
    #[cfg(test)]
    let more = 8u32;
    out[0] = sum + more;
}

#[test]
fn cfg_removes_statements() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(1).unwrap();
        device.run(conditional(&out), 1).unwrap();
        assert_eq!(out.read().unwrap(), [10]);
    });
}

#[function]
fn next(i: &mut u32) -> u32 {
    *i += 1;
    *i * 10
}

#[kernel]
fn order(out: &mut [u32]) {
    let mut i = 0u32;
    out[i] = next(&mut i);
    out[i] += next(&mut i);
}

#[test]
fn the_right_side_is_computed_first() {
    fn next(i: &mut usize) -> u32 {
        *i += 1;
        *i as u32 * 10
    }
    let mut expected = [0u32; 4];
    let mut i = 0;
    let value = next(&mut i);
    expected[i] = value;
    let value = next(&mut i);
    expected[i] += value;
    Devices::each(|device| {
        let out = device.buffer_from(&[0u32; 4]).unwrap();
        device.run(order(&out), 1).unwrap();
        assert_eq!(out.read().unwrap(), expected);
    });
}

#[kernel]
fn long_ranges(counts: &mut [u32], sums: &mut [i32]) {
    for i in (-2_000_000_000i32..2_000_000_000i32).step_by(1_000_000_000) {
        counts[0] += 1;
        sums[0] ^= i;
    }
    for i in (-100i8..100i8).rev() {
        counts[1] += 1;
        sums[1] = sums[1] * 3 + i as i32;
    }
    for i in (5i32..-5i32).step_by(2) {
        counts[2] += 1;
        sums[2] += i;
    }
    for i in (250u8..255u8).step_by(3).rev() {
        counts[3] += 1;
        sums[3] = sums[3] * 1000 + i as i32;
    }
}

#[test]
fn ranges_may_be_longer_than_their_type_counts() {
    let (mut counts, mut sums) = ([0u32; 4], [0i32; 4]);
    for i in (-2_000_000_000i32..2_000_000_000).step_by(1_000_000_000) {
        counts[0] += 1;
        sums[0] ^= i;
    }
    for i in (-100i8..100).rev() {
        counts[1] += 1;
        sums[1] = sums[1].wrapping_mul(3).wrapping_add(i as i32);
    }
    for i in (250u8..255).step_by(3).rev() {
        counts[3] += 1;
        sums[3] = sums[3] * 1000 + i as i32;
    }
    Devices::each(|device| {
        let found = (device.buffer_from(&[0u32; 4]).unwrap(), device.buffer_from(&[0i32; 4]).unwrap());
        device.run(long_ranges(&found.0, &found.1), 1).unwrap();
        assert_eq!((found.0.read().unwrap(), found.1.read().unwrap()), (counts.to_vec(), sums.to_vec()));
    });
}

#[kernel]
fn private_array(out: &mut [f32]) {
    let i = Global::id().x;
    let mut a: [f32; 4] = [0.5; 4];
    a[i % 4] = i as f32;
    out[i] = a[0] + a[1] + a[2] + a[3];
}

#[test]
fn arrays_can_have_a_type() {
    Devices::each(|device| {
        let out = device.buffer::<f32>(8).unwrap();
        device.run(private_array(&out), 8).unwrap();
        assert_eq!(out.read().unwrap(), (0..8).map(|i| 1.5 + i as f32).collect::<Vec<_>>());
    });
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, KernelType)]
struct Named {
    bar: f32,
    bag: f32,
    x: f32,
    ab: f32,
}

#[kernel]
fn fields(values: &mut [Named]) {
    let i = Global::id().x;
    values[i].bar = 1.0;
    values[i].bag += 2.0;
    values[i].x = values[i].bar + values[i].bag;
    values[i].ab = values[i].x;
}

#[test]
fn fields_may_have_names_like_components() {
    Devices::each(|device| {
        let values = device.buffer_from(&[Named { bar: 0.0, bag: 5.0, x: 0.0, ab: 0.0 }]).unwrap();
        device.run(fields(&values), 1).unwrap();
        assert_eq!(values.read().unwrap(), [Named { bar: 1.0, bag: 7.0, x: 8.0, ab: 8.0 }]);
    });
}

#[kernel]
fn unused_reduction(counter: &mut [u32]) {
    let _unused = Subgroup::add(Global::id().x);
    counter[0].atomic_add(1);
}

#[test]
fn no_more_invocations_run_than_asked_for() {
    Devices::each(|device| {
        let counter = device.buffer_from(&[0u32]).unwrap();
        match device.run(unused_reduction(&counter), 10) {
            Ok(_) => assert_eq!(counter.read().unwrap(), [10]),
            Err(error) => assert!(error.to_string().contains("whole workgroups"), "{error}"),
        }
    });
}

#[kernel]
fn shuffled(values: &[u32], out: &mut [u32]) {
    let i = Global::id().x;
    out[i] = Subgroup::shuffle(values[i], 3u32);
}

#[test]
fn shuffles_from_a_constant_lane() {
    Devices::each(|device| {
        let values: Vec<u32> = (0..256).map(|i| i * 3 + 1).collect();
        let out = device.buffer::<u32>(256).unwrap();
        device.run(shuffled(&device.buffer_from(&values).unwrap(), &out), 256).unwrap();
        let lanes = device.info().subgroup_size;
        let expected: Vec<u32> = (0..256).map(|i| values[(i / lanes * lanes + 3) as usize]).collect();
        assert_eq!(out.read().unwrap(), expected);
    });
}

#[kernel(workgroup = 64)]
fn leaves_together(stop: u32, out: &mut [u32]) {
    let i = Global::id().x;
    Group::barrier();
    for j in 0..10 {
        if j == stop {
            return;
        }
        out[i] += 1;
    }
    if i % 3 == 1 {
        return;
    }
    out[i] += 100;
}

#[test]
fn all_lanes_can_return_from_a_loop() {
    Devices::each(|device| {
        for (stop, expected) in [(4, [4, 4, 4]), (20, [110, 10, 110])] {
            let out = device.buffer_from(&[0u32; 192]).unwrap();
            device.run(leaves_together(stop, &out), 192).unwrap();
            for (i, found) in out.read().unwrap().into_iter().enumerate() {
                assert_eq!(found, expected[i % 3], "{i}");
            }
        }
    });
}

#[kernel]
fn far_places(input: &[u32], atomics: &mut [u32], out: &mut [u32]) {
    let i = Global::id().x;
    atomics[i + 1000].atomic_store(i + 5);
    out[i * 3] = atomics[i + 1000].atomic_load();
    out[i * 3 + 1] = atomics[i + 1000].atomic_add(3);
    out[i * 3 + 2] = input[i * 0x4000_0001u32];
}

#[test]
fn reads_outside_give_zero() {
    Devices::each(|device| {
        let input: Vec<u32> = (1..=64).collect();
        let (input, atomics) = (device.buffer_from(&input).unwrap(), device.buffer_from(&[7u32; 64]).unwrap());
        let out = device.buffer::<u32>(64 * 3).unwrap();
        device.run(far_places(&input, &atomics, &out), 64).unwrap();
        for (i, found) in out.read().unwrap().chunks(3).enumerate() {
            // Only multiples of four come back to small numbers.
            let index = (i as u32).wrapping_mul(0x4000_0001) as usize;
            let expected = if index < 64 { index as u32 + 1 } else { 0 };
            assert_eq!(found, [0, 0, expected], "{i}");
        }
        assert_eq!(atomics.read().unwrap(), [7; 64]);
    });
}

#[kernel(workgroup = 1)]
fn one_by_one(out: &mut [u32], counts: &mut [u32]) {
    let id = Global::id();
    out[id.y] = Group::id().y + id.x * 7;
    counts[0].atomic_max(Group::count().y);
}

#[test]
fn dispatches_can_have_many_workgroups() {
    Devices::each(|device| {
        const COUNT: u32 = 200_001;
        let out = device.buffer::<u32>(COUNT as usize).unwrap();
        let counts = device.buffer_from(&[0u32]).unwrap();
        device.run(one_by_one(&out, &counts), [1, COUNT]).unwrap();
        assert!(out.read().unwrap().into_iter().eq(0..COUNT));
        assert_eq!(counts.read().unwrap(), [COUNT]);
    });
}

#[kernel(workgroup = 64)]
fn every_atomic<T: Integer + AtomicNumber>(values: &mut [T], shared: &mut [T]) {
    let i = Global::id().x;
    let one = T::from_f64(1.0).constant();
    let number = i as T;
    let own = Group::shared::<T>(9);
    for j in 0..9 {
        if Local::index() == j {
            own[j] = values[j];
        }
    }
    Group::barrier();
    #[unroll]
    for place in [values, own] {
        place[0].atomic_add(number);
        place[1].atomic_sub(number);
        place[2].atomic_min(number + one);
        place[3].atomic_max(number + one);
        place[4].atomic_and(number | T::from_f64(64.0));
        place[5].atomic_or(number);
        place[6].atomic_xor(number);
        if i == 9 {
            place[7].atomic_exchange(one);
            place[8].atomic_compare_exchange(T::from_f64(100.0), one);
        }
    }
    Group::barrier();
    if i < 9 {
        shared[i] = own[i];
    }
}

fn test_atomics<T: Integer + AtomicNumber + std::fmt::Debug>(device: &mibri::Device) {
    let numbers = |values: [f64; 9]| values.map(T::from_f64);
    let start = numbers([5.0, 5000.0, 50.0, 50.0, 127.0, 64.0, 1.0, 3.0, 100.0]);
    let expected = numbers([2021.0, 2984.0, 1.0, 64.0, 64.0, 127.0, 1.0, 1.0, 1.0]);
    let (values, shared) = (device.buffer_from(&start).unwrap(), device.buffer::<T>(9).unwrap());
    device.run(every_atomic(&values, &shared), 64).unwrap();
    assert_eq!((values.read().unwrap(), shared.read().unwrap()), (expected.to_vec(), expected.to_vec()));
}

#[test]
fn atomics_of_every_type() {
    Devices::each(|device| {
        test_atomics::<u32>(device);
        test_atomics::<i32>(device);
        if device.info().atomic64 {
            test_atomics::<u64>(device);
            test_atomics::<i64>(device);
        }
    });
}

#[kernel(workgroup = 64)]
fn shared_floats(out: &mut [f32]) {
    let i = Local::index();
    let shared = Group::shared::<f32>(3);
    if i < 3 {
        shared[i] = 0.5;
    }
    Group::barrier();
    shared[0].atomic_add(1.5);
    if i == 7 {
        shared[1].atomic_store(-2.0);
        let old = shared[2].atomic_exchange(8.0);
        out[3] = old;
    }
    Group::barrier();
    if i < 3 {
        out[i] = shared[i].atomic_load() + shared[i];
    }
}

#[test]
fn atomics_of_shared_floats() {
    Devices::each(|device| {
        let out = device.buffer::<f32>(4).unwrap();
        device.run(shared_floats(&out), 64).unwrap();
        assert_eq!(out.read().unwrap(), [193.0, -4.0, 16.0, 0.5]);
    });
}

#[kernel]
fn halves(values: &[f64], out: &mut [u16]) {
    let i = Global::id().x;
    out[i] = (values[i] as f16).bitcast::<u16>();
}

/// Conversions round once: to the nearest, not to the nearest of the nearest
/// `f32`.
#[test]
fn halves_of_doubles_are_rounded_once() {
    let small = 2f64.powi(-40);
    let cases = [
        (1.0 + 2f64.powi(-11) + small, 0x3c01),
        (1.0 + 2f64.powi(-11) - small, 0x3c00),
        (1.0 + 2f64.powi(-11), 0x3c00),
        (1.0 + 3.0 * 2f64.powi(-11) - small, 0x3c01),
        (-1.0 - 2f64.powi(-11) - small, 0xbc01),
        (65519.99999999, 0x7bff),
        (65520.0, 0x7c00),
        (f64::MAX, 0x7c00),
        (2f64.powi(-25), 0x0000),
        (2f64.powi(-25) + 2f64.powi(-60), 0x0001),
        (1.0e-300, 0x0000),
        (0.0, 0x0000),
        (f64::NEG_INFINITY, 0xfc00),
    ];
    for (value, bits) in cases {
        assert_eq!(f16::from_bits(bits), <f16 as Number>::from_f64(value), "{value:e} on the host");
    }
    Devices::each(|device| {
        // Without `f16` of its own a Vulkan device goes by way of `f32`.
        if !device.info().float64 || !device.info().float16 || !Devices::is_exact(device) {
            return;
        }
        let values = device.buffer_from(&cases.map(|(value, _)| value)).unwrap();
        let out = device.buffer::<u16>(cases.len()).unwrap();
        device.run(halves(&values, &out), cases.len() as u32).unwrap();
        for ((value, bits), found) in cases.iter().zip(out.read().unwrap()) {
            assert_eq!(found, *bits, "{value:e}");
        }
    });
}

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

macro_rules! typed_kernel {
    ($name:ident, $type:ty, $slice:ty, $range:expr) => {
        #[kernel]
        fn $name(values: $slice) {
            let mut sum: $type = 0.0;
            for i in $range {
                sum += values[i];
            }
            values[Global::id().x] = sum;
        }
    };
}

typed_kernel!(sum_of_four, f32, &mut [f32], 0..4u32);

/// Types and ranges that come out of a macro are what they look like.
#[test]
fn macros_can_write_kernels() {
    Devices::each(|device| {
        let values = device.buffer_from(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        device.run(sum_of_four(&values), 1).unwrap();
        assert_eq!(values.read().unwrap()[0], 10.0);
    });
}

#[kernel(workgroup = 6)]
fn small_group(out: &mut [u64], halves: &mut [f16]) {
    let i = Global::id().x;
    let value = (i + 1) as u64;
    out[i * 3] = Subgroup::add(value);
    out[i * 3 + 1] = Subgroup::max(value);
    out[i * 3 + 2] = Subgroup::inclusive_add(value);
    halves[i] = Subgroup::min(value as f16);
}

/// Lanes that do not exist take no part.
#[test]
fn subgroups_can_have_missing_lanes() {
    Devices::each(|device| {
        if device.info().subgroup_size < 6 {
            return;
        }
        let out = device.buffer::<u64>(18).unwrap();
        let halves = device.buffer::<f16>(6).unwrap();
        device.run(small_group(&out, &halves), 6).unwrap();
        let expected: Vec<u64> = (1..=6).flat_map(|i| [21, 6, i * (i + 1) / 2]).collect();
        assert_eq!(out.read().unwrap(), expected);
        assert_eq!(halves.read().unwrap(), [f16::ONE; 6]);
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

#[test]
#[should_panic(expected = "end a recursion")]
fn endless_recursion_is_caught() {
    let device = Device::with_backend(Devices::all()[0].info().backend).unwrap();
    let out = device.buffer::<u32>(1).unwrap();
    let _ = device.run(recursive(&out, 3), 1);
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

#[kernel]
fn declared_later(out: &mut [u32]) {
    for i in 0..4u32 {
        let x: u32;
        if i == 0 {
            x = 7;
        }
        out[i] = x;
    }
}

/// Rust refuses to read such a variable. Here it is zero, and never what another
/// round left.
#[test]
fn variables_do_not_outlive_a_round() {
    Devices::each(|device| {
        let out = device.buffer_from(&[9u32; 4]).unwrap();
        device.run(declared_later(&out), 1).unwrap();
        assert_eq!(out.read().unwrap(), [7, 0, 0, 0]);
    });
}

macro_rules! put {
    ($out:expr, $value:expr) => {
        Variable::set(&$out.at(0u32), $value)
    };
}

#[kernel]
fn left_out(out: &mut [u32]) {
    put! { out, 1u32 }
    #[cfg(any())]
    put! { out, 2u32 }
}

#[test]
fn what_is_configured_away_is_not_there() {
    Devices::each(|device| {
        let out = device.buffer_from(&[0u32]).unwrap();
        device.run(left_out(&out), 1).unwrap();
        assert_eq!(out.read().unwrap(), [1]);
    });
}

#[allow(clippy::excessive_precision)]
#[kernel]
fn literals(out: &mut [f32]) {
    let typed: f32 = 1.00000017881393432617187499;
    out[0] = typed;
    out[1] = -1.00000017881393432617187499;
    out[2] = 0.1;
}

/// Literals are the nearest number of their own type.
#[test]
#[allow(clippy::excessive_precision)]
fn literals_are_rounded_once() {
    Devices::each(|device| {
        let out = device.buffer::<f32>(3).unwrap();
        device.run(literals(&out), 1).unwrap();
        let expected = [1.00000017881393432617187499f32, -1.00000017881393432617187499, 0.1];
        assert_eq!(out.read().unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(), expected.map(f32::to_bits));
    });
}

#[kernel]
fn unused_sum(#[constant] steps: u32, values: &[f32], out: &mut [f32]) {
    let i = Global::id().x;
    let (mut kept, mut lost, mut others) = (0.0f32, 0.0f32, 1.0f32);
    for step in 0..steps {
        let value = values[i] + step as f32;
        kept += value;
        lost += value.sin() * others;
        others += lost;
    }
    out[i] = kept;
}

/// Sums that are only read to add to them change nothing.
#[test]
fn what_nobody_reads_changes_nothing() {
    Devices::each(|device| {
        let values = device.buffer_from(&[1.0f32, 2.0]).unwrap();
        let out = device.buffer::<f32>(2).unwrap();
        device.run(unused_sum(4, &values, &out), 2).unwrap();
        assert_eq!(out.read().unwrap(), [10.0, 14.0]);
    });
}

#[kernel]
fn folded_double(values: &mut [f32]) {
    let third: f64 = 0.25;
    let i = Global::id().x;
    values[i] = values[i] * (third as f32);
}

/// Types that only constants had are no reason to refuse a kernel.
#[test]
fn constants_of_doubles_need_no_doubles() {
    Devices::each(|device| {
        let values = device.buffer_from(&[8.0f32]).unwrap();
        device.run(folded_double(&values), 1).unwrap();
        assert_eq!(values.read().unwrap(), [2.0]);
    });
}

mod shapes {
    use mibri::prelude::*;

    /// Only this name leaves the module with it.
    #[derive(Clone, Copy, Debug, PartialEq, KernelType)]
    #[repr(C)]
    pub struct Span {
        pub start: u32,
        pub length: u32,
    }
}

use shapes::Span as Piece;

#[kernel]
fn spans(out: &mut [Piece]) {
    let i = Global::id().x;
    let first = Piece { start: i, length: 1 };
    out[i] = Piece { length: first.start + 2, ..first };
}

#[test]
fn structures_need_no_other_name() {
    Devices::each(|device| {
        let out = device.buffer::<Piece>(2).unwrap();
        device.run(spans(&out), 2).unwrap();
        assert_eq!(out.read().unwrap(), [Piece { start: 0, length: 2 }, Piece { start: 1, length: 3 }]);
    });
}

#[kernel]
fn large_literals(out: &mut [u64], halves: &mut [f16], #[constant] number: f64, #[constant] step: Option<u32>) {
    out[0] = 3_000_000_000 as u64;
    out[1] = 0xFFFF_FFFF_FFFF as u64;
    // No such element.
    out[3_000_000_000] = 1;
    if let Some(step) = host!(step) {
        out[2] = step as u64;
    }
    halves[0] = number as f16;
}

/// Literals have the type they are cast to, and conversions to halves round once.
#[test]
fn constants_are_what_they_are_in_rust() {
    // A little more than the middle of two halves: by way of an `f32` it is the middle.
    let number = 1.0 + 2f64.powi(-11) + 2f64.powi(-40);
    Devices::each(|device| {
        let (out, halves) = (device.buffer_from(&[0u64; 3]).unwrap(), device.buffer::<f16>(1).unwrap());
        device.run(large_literals(&out, &halves, number, Some(7)), 1).unwrap();
        assert_eq!(out.read().unwrap(), [3_000_000_000, 0xFFFF_FFFF_FFFF, 7]);
        assert_eq!(halves.read().unwrap()[0].to_bits(), 0x3C01);
    });
}

#[kernel(workgroup = 8)]
fn known_limits(bytes: &[u8], out: &mut [u32]) {
    let counts = Group::shared::<u32>(256);
    counts[Local::index()].atomic_store(0);
    Group::barrier();
    counts[bytes[Local::index()] as u32].atomic_add(1);
    let mut table = [0u32; 16];
    for k in (0..16).rev() {
        table[k] = k;
    }
    for k in (0..16).step_by(3) {
        table[k] = 0;
    }
    Group::barrier();
    let i = Local::index();
    out[Global::id().x] = table[i] + counts[i] * 100;
}

#[test]
fn indices_come_from_loops_and_small_integers() {
    Devices::each(|device| {
        let (bytes, out) = (device.buffer_from(&[3u8; 8]).unwrap(), device.buffer::<u32>(8).unwrap());
        device.run(known_limits(&bytes, &out), 8).unwrap();
        let expected: Vec<u32> =
            (0..8).map(|i| if i % 3 == 0 { 0 } else { i } + if i == 3 { 800 } else { 0 }).collect();
        assert_eq!(out.read().unwrap(), expected);
    });
}

struct Settings {
    x: Option<u32>,
    list: [Option<u32>; 2],
}

/// Named as code that the macros write could be.
#[derive(Clone, Copy, Debug, PartialEq, KernelType)]
#[repr(C)]
struct Counterpart {
    value: i64,
}

#[kernel]
fn of_the_host(out: &mut [Counterpart], #[constant] first: Option<u32>, #[constant] second: Option<u32>) {
    let settings = host!(Settings { x: first, list: [None, second] });
    if let Some(x) = settings.x {
        out[0] = Counterpart { value: x as i64 };
    }
    if let Some(x) = settings.list[1]
        && host!(settings.x) == Some(4)
    {
        out[1] = Counterpart { value: x as i64 };
    }
    out[2] = Counterpart { value: -9_223_372_036_854_775_808 as i64 };
}

#[test]
fn conditions_on_the_host_are_plain_rust() {
    Devices::each(|device| {
        let out = device.buffer_from(&[Counterpart { value: 0 }; 3]).unwrap();
        device.run(of_the_host(&out, Some(4), Some(5)), 1).unwrap();
        let found: Vec<i64> = out.read().unwrap().iter().map(|element| element.value).collect();
        assert_eq!(found, [4, 5, i64::MIN]);
    });
}
