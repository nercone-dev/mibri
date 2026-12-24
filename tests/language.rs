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
