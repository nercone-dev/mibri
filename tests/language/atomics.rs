//! Atomic operations on buffers and shared memory.

use super::*;

#[kernel]
fn count(bins: &mut [u32], flags: &mut [u32], total: &mut [f32]) {
    let i = Global::id().x;
    bins[i % 10].atomic_add(1);
    flags[0].atomic_max(i);
    flags[1].atomic_or(1u32 << (i % 32));
    flags[2].atomic_min(i + 5);
    total[0].atomic_add(0.5);
}

#[test]
fn atomics() {
    Devices::each(|device| {
        let bins = device.buffer_from(&[0u32; 10]).unwrap();
        let flags = device.buffer_from(&[0, 0, u32::MAX]).unwrap();
        let total = device.buffer_from(&[0.0f32]).unwrap();
        device.run(count(&bins, &flags, &total), 10_000).unwrap();
        assert_eq!(bins.read().unwrap(), [1000; 10]);
        assert_eq!(flags.read().unwrap(), [9999, u32::MAX, 5]);
        assert_eq!(total.read().unwrap(), [5000.0]);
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

fn test_atomics<T: Integer + AtomicNumber + std::fmt::Debug>(device: &Device) {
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
