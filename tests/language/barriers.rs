//! What barriers order, and what is kept across them.

use super::*;

#[kernel(workgroup = 64)]
fn sum_groups(values: &[u32], sums: &mut [u32]) {
    let shared = Group::shared::<u32>(64);
    let i = Local::index();
    shared[i] = values[Global::id().x];
    Group::barrier();
    let mut width = 32u32;
    while width > 0 {
        if i < width {
            shared[i] += shared[i + width];
        }
        Group::barrier();
        width /= 2;
    }
    if i == 0 {
        sums[Group::id().x] = shared[0];
    }
}

#[test]
fn barriers_order_shared_memory() {
    Devices::each(|device| {
        let values: Vec<u32> = (0..64 * 50).map(|i| i * 7 + 3).collect();
        let input = device.buffer_from(&values).unwrap();
        let sums = device.buffer::<u32>(50).unwrap();
        device.run(sum_groups(&input, &sums), values.len() as u32).unwrap();
        let expected: Vec<u32> = values.chunks(64).map(|c| c.iter().sum()).collect();
        assert_eq!(sums.read().unwrap(), expected);
    });
}

#[test]
fn collective_kernels_need_whole_groups() {
    Devices::each(|device| {
        let input = device.buffer_from(&[1u32; 100]).unwrap();
        let sums = device.buffer::<u32>(2).unwrap();
        assert!(matches!(device.run(sum_groups(&input, &sums), 100), Err(Error::Invalid(_))));
    });
}

#[kernel(workgroup = 8)]
fn only_constants(out: &mut [u32]) {
    // SAFETY: the buffer has two elements.
    unsafe { Language::unchecked(|| out[0] = 7) };
    Group::barrier();
}

#[kernel(workgroup = 8)]
fn unreachable_barrier(out: &mut [u32]) {
    let i = Global::id().x;
    out[i] = i + 5;
    return;
    #[allow(unreachable_code)]
    Group::barrier();
}

/// What is done before a barrier is done, also if nothing of it is needed afterwards.
#[test]
fn barriers_need_nothing_to_wait_with() {
    Devices::each(|device| {
        let out = device.buffer_from(&[1u32, 2]).unwrap();
        device.run(only_constants(&out), 8).unwrap();
        assert_eq!(out.read().unwrap(), [7, 2]);
        let out = device.buffer::<u32>(8).unwrap();
        device.run(unreachable_barrier(&out), 8).unwrap();
        assert_eq!(out.read().unwrap(), [5, 6, 7, 8, 9, 10, 11, 12]);
    });
}

/// Values and variables that are computed, changed and read on different sides of barriers, in
/// loops and around them.
#[kernel(workgroup = 8)]
fn across_barriers(out: &mut [u32]) {
    let shared = Group::shared::<u32>(8);
    let (i, local) = (Global::id().x, Local::index());
    let early = i * 3;
    let dead = i * 100 + 1;
    let mut sum = dead ^ (i * 100 + 1);
    let mut late = 0u32;
    let mut carried = i;
    for round in 0..3 {
        let before = i + round;
        shared[local] = carried;
        Group::barrier();
        // `carried` comes from the round before, `before` from this one.
        sum += shared[(local + 1) % 8] + before;
        carried += early;
        Group::barrier();
        if round == 1 {
            late = sum;
        }
    }
    Group::barrier();
    out[i] = sum + late * 1000 + early;
}

#[test]
fn values_outlive_barriers() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(16).unwrap();
        device.run(across_barriers(&out), 16).unwrap();
        let expected = |i: u32| {
            let next = i / 8 * 8 + (i % 8 + 1) % 8;
            let (mut sum, mut late) = (0, 0);
            for round in 0..3 {
                sum += next + next * 3 * round + i + round;
                late = if round == 1 { sum } else { late };
            }
            sum + late * 1000 + i * 3
        };
        assert_eq!(out.read().unwrap(), (0..16).map(expected).collect::<Vec<_>>());
    });
}

/// What comes after the end of a kernel does not run, also if it is a barrier.
#[kernel(workgroup = 16)]
fn ended(out: &mut [u32], n: u32) {
    let mut a = 1u32;
    a += n;
    let i = Global::id().x;
    out[i] = a;
    if n > 3 {
        return;
    } else {
        return;
    }
    Group::barrier();
    out[i] = 8;
}

#[test]
fn barriers_after_the_end() {
    Devices::each(|device| {
        let out = device.buffer_from(&[0u32; 16]).unwrap();
        device.run(ended(&out, 5), 16).unwrap();
        assert_eq!(out.read().unwrap(), [6; 16]);
    });
}
