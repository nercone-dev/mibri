//! Loops and branches.

use super::*;

#[kernel]
fn collatz(numbers: &mut [u32]) {
    let i = Global::id().x;
    let mut n = numbers[i];
    let mut steps = 0u32;
    while n != 1 {
        if n % 2 == 0 {
            n /= 2;
        } else {
            n = 3 * n + 1;
        }
        steps += 1;
    }
    numbers[i] = steps;
}

#[test]
fn loops_end_for_each_invocation_by_itself() {
    fn steps(mut n: u32) -> u32 {
        let mut steps = 0;
        while n != 1 {
            n = if n.is_multiple_of(2) { n / 2 } else { 3 * n + 1 };
            steps += 1;
        }
        steps
    }
    Devices::each(|device| {
        let numbers: Vec<u32> = (1..=5000).collect();
        let buffer = device.buffer_from(&numbers).unwrap();
        device.run(collatz(&buffer), numbers.len() as u32).unwrap();
        assert_eq!(buffer.read().unwrap(), numbers.iter().map(|n| steps(*n)).collect::<Vec<_>>());
    });
}

#[kernel]
fn control_flow(out: &mut [u32]) {
    let i = Global::id().x;
    let mut sum = 0u32;
    for j in 0..20 {
        if j == i % 7 {
            continue;
        }
        if j > i {
            break;
        }
        for k in 0..j {
            if k == 5 {
                break;
            }
            sum += k * j;
        }
        sum += 1;
    }
    if sum % 3 == 0 {
        out[i] = sum;
        return;
    }
    out[i] = sum + 1000;
}

#[test]
fn nested_breaks_continues_and_returns() {
    fn expected(i: u32) -> u32 {
        let mut sum = 0;
        for j in 0..20 {
            if j == i % 7 {
                continue;
            }
            if j > i {
                break;
            }
            for k in 0..j {
                if k == 5 {
                    break;
                }
                sum += k * j;
            }
            sum += 1;
        }
        if sum % 3 == 0 { sum } else { sum + 1000 }
    }
    Devices::each(|device| {
        let out = device.buffer::<u32>(300).unwrap();
        device.run(control_flow(&out), 300).unwrap();
        assert_eq!(out.read().unwrap(), (0..300).map(expected).collect::<Vec<_>>());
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
