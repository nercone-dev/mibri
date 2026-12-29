//! Indices near the ends of what 32 bits can hold, and several of them that belong together: engines
//! compute before a loop, or at the start of a kernel, that all of them are inside of their buffers.

use super::*;
use std::time::{Duration, Instant};

/// Sums that pass 2^31 on the way to a small number.
#[kernel(workgroup = 1)]
fn select_far_away(to: &mut [u32], far: u32, width: u32) {
    for i in 0..width {
        let forwards = far + i + far;
        let backwards = far + (width - 1 - i) + far;
        to[(i % 2 == 0).select::<u32>(forwards, backwards) - far - far] = i + 1;
    }
}

#[test]
fn numbers_may_pass_the_sign_on_their_way() {
    Devices::each(|device| {
        for far in [0u32, 5, 1_500_000_000, 0x3fff_fff0, 0x4000_0000, 0x7fff_ffff, 0x8000_0000, u32::MAX] {
            // (An odd number of rounds: each place is written in one of them.)
            let to = Walled::new(device, &[7u32; 65]);
            device.run(select_far_away(&to, far, 65), 20).unwrap();
            let expected: Vec<_> = (0..65).map(|at| if at % 2 == 0 { at + 1 } else { 65 - at }).collect();
            assert_eq!(to.read(), expected, "{far}");
        }
    });
}

/// The same with a part that is computed before the loop, and differs from invocation to invocation.
#[kernel(workgroup = 64)]
fn start_far_away(from: &[u32], to: &mut [u32], far: u32, width: u32) {
    let id = Global::id().x;
    let start = (id & 7) + far;
    let mut sum = 0u32;
    let mut x = id as f32;
    for i in 0..width {
        sum += from[start + i - far] * (i + 1);
        #[unroll]
        for _ in 0..12 {
            x = (x * 1.5 + 0.25).sqrt();
        }
    }
    to[id] = sum + (x > 1e30).select::<u32>(1, 0);
}

#[test]
fn starts_may_be_beyond_the_sign() {
    Devices::each(|device| {
        let numbers = Host::numbers(64);
        for far in [0u32, 5, 0x7fff_fff0, 0x7fff_ffff, 0xffff_fff0] {
            let to = Walled::new(device, &[7u32; 64]);
            device.run(start_far_away(&Walled::new(device, &numbers), &to, far, 40), 64).unwrap();
            let expected = (0..64u32).map(|id| {
                let part = |i: u32| numbers[((id & 7) + i) as usize].wrapping_mul(i + 1);
                (0..40).fold(0u32, |sum, i| sum.wrapping_add(part(i)))
            });
            assert_eq!(to.read(), expected.collect::<Vec<_>>(), "{far}");
        }
    });
}

/// Places behind the first 2^31 elements.
#[kernel(workgroup = 1)]
fn read_far_away(from: &[u8], to: &mut [u32], start: u32, width: u32) {
    let (mut masked, mut selected, mut near) = (0u32, 0u32, 0u32);
    for i in 0..width {
        masked += from[(i + start) & 0x8000_000f] as u32 * (i + 1);
        selected += from[(i % 2 == 0).select::<u32>(start + i, start)] as u32 * (i + 1);
        near += from[start - 2 + i] as u32 + from[start + i] as u32 * 1000;
    }
    let row = Global::id().x * 3;
    to[row] = masked;
    to[row + 1] = selected;
    to[row + 2] = near;
}

#[test]
fn buffers_may_have_more_than_2_31_elements() {
    const START: u32 = 1 << 31;
    const END: u32 = START + 16;
    let byte = |at: u32| match at {
        ..START => 0,
        START..END => at - START + 1,
        END.. => 0,
    };
    Devices::each_processor(|device| {
        // (The system gives memory when it is used, which is a page here. Small machines refuse.)
        let Ok(from) = device.buffer::<u8>(END as usize) else { return };
        from.slice(..16).write(&[0; 16]).unwrap();
        from.slice(START as usize - 2..START as usize).write(&[0; 2]).unwrap();
        from.slice(START as usize..).write(&std::array::from_fn::<u8, 16, _>(|i| i as u8 + 1)).unwrap();
        let to = Walled::new(device, &[7u32; 27]);
        device.run(read_far_away(&from, &to, START, 24), 9).unwrap();
        let mut row = [0u32; 3];
        for i in 0..24 {
            row[0] += byte((i + START) & 0x8000_000f) * (i + 1);
            row[1] += byte(if i % 2 == 0 { START + i } else { START }) * (i + 1);
            row[2] += byte(START - 2 + i) + byte(START + i) * 1000;
        }
        assert_eq!(to.read(), row.repeat(9));
    });
}

/// Every way to hold an index within limits.
#[kernel(workgroup = 1)]
fn limited(from: &[u32], to: &mut [u32], width: u32, by: u32) {
    let mut sums = [0u32; 7];
    for i in 0..width {
        sums[0] = sums[0] * 31 + from[i] + from[i + 2] * 3;
    }
    for i in 0..width {
        sums[1] = sums[1] * 31 + from[(i * 7) % by];
    }
    for i in 0..width {
        sums[2] = sums[2] * 31 + from[(i % 2 == 0).select::<u32>(i, i + 9)];
    }
    for i in 0..width {
        sums[3] = sums[3] * 31 + from[(i * 5) & 15];
    }
    for i in 0..width {
        sums[4] = sums[4] * 31 + from[(i - 3).min(12)];
    }
    for i in 0..width {
        sums[5] = sums[5] * 31 + from[(i as i32 - 4).clamp(-1, by as i32) as u32];
    }
    for i in 0..width {
        sums[6] = sums[6] * 31 + from[(i * 9) / 4] + from[((i as i32 - 2) >> 1) as u32] * 5;
    }
    #[unroll]
    for n in 0..7u32 {
        to[Global::id().x * 7 + n] = sums[n];
    }
}

#[test]
fn limits_of_indices_are_met_to_the_element() {
    Devices::each(|device| {
        for length in (1..40u32).step_by(if Devices::compile_ahead() { 3 } else { 1 }) {
            for (width, by) in [(12u32, 0u32), (16, 1), (20, 9), (24, 10), (30, 11), (31, 12), (32, 20), (33, 33)] {
                let from = Host::numbers(length);
                let to = Walled::new(device, &[7u32; 7 * 17]);
                device.run(limited(&Walled::new(device, &from), &to, width, by), 17).unwrap();
                let read = |i: u32| Host::read(&from, i);
                let fold = |part: &dyn Fn(u32) -> u32| {
                    (0..width).fold(0u32, |sum, i| sum.wrapping_mul(31).wrapping_add(part(i)))
                };
                let half = |i: u32| ((i as i32 - 2) >> 1) as u32;
                let row = [
                    fold(&|i| read(i).wrapping_add(read(i + 2).wrapping_mul(3))),
                    fold(&|i| read((i * 7).checked_rem(by).unwrap_or(0))),
                    fold(&|i| read(if i % 2 == 0 { i } else { i + 9 })),
                    fold(&|i| read((i * 5) & 15)),
                    fold(&|i| read(i.wrapping_sub(3).min(12))),
                    fold(&|i| read((i as i32 - 4).max(-1).min(by as i32) as u32)),
                    fold(&|i| read(i * 9 / 4).wrapping_add(read(half(i)).wrapping_mul(5))),
                ];
                assert_eq!(to.read(), row.repeat(17), "{length} elements, {width} rounds, {by}");
            }
        }
    });
}

/// Indices that only differ by constants, some of them far apart, with stores between the loads.
#[kernel(workgroup = 1)]
fn groups(a: &mut [u32], out: &mut [u32], start: u32, other: u32) {
    let i = Global::id().x;
    let at = start + i;
    a[at + 1] = 1000 + i;
    let mut sum = a[at] * 3 + a[at - 1] * 5 + a[at + 5] * 7;
    sum += a[at + 0x7fff_ffff] * 11 + a[at + 0x8000_0000] * 13 + a[at - 0x7fff_fffe] * 17;
    if sum % 3 == 0 {
        sum += a[at + 2] + a[at + 3] * 3 + a[at + 9] * 5 + a[other] * 7;
        a[at + 2] = 5;
    }
    if sum % 5 == 0 {
        out[i] = sum;
        return;
    }
    a[other] = a[at + 7] + 1;
    out[i] = sum + a[at + 1];
}

#[test]
fn neighbours_are_inside_or_outside_each_for_itself() {
    Devices::each(|device| {
        for length in [1u32, 2, 3, 6, 7, 10, 17] {
            let starts = (0..18u32).chain((1..9).map(|n| 0u32.wrapping_sub(n)));
            for start in starts.chain((0..6).flat_map(|n| [0x8000_0002 - n, 0x7fff_fff6 + n])) {
                for other in [0, length - 1, length, 0x8000_0000] {
                    let mut numbers = Host::numbers(length);
                    let (a, out) = (Walled::new(device, &numbers), Walled::new(device, &[7u32]));
                    device.run(groups(&a, &out, start, other), 1).unwrap();
                    let sum_of = |numbers: &[u32], sum: u32, parts: &[(u32, u32)]| {
                        parts.iter().fold(sum, |sum, (by, factor)| {
                            sum.wrapping_add(Host::read(numbers, start.wrapping_add(*by)).wrapping_mul(*factor))
                        })
                    };
                    Host::write(&mut numbers, start.wrapping_add(1), 1000);
                    let parts =
                        [(0, 3), (u32::MAX, 5), (5, 7), (0x7fff_ffff, 11), (0x8000_0000, 13), (0x8000_0002, 17)];
                    let mut sum = sum_of(&numbers, 0, &parts);
                    if sum.is_multiple_of(3) {
                        sum = sum_of(&numbers, sum, &[(2, 1), (3, 3), (9, 5)]);
                        sum = sum.wrapping_add(Host::read(&numbers, other).wrapping_mul(7));
                        Host::write(&mut numbers, start.wrapping_add(2), 5);
                    }
                    if !sum.is_multiple_of(5) {
                        let next = Host::read(&numbers, start.wrapping_add(7)).wrapping_add(1);
                        Host::write(&mut numbers, other, next);
                        sum = sum.wrapping_add(Host::read(&numbers, start.wrapping_add(1)));
                    }
                    assert_eq!((out.read(), a.read()), (vec![sum], numbers), "{length} {start} {other}");
                }
            }
        }
    });
}

/// Some neighbours, of which the last ones may be outside alone.
#[kernel(workgroup = 1)]
fn neighbours(from: &[u32], to: &mut [u32], start: u32) {
    let at = start + Global::id().x;
    to[Global::id().x] = from[at] + from[at + 1] * 3 + from[at + 2] * 5 + from[at + 3] * 7;
}

#[test]
fn the_last_of_some_neighbours_may_be_outside() {
    Devices::each(|device| {
        for length in 1..12u32 {
            for start in (0..12u32).chain((0..6).map(|n| u32::MAX - n)) {
                let from = Host::numbers(length);
                let to = Walled::new(device, &[7u32; 3]);
                device.run(neighbours(&Walled::new(device, &from), &to, start), 3).unwrap();
                let expected = (0..3u32).map(|i| {
                    let part = |by: u32| Host::read(&from, start.wrapping_add(i + by)).wrapping_mul(2 * by + 1);
                    (0..4).fold(0u32, |sum, by| sum.wrapping_add(part(by)))
                });
                assert_eq!(to.read(), expected.collect::<Vec<_>>(), "{length} {start}");
            }
        }
    });
}

/// Many indices, and one of which nobody can tell the limits.
#[kernel(workgroup = 1)]
fn many(from: &[u32], to: &mut [u32], width: u32, #[constant] count: u32) {
    let mut sum = 0u32;
    for i in 0..width {
        sum += from[((i as i32) / -3) as u32];
        #[unroll]
        for k in 1..count {
            sum += from[i * k];
        }
    }
    to[Global::id().x] = sum;
}

#[test]
fn kernels_of_every_size_are_compiled() {
    Devices::each(|device| {
        let from = Host::numbers(64);
        for count in 12..28u32 {
            let to = Walled::new(device, &[7u32; 3]);
            device.run(many(&Walled::new(device, &from), &to, 40, count), 3).unwrap();
            let sum = (0..40u32).fold(0u32, |sum, i| {
                let first = Host::read(&from, ((i as i32) / -3) as u32);
                (1..count).fold(sum.wrapping_add(first), |sum, k| sum.wrapping_add(Host::read(&from, i * k)))
            });
            assert_eq!(to.read(), [sum; 3], "{count}");
        }
    });
}

/// Numbers that are used three times each: whoever looks at all uses anew never comes to an end.
#[kernel(workgroup = 1)]
fn entangled(from: &[f32], to: &mut [f32], width: u32) {
    let mut sum = 0.0f32;
    let start = from[Global::id().x].clamp(0.0, 0.5);
    for i in 0..width {
        let mut x = start + (i % 2) as f32 * 0.25;
        let mut n = i;
        #[unroll]
        for _ in 0..60 {
            x = x.mul_add(x, x * 0.25);
            n = (n ^ n >> 3) + n;
        }
        sum += from[(x * 8.0) as u32 % 16] + from[n % 16];
    }
    to[Global::id().x] = sum;
}

#[test]
fn numbers_that_are_used_often_take_no_longer_to_compile() {
    Devices::each_processor(|device| {
        let from: Vec<f32> = (0..16).map(|i| i as f32 / 16.0).collect();
        let to = Walled::new(device, &[0.0f32; 9]);
        let start = Instant::now();
        device.run(entangled(&Walled::new(device, &from), &to, 20), 9).unwrap();
        device.wait().unwrap();
        assert!(to.read().iter().all(|sum| sum.is_finite()));
        // (Some milliseconds. With each use looked at anew it would be years.)
        assert!(start.elapsed() < Duration::from_secs(20));
    });
}
