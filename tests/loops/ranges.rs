//! Loops inside of invocations: where they end, and what they add up.

use super::*;

/// Loops inside of invocations, with ends that differ and sums of several kinds.
#[kernel(workgroup = 1)]
fn sums(a: &[u8], b: &[u8], words: &[u32], to: &mut [u32], width: u32, height: u32, shift: u32) {
    let at = Global::id().x;
    let (mut sum, mut least, mut most, mut bits, mut odd) = (0u32, u32::MAX, i32::MIN, u32::MAX, 0u32);
    for y in 0..height {
        for x in 0..width {
            let (p, q) = (a[at + y * width + x] as i32, b[at + y * width + x + shift] as i32);
            sum += (p - q).abs() as u32;
            least = least.min(p as u32 + 1);
            most = most.max(q - p);
        }
    }
    for i in 0..width * height {
        bits &= words[i + at] | 0xff;
        odd ^= words[at + i * 3];
    }
    let mut dots = 0i32;
    for i in at..width + 2 {
        dots += words[i].dot4_signed(words[i + 1]);
    }
    to[at * 6] = sum;
    to[at * 6 + 1] = least;
    to[at * 6 + 2] = most as u32;
    to[at * 6 + 3] = bits;
    to[at * 6 + 4] = odd;
    to[at * 6 + 5] = dots as u32;
}

#[test]
fn loops_inside_of_invocations_end_where_buffers_do() {
    Devices::each(|device| {
        for width in [0, 1, 8, 15, 16, 17, 40] {
            for (height, shift) in [(1, 0), (3, 2), (16, u32::MAX), (2, 1 << 31)] {
                for spare in [0, 5, 64] {
                    let size = (width * height + spare).max(1);
                    let (a, b, words) = (Host::bytes(size), Host::numbers(size), Host::numbers(size));
                    let b: Vec<u8> = b.into_iter().map(|n| (n >> 7) as u8).collect();
                    let count = 9;
                    let to = Walled::new(device, &vec![u32::default(); count as usize * 6]);
                    let [first, second] = [&a, &b].map(|bytes| Walled::new(device, bytes));
                    let numbers = Walled::new(device, &words);
                    device.run(sums(&first, &second, &numbers, &to, width, height, shift), count).unwrap();
                    let mut expected = Vec::new();
                    for at in 0..count {
                        let (mut sum, mut least, mut most) = (0u32, u32::MAX, i32::MIN);
                        let (mut bits, mut odd, mut dots) = (u32::MAX, 0, 0i32);
                        for i in 0..width * height {
                            let p = Host::read(&a, at + i) as i32;
                            let q = Host::read(&b, (at + i).wrapping_add(shift)) as i32;
                            sum = sum.wrapping_add(p.abs_diff(q));
                            least = least.min(p as u32 + 1);
                            most = most.max(q - p);
                            bits &= Host::read(&words, i + at) | 0xff;
                            odd ^= Host::read(&words, at + i * 3);
                        }
                        for i in at..width + 2 {
                            let [p, q] = [i, i + 1].map(|i| Host::read(&words, i).to_le_bytes());
                            let parts = p.into_iter().zip(q).map(|(p, q)| p as i8 as i32 * q as i8 as i32);
                            dots = dots.wrapping_add(parts.sum());
                        }
                        expected.extend([sum, least, most as u32, bits, odd, dots as u32]);
                    }
                    assert_eq!(to.read(), expected, "{width} {height} {shift} {spare}");
                }
            }
        }
    });
}

/// Ends that wrap, and loops that count from below zero.
#[kernel(workgroup = 1)]
fn strange_ends(from: &[u32], to: &mut [u32], start: u32, end: u32, low: i32, high: i32) {
    let mut sum = 0u32;
    for i in start..end {
        sum += from[i + 1];
    }
    for i in low..high {
        sum += from[i as u32] * 3;
        sum += from[(i * 2 + 1) as u32] * 5;
    }
    for i in 0..end + 3 {
        for j in i..i + 9 {
            sum += from[i * 4 + j] * 7;
        }
        if i == 40 {
            break;
        }
    }
    to[Global::id().x] = sum;
}

#[test]
fn ends_of_loops_wrap_and_lie_below_zero() {
    Devices::each(|device| {
        let from = Host::numbers(50);
        let buffer = Walled::new(device, &from);
        let top = u32::MAX;
        for (start, end) in [(0, 49), (0, 60), (top - 20, top), (top - 3, 5), (9, 9), (30, 20), (0, top - 2)] {
            // (Four thousand million rounds are too many.)
            let start = if end > 1 << 31 { start.max(top - 30) } else { start };
            for (low, high) in [(0, 50), (-20, 20), (-9, -2), (40, 70), (5, -5), (i32::MAX - 9, i32::MAX)] {
                let to = Walled::new(device, &[0u32; 2]);
                device.run(strange_ends(&buffer, &to, start, end, low, high), 2).unwrap();
                let mut sum = 0u32;
                let mut add = |index: u32, by: u32| sum = sum.wrapping_add(Host::read(&from, index).wrapping_mul(by));
                (start..end).for_each(|i| add(i.wrapping_add(1), 1));
                for i in low..high {
                    add(i as u32, 3);
                    add(i.wrapping_mul(2).wrapping_add(1) as u32, 5);
                }
                for i in (0..end.wrapping_add(3)).take(41) {
                    (i..i + 9).for_each(|j| add(i * 4 + j, 7));
                }
                assert_eq!(to.read(), [sum; 2], "{start} {end} {low} {high}");
            }
        }
    });
}

/// A loop that ends before zero has no rounds from there on, whatever else is known of it.
#[kernel]
fn before_zero(from: &[u32], places: &[u32], to: &mut [u32], start: i32, end: i32) {
    let place = places[0];
    let mut sum = 0u32;
    for i in start..end {
        sum += from[(i + 100).min(5) as u32] + from[place];
        to[place] = 99;
    }
    to[0] = sum;
}

#[test]
fn loops_that_end_before_zero_stay_inside() {
    Devices::each(|device| {
        let from = Walled::new(device, &[1u32; 16]);
        for place in [20u32, 16, 3] {
            let (places, to) = (Walled::new(device, &[place]), Walled::new(device, &[7u32; 16]));
            device.run(before_zero(&from, &places, &to, -10, -3), 64).unwrap();
            let mut expected = vec![7; 16];
            Host::write(&mut expected, place, 99);
            expected[0] = 7 * if place < 16 { 2 } else { 1 };
            assert_eq!(to.read(), expected, "{place}");
        }
    });
}

/// Long loops, whose rounds a compiler may put together, with sums that depend on their order.
#[kernel(workgroup = 4)]
fn long_loops(from: &[f32], bytes: &[u8], to: &mut [Float2], start: u32, end: u32, low: i32) {
    let i = Global::id().x;
    let (mut sum, mut hash, mut count) = (0.0f32, 7u32, 0u32);
    for j in start + i..end {
        sum = sum * 0.5 + from[j];
        if bytes[j] > 100 {
            count += 1;
        }
    }
    for j in low..end as i32 {
        hash = hash * 31 + bytes[(j - low) as u32] as u32;
    }
    to[i] = float2(sum, ((hash ^ count) & 0xffff) as f32);
}

#[test]
fn long_loops_keep_their_order() {
    Devices::each(|device| {
        let bytes = Host::bytes(500);
        let from: Vec<f32> = bytes.iter().map(|byte| *byte as f32).collect();
        let (values, small) = (Walled::new(device, &from), Walled::new(device, &bytes));
        for (start, end, low) in [(0, 500, 0), (3, 499, -37), (0, 31, 5), (10, 9, 90), (450, 520, 400), (1, 77, -1)] {
            let to = Walled::new(device, &[Float2::default(); 11]);
            device.run(long_loops(&values, &small, &to, start, end, low), 11).unwrap();
            let expected = (0..11).map(|i| {
                let (mut sum, mut hash, mut count) = (0.0f32, 7u32, 0u32);
                for j in start + i..end {
                    sum = sum * 0.5 + Host::read(&from, j);
                    count += u32::from(Host::read(&bytes, j) > 100);
                }
                for j in low..end as i32 {
                    hash = hash.wrapping_mul(31).wrapping_add(Host::read(&bytes, (j - low) as u32) as u32);
                }
                Float2::new(sum, ((hash ^ count) & 0xffff) as f32)
            });
            for (found, expected) in to.read().into_iter().zip(expected) {
                let ([a, x], [b, y]) = (found.0, expected.0);
                assert!((a - b).abs() <= b.abs() * 1e-5 && x == y, "{start} {end} {low}: {found:?} {expected:?}");
            }
        }
    });
}

/// An index that stays the same beside one that moves.
#[kernel]
fn beside(a: &[u32], b: &[u32], to: &mut [u32], count: u32, step: u32) {
    let i = Global::id().x;
    let mut sum = 0u32;
    for j in 0..count {
        sum += a[i * 8] * b[j] + a[i] * b[j * step];
    }
    to[i] = sum;
}

#[test]
fn fixed_indices_and_moving_ones_go_together() {
    Devices::each(|device| {
        let (a, b) = (Host::numbers(512), Host::numbers(64));
        let (first, second) = (Walled::new(device, &a), Walled::new(device, &b));
        for (count, step) in [(20, 3), (20, 4), (100, 1)] {
            let to = Walled::new(device, &[7u32; 70]);
            device.run(beside(&first, &second, &to, count, step), 70).unwrap();
            let expected = (0..70).map(|i| {
                (0..count).fold(0u32, |sum, j| {
                    let one = Host::read(&a, i * 8).wrapping_mul(Host::read(&b, j));
                    let other = Host::read(&a, i).wrapping_mul(Host::read(&b, j * step));
                    sum.wrapping_add(one).wrapping_add(other)
                })
            });
            assert_eq!(to.read(), expected.collect::<Vec<_>>(), "{count} {step}");
        }
    });
}

#[kernel(workgroup = 64)]
fn sums_of_lanes(from: &[u32], to: &mut [u32], count: u32) {
    let i = Global::id().x;
    let mut sum = 0u32;
    for j in 0..count {
        sum += Subgroup::add(from[i * count + j]);
    }
    to[i] = sum;
}

/// Some lanes read beyond the end, and still have to add up together with the others.
#[test]
fn lanes_stay_together_where_some_are_outside() {
    Devices::each(|device| {
        let (lanes, count, known) = (device.info().subgroup_size, 40, 53);
        let from = Walled::new(device, &vec![1u32; (count * known) as usize]);
        let to = Walled::new(device, &[7u32; 64]);
        device.run(sums_of_lanes(&from, &to, count), 64).unwrap();
        let expected = (0..64).map(|i| {
            let first = i / lanes * lanes;
            (first..first + lanes).filter(|lane| *lane < known).count() as u32 * count
        });
        assert_eq!(to.read(), expected.collect::<Vec<_>>());
    });
}

#[kernel]
fn byte_ranges(start: &[u32], end: &[u32], values: &[u8], out: &mut [u8]) {
    let lane = Global::id().x;
    let byte = values[lane];
    if lane % 3 != 1 {
        for i in start[lane]..end[lane] {
            out[i] = byte;
        }
    }
}

#[test]
fn byte_ranges_respect_masks_and_bounds() {
    Devices::each(|device| {
        let start = [0u32, 2, 4, 9, 10, 11, 21, 23, 27, 32, 38, 40, 55];
        let end = [2u32, 4, 4, 6, 11, 20, 22, 27, 30, 37, 40, 50, 60];
        let bytes = [0u8, 1, 2, 3, 4, 5, 6, 7, 128, 200, 10, 255, 12];
        let mut expected = [101u8; 50];
        let out = device.buffer_from(&expected).unwrap();
        let kernel = byte_ranges(
            &device.buffer_from(&start).unwrap(),
            &device.buffer_from(&end).unwrap(),
            &device.buffer_from(&bytes).unwrap(),
            &out.slice(3..46),
        );
        device.run(kernel, start.len() as u32).unwrap();
        for (lane, byte) in bytes.into_iter().enumerate() {
            if lane % 3 != 1 {
                for i in start[lane]..end[lane].min(43) {
                    expected[3 + i as usize] = byte;
                }
            }
        }
        assert_eq!(out.read().unwrap(), expected);
    });
}
