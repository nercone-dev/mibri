//! Indices that are made of the number of the invocation.

use super::*;

#[kernel]
fn move_by(from: &[u32], to: &mut [u32], #[constant] step: u32, #[constant] offset: u32) {
    let i = Global::id().x;
    to[i] = from[i * step + offset] + 1;
}

/// The same with numbers that nobody knows before the kernel runs.
#[kernel]
fn move_by_any(from: &[u32], to: &mut [u32], step: u32, offset: u32, to_offset: u32) {
    let i = Global::id().x;
    to[i + to_offset] = from[i * step + offset] + 1;
}

#[test]
fn lines_of_indices_end_where_buffers_do() {
    let steps = [0, 1, 2, 3, 4, 7, u32::MAX, u32::MAX - 1, 1 << 30, 1 << 31];
    let offsets = [0, 1, 5, 60, u32::MAX, u32::MAX - 9, 1 << 31];
    Devices::each(|device| {
        for (at, &length) in LENGTHS.iter().enumerate() {
            let from = Host::numbers(length);
            let buffer = Walled::new(device, &from);
            for step in steps {
                for (other, offset) in offsets.into_iter().enumerate() {
                    // (Each constant is another kernel: some for each length are enough.)
                    let is_constant = (at + other).is_multiple_of(LENGTHS.len());
                    for count in [length, 70] {
                        let old = vec![7u32; count as usize];
                        let to = Walled::new(device, &old);
                        let read =
                            |i: u32| Host::read(&from, i.wrapping_mul(step).wrapping_add(offset)).wrapping_add(1);
                        if is_constant {
                            device.run(move_by(&buffer, &to, step, offset), count).unwrap();
                            let expected: Vec<_> = (0..count).map(read).collect();
                            assert_eq!(to.read(), expected, "{length} {step} {offset} {count}");
                        }
                        let to = Walled::new(device, &old);
                        device.run(move_by_any(&buffer, &to, step, offset, offset), count).unwrap();
                        let mut expected = old.clone();
                        (0..count).for_each(|i| Host::write(&mut expected, i.wrapping_add(offset), read(i)));
                        assert_eq!(to.read(), expected, "any {length} {step} {offset} {count}");
                    }
                }
            }
        }
    });
}

#[kernel]
fn read_backwards(from: &[u32], to: &mut [u32], last: u32, #[constant] step: u32) {
    let i = Global::id().x;
    to[i] = from[last - i * step];
}

#[kernel]
fn write_backwards(to: &mut [u32], last: u32) {
    let i = Global::id().x;
    to[last - i] = i + 1;
}

#[test]
fn indices_go_down_to_zero_and_not_below() {
    Devices::each(|device| {
        for length in LENGTHS {
            for last in [0, 1, length - 1, length, length + 13] {
                let count = length + 20;
                let from = Host::numbers(length);
                let buffer = Walled::new(device, &from);
                for step in 1..4 {
                    let to = Walled::new(device, &vec![7u32; count as usize]);
                    device.run(read_backwards(&buffer, &to, last, step), count).unwrap();
                    let expected = (0..count).map(|i| Host::read(&from, last.wrapping_sub(i * step)));
                    assert_eq!(to.read(), expected.collect::<Vec<_>>(), "{length} {last} {step}");
                }
                let to = Walled::new(device, &vec![7u32; length as usize]);
                device.run(write_backwards(&to, last), count).unwrap();
                let mut expected = vec![7; length as usize];
                (0..count).for_each(|i| Host::write(&mut expected, last.wrapping_sub(i), i + 1));
                assert_eq!(to.read(), expected, "{length} {last}");
            }
        }
    });
}

/// What filters for pictures do at the edges, in several ways.
#[kernel]
fn neighbours(from: &[u32], to: &mut [u32], width: u32) {
    let id = Global::id();
    let (row, x) = (id.y * width, id.x);
    let clamped = from[row + (x + 3).max(2).min(width + 1) - 2];
    let signed = from[row + (x as i32 - 2).clamp(0, width as i32 - 1) as u32];
    let before = if x > 0 { from[row + x - 1] } else { 5u32 };
    let after = if x + 1 < width { from[row + x + 1] } else { 9u32 };
    let chosen = from[row + if x >= 4 { x - 4 } else { 0 }];
    let mut edge = 0u32;
    if x == 0 || x == width - 1 || id.y == 0 {
        edge = from[row + x];
    }
    to[row + x] = clamped + signed * 3 + before * 5 + after * 7 + chosen * 11 + edge * 13;
}

#[test]
fn edges_of_pictures_are_different() {
    Devices::each(|device| {
        for width in LENGTHS {
            let height = 3;
            let from = Host::numbers(width * height);
            let to = Walled::new(device, &vec![u32::default(); from.len()]);
            device.run(neighbours(&Walled::new(device, &from), &to, width), [width, height]).unwrap();
            let expected = (0..width * height).map(|i| {
                let (row, x) = (i / width * width, i % width);
                let at = |x: u32| from[(row + x) as usize];
                let parts = [
                    (at((x + 1).min(width - 1)), 1),
                    (at(x.saturating_sub(2)), 3),
                    (if x > 0 { at(x - 1) } else { 5 }, 5),
                    (if x + 1 < width { at(x + 1) } else { 9 }, 7),
                    (at(x.saturating_sub(4)), 11),
                    (if x == 0 || x == width - 1 || row == 0 { at(x) } else { 0 }, 13),
                ];
                parts.into_iter().fold(0u32, |sum, (value, by)| sum.wrapping_add(value.wrapping_mul(by)))
            });
            assert_eq!(to.read(), expected.collect::<Vec<_>>(), "{width}");
        }
    });
}

/// Comparisons of a position from both sides, near the start and the end. Each is a kernel of its
/// own: several in one would hide each other's mistakes.
macro_rules! comparisons {
    ($($name:ident |$x:ident, $signed:ident, $end:ident| $condition:expr;)*) => {
        $(
            #[allow(unused_variables)]
            #[kernel]
            fn $name(from: &[u32], to: &mut [u32], $end: u32) {
                let $x = Global::id().x;
                let $signed = $x as i32 - 3;
                if $condition {
                    to[$x] = from[$x] * 3;
                } else {
                    to[$x] = from[$x + 1] * 5;
                }
            }
        )*

        #[test]
        fn comparisons_divide_a_row_where_they_change() {
            Devices::each(|device| {
                for length in [3, 4, 9, 70] {
                    for end in [0, 3, length - 1, length, 1 << 31] {
                        let from = Host::numbers(length);
                        let buffer = Walled::new(device, &from);
                        $(
                            let to = Walled::new(device, &vec![0u32; length as usize]);
                            device.run($name(&buffer, &to, end), length).unwrap();
                            let expected = (0..length).map(|$x| {
                                #[allow(unused_variables)]
                                let ($signed, $end) = ($x as i32 - 3, end);
                                let (index, by) = if $condition { ($x, 3) } else { ($x + 1, 5) };
                                Host::read(&from, index).wrapping_mul(by)
                            });
                            assert_eq!(to.read(), expected.collect::<Vec<_>>(), "{} {length} {end}", stringify!($name));
                        )*
                    }
                }
            });
        }
    };
}

comparisons! {
    below |x, signed, end| x < 3;
    up_to |x, signed, end| x <= 3;
    above |x, signed, end| x > 3;
    from_on |x, signed, end| x >= 3;
    at |x, signed, end| x == 3;
    not_at |x, signed, end| x != 3;
    less_than_it |x, signed, end| 3 < x;
    at_least_it |x, signed, end| 3 >= x;
    below_end |x, signed, end| x < end;
    up_to_end |x, signed, end| x <= end;
    above_end |x, signed, end| x > end;
    end_from_on |x, signed, end| end >= x;
    at_end |x, signed, end| x == end;
    not_at_end |x, signed, end| end != x;
    below_zero |x, signed, end| signed <= -1;
    both |x, signed, end| signed >= 0 && signed < end as i32;
    either |x, signed, end| x == 0 || x >= end;
    neither |x, signed, end| !(x < 2 || x > end);
}

/// Pixels that share a colour with their neighbours, and numbers of less than a byte.
#[kernel]
fn shared(from: &[u8], to: &mut [u32], first: u32) {
    let x = Global::id().x;
    let pair = from[x / 2 * 2 + first] as u32 | (from[(x >> 1) * 2 + 1 + first] as u32) << 8;
    let nibble = (from[x / 2] as u32 >> ((x & 1) * 4)) & 15;
    let two_bits = (from[x / 4] as u32 >> (x % 4 * 2)) & 3;
    let bit = (from[x / 8] as u32 >> (x % 8)) & 1;
    let odd = if x % 2 == 1 { from[x - 1] as u32 } else { from[x + 1] as u32 };
    to[x] = pair | nibble << 16 | two_bits << 20 | bit << 22 | odd << 24;
}

#[test]
fn neighbours_share_bytes() {
    Devices::each(|device| {
        for length in LENGTHS {
            for first in [0, 1, u32::MAX] {
                let from = Host::bytes(length);
                for count in [length, length + 9] {
                    let to = Walled::new(device, &vec![u32::default(); count as usize]);
                    device.run(shared(&Walled::new(device, &from), &to, first), count).unwrap();
                    let expected = (0..count).map(|x| {
                        let at = |i: u32| Host::read(&from, i) as u32;
                        let start = (x / 2 * 2).wrapping_add(first);
                        let odd = at(if x % 2 == 1 { x - 1 } else { x + 1 });
                        at(start)
                            | at(start.wrapping_add(1)) << 8
                            | ((at(x / 2) >> (x % 2 * 4)) & 15) << 16
                            | ((at(x / 4) >> (x % 4 * 2)) & 3) << 20
                            | ((at(x / 8) >> (x % 8)) & 1) << 22
                            | odd << 24
                    });
                    assert_eq!(to.read(), expected.collect::<Vec<_>>(), "{length} {first} {count}");
                }
            }
        }
    });
}

/// Fields of structures and parts of vectors, in both directions.
#[derive(Clone, Copy, Debug, PartialEq, KernelType)]
#[repr(C)]
struct Sample {
    place: Float3,
    weight: f32,
    count: u32,
    kind: u32,
}

#[kernel]
fn weigh(samples: &mut [Sample], colors: &[Float4], out: &mut [Float2], by: f32) {
    let i = Global::id().x;
    let color = colors[i];
    let sample = samples[i];
    samples[i].place = sample.place + color.xyz() * by;
    samples[i].count += sample.kind;
    out[i] = float2(sample.weight * color.w, color.x);
}

#[test]
fn structures_are_read_and_written_in_rows() {
    Devices::each(|device| {
        for length in LENGTHS {
            let samples: Vec<_> = (0..length)
                .map(|i| {
                    let x = i as f32;
                    Sample { place: Float3::new(x, x + 0.5, -x), weight: x * 0.25, count: i, kind: i % 5 }
                })
                .collect();
            let colors: Vec<_> = (0..length).map(|i| Float4::new(i as f32, 1.0, 2.0, 4.0)).collect();
            // The colors end before the samples do, and the results before both.
            let known = length.div_ceil(2) as usize;
            let buffer = Walled::new(device, &samples);
            let out = Walled::new(device, &vec![Float2::default(); length.div_ceil(3) as usize]);
            let some = Walled::new(device, &colors[..known]);
            device.run(weigh(&buffer, &some, &out, 2.0), length + 3).unwrap();
            let color = |i: usize| if i < known { colors[i].0 } else { [0.0; 4] };
            let expected: Vec<_> = samples
                .iter()
                .enumerate()
                .map(|(i, sample)| {
                    let [x, y, z, _] = color(i);
                    let [a, b, c] = sample.place.0;
                    let place = Float3::new(a + x * 2.0, b + y * 2.0, c + z * 2.0);
                    Sample { place, count: sample.count + sample.kind, ..*sample }
                })
                .collect();
            assert_eq!(buffer.read(), expected, "{length}");
            let expected: Vec<_> =
                (0..out.len()).map(|i| Float2::new(samples[i].weight * color(i)[3], color(i)[0])).collect();
            assert_eq!(out.read(), expected, "{length}");
        }
    });
}

/// An index that uses each of its values twice, as many hashes do, and one that is a long sum.
#[kernel]
fn long_indices(from: &[u32], to: &mut [u32], #[constant] rounds: u32) {
    let i = Global::id().x;
    let (mut hash, mut sum) = (5381u32, 0u32);
    #[unroll]
    for k in 0..rounds {
        hash = (hash << 5u32) + hash + (i + k);
        sum += i;
    }
    to[i] = from[hash % 64] + from[sum % 64];
}

#[test]
fn long_indices_take_no_time_and_no_stack() {
    Devices::each(|device| {
        let from = Host::numbers(64);
        let buffer = Walled::new(device, &from);
        for rounds in [40, 400] {
            let to = Walled::new(device, &[0u32; 64]);
            device.run(long_indices(&buffer, &to, rounds), 64).unwrap();
            let expected = (0..64).map(|i: u32| {
                let hash = (0..rounds).fold(5381u32, |hash, k| hash.wrapping_mul(33).wrapping_add(i + k));
                Host::read(&from, hash % 64).wrapping_add(Host::read(&from, i * rounds % 64))
            });
            assert_eq!(to.read(), expected.collect::<Vec<_>>(), "{rounds}");
        }
    });
}
