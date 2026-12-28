//! Indices at and beyond the ends of buffers, in loops of every kind: engines may go
//! through most of a loop without a question, and have to find where that ends.
//!
//! What is expected follows from the documentation: reading outside of a buffer gives zero,
//! writing there does nothing, and integers wrap.

mod common;

use common::Devices;
use mibri::prelude::*;
use std::ops::Deref;

/// Buffers and dispatches of all these lengths, around the sizes of rows and workgroups.
const LENGTHS: [u32; 12] = [1, 2, 7, 8, 9, 31, 63, 64, 65, 100, 129, 300];

struct Host;

impl Host {
    fn read<T: Copy + Default>(values: &[T], index: u32) -> T {
        values.get(index as usize).copied().unwrap_or_default()
    }

    fn write<T>(values: &mut [T], index: u32, value: T) {
        if let Some(place) = values.get_mut(index as usize) {
            *place = value;
        }
    }

    fn numbers(count: u32) -> Vec<u32> {
        (1..=count).map(|i| i.wrapping_mul(2654435761) | 1).collect()
    }

    fn bytes(count: u32) -> Vec<u8> {
        Self::numbers(count).into_iter().map(|n| (n >> 11) as u8).collect()
    }
}

/// A buffer with other numbers right before and after it, which show when somebody reads them,
/// and that nobody may change.
struct Walled<T> {
    whole: Buffer<T>,
    inside: Buffer<T>,
}

/// Elements of a wall.
const WALL: usize = 64;

impl<T: Element> Walled<T> {
    /// Of every byte in the wall.
    const BYTE: u8 = 0x5a;

    fn new(device: &Device, values: &[T]) -> Self {
        // SAFETY: elements of buffers may be any bytes.
        let wall = [const { unsafe { std::mem::transmute_copy::<[u8; 64], T>(&[Self::BYTE; 64]) } }; WALL];
        let whole = device.buffer_from(&[&wall, values, &wall].concat()).unwrap();
        let inside = whole.slice(WALL..WALL + values.len());
        Self { whole, inside }
    }

    fn read(&self) -> Vec<T> {
        let mut values = self.whole.read().unwrap();
        let end = values.split_off(values.len() - WALL);
        let inside = values.split_off(WALL);
        for wall in [values, end] {
            // SAFETY: elements of buffers have no padding.
            let bytes = unsafe { std::slice::from_raw_parts(wall.as_ptr().cast::<u8>(), size_of_val(&wall[..])) };
            assert!(bytes.iter().all(|byte| *byte == Self::BYTE), "something was written outside of a buffer");
        }
        inside
    }
}

impl<T> Deref for Walled<T> {
    type Target = Buffer<T>;

    fn deref(&self) -> &Buffer<T> {
        &self.inside
    }
}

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

/// Every place where an invocation can ask who it is, in workgroups with several rows.
#[kernel(workgroup = [6, 4, 2])]
fn places(to: &mut [u32], width: u32, height: u32) {
    let (id, local, group) = (Global::id(), Local::id(), Group::id());
    let mut value = 0u32;
    if id.x == 3 {
        return;
    }
    for i in 0..local.x + 1 {
        value += i;
    }
    value = value * 8 + local.y;
    value = value * 8 + local.z;
    value = value * 64 + Local::index();
    value = value * 8 + group.x;
    value = value * 8 + group.y + group.z;
    to[(id.z * height + id.y) * width + id.x] = value;
}

#[test]
fn invocations_know_their_places_in_rows() {
    Devices::each(|device| {
        for [width, height, depth] in [[1, 1, 1], [6, 4, 2], [13, 9, 3], [47, 5, 4]] {
            let to = Walled::new(device, &vec![u32::default(); (width * height * depth) as usize]);
            device.run(places(&to, width, height), [width, height, depth]).unwrap();
            let expected = (0..width * height * depth).map(|i| {
                let (x, y, z) = (i % width, i / width % height, i / width / height);
                if x == 3 {
                    return 0;
                }
                let index = x % 6 + y % 4 * 6 + z % 2 * 24;
                let parts = [y % 4, z % 2].into_iter().fold((0..=x % 6).sum::<u32>(), |sum, part| sum * 8 + part);
                ((parts * 64 + index) * 8 + x / 6) * 8 + y / 4 + z / 2
            });
            assert_eq!(to.read(), expected.collect::<Vec<_>>(), "{width} {height} {depth}");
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

/// Variables start at zero in every invocation, however many one run goes through.
#[kernel]
fn fresh(from: &[u32], to: &mut [u32]) {
    let i = Global::id().x;
    let sum: u32;
    let mut parts = [0u32; 4];
    if from[i] % 3 == 0 {
        sum = from[i];
        parts[i % 4] = 1;
    }
    let mut j = 0u32;
    while j < i % 5 {
        sum += j;
        j += 1;
    }
    to[i] = sum * 2 + parts[0] + parts[1] + parts[2] + parts[3];
}

#[test]
fn variables_start_at_zero_in_every_invocation() {
    Devices::each(|device| {
        for length in LENGTHS {
            let from: Vec<u32> = (0..length).map(|i| i * 7 % 31).collect();
            let to = Walled::new(device, &vec![u32::default(); from.len()]);
            device.run(fresh(&Walled::new(device, &from), &to), length).unwrap();
            let expected = (0..length).zip(&from).map(|(i, n)| {
                let is_third = n % 3 == 0;
                (if is_third { *n } else { 0 } + (0..i % 5).sum::<u32>()) * 2 + u32::from(is_third)
            });
            assert_eq!(to.read(), expected.collect::<Vec<_>>(), "{length}");
        }
    });
}

/// Workgroups that are too small for the lanes of a device.
#[kernel(workgroup = size)]
fn small_groups(to: &mut [UInt4], sum: &mut [u32], width: u32, height: u32, #[constant] size: [u32; 3]) {
    let (id, local, group, count) = (Global::id(), Local::id(), Group::id(), Group::count());
    let place = (id.z * height + id.y) * width + id.x;
    let groups = (group.z * count.y + group.y) * count.x + group.x;
    let asked = Global::size();
    if id.x < width && id.y < height {
        to[place] = uint4(
            groups * 100 + Local::index(),
            local.x | local.y << 8 | local.z << 16,
            asked.x + asked.y * 1000,
            count.x + count.y * 100 + count.z * 10000,
        );
    }
    sum[0].atomic_add(1);
}

#[test]
fn small_workgroups_keep_their_places() {
    Devices::each(|device| {
        for size in [[1, 1, 1], [2, 1, 1], [3, 2, 1], [1, 5, 2], [4, 4, 1], [1, 1, 31]] {
            for grid in [[1, 1, 1], [65, 1, 1], [130, 3, 1], [1, 40, 2], [7, 5, 9]] {
                let [width, height, depth] = grid;
                let all = (width * height * depth) as usize;
                let groups: [u32; 3] = std::array::from_fn(|axis| u32::div_ceil(grid[axis], size[axis]));
                let expected: Vec<_> = (0..all as u32)
                    .map(|i| {
                        let id = [i % width, i / width % height, i / width / height];
                        let group: [u32; 3] = std::array::from_fn(|axis| id[axis] / size[axis]);
                        let local: [u32; 3] = std::array::from_fn(|axis| id[axis] % size[axis]);
                        let number = (group[2] * groups[1] + group[1]) * groups[0] + group[0];
                        let index = (local[2] * size[1] + local[1]) * size[0] + local[0];
                        UInt4::new(
                            number * 100 + index,
                            local[0] | local[1] << 8 | local[2] << 16,
                            width + height * 1000,
                            groups[0] + groups[1] * 100 + groups[2] * 10000,
                        )
                    })
                    .collect();
                let (to, sum) = (Walled::new(device, &vec![UInt4::default(); all]), Walled::new(device, &[0u32]));
                device.run(small_groups(&to, &sum, width, height, size), grid).unwrap();
                assert_eq!(to.read(), expected, "{size:?} {grid:?}");
                // Each of them ran once.
                assert_eq!(sum.read(), [all as u32], "{size:?} {grid:?}");
            }
        }
    });
}

#[kernel(workgroup = 1)]
fn count_up(to: &mut [u32]) {
    let i = Group::id().x;
    to[i] += i * 2 + Group::count().x;
}

#[test]
fn small_workgroups_run_as_often_as_memory_says() {
    Devices::each(|device| {
        let to = Walled::new(device, &[1u32; 200]);
        let counts = Walled::new(device, &[150u32, 1, 1]);
        device.run(count_up(&to), Dispatch::Indirect(counts.clone())).unwrap();
        device.run(count_up(&to), Dispatch::Groups([90, 1, 1])).unwrap();
        let expected = (0..200).map(|i| {
            let (indirect, direct) = (if i < 150 { i * 2 + 150 } else { 0 }, if i < 90 { i * 2 + 90 } else { 0 });
            1 + indirect + direct
        });
        assert_eq!(to.read(), expected.collect::<Vec<_>>());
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
