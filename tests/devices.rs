//! What every device promises (`.docs/engines.md`), on the device that is tested.

mod common;

use common::Devices;
use mibri::ir::{Axis, BinaryOp, Builder, Operation, Parameter, Scalar, Statement, Value};
use mibri::prelude::*;
use mibri::support::Support;
use mibri::{Engine, Engines, Error};

#[kernel]
fn add(values: &mut [u32], amount: u32) {
    let i = Grid::id().x;
    values[i] += amount;
}

/// Each invocation adds its number, and one, to its element. So a grid whose
/// invocations all ran once leaves 1, 2, 3 and so on.
#[kernel]
fn visit(visits: &mut [u32], count: &mut [u32]) {
    let (id, size) = (Grid::id(), Grid::size());
    let i = (id.z * size.y + id.y) * size.x + id.x;
    visits[i] += i + 1;
    count.atomic_add(0, 1);
}

fn every_position_is_visited_once(size: [u32; 3]) -> mibri::Result<()> {
    let device = Devices::tested();
    let invocations = size.iter().product::<u32>();
    let visits = device.buffer::<u32>(invocations as usize)?;
    let count = device.buffer::<u32>(1)?;
    device.run(visit(&visits, &count), size)?;
    assert_eq!(count.read()?, [invocations], "a grid of {size:?}");
    let wrong = visits.read()?.into_iter().zip(1..).position(|(visit, expected)| visit != expected);
    assert_eq!(wrong, None, "a grid of {size:?}");
    Ok(())
}

#[test]
fn grids_of_one_direction_run_every_position_once() -> mibri::Result<()> {
    // Around the sizes of the groups that GPUs start, and more than one dispatch
    // of Vulkan may take along x (64 times 65535).
    [1, 2, 31, 33, 63, 64, 65, 127, 129, 1023, 1025, 65_537, 1_000_003, 5_000_011].into_iter().try_for_each(|x| every_position_is_visited_once([x, 1, 1]))
}

#[test]
fn grids_of_two_directions_run_every_position_once() -> mibri::Result<()> {
    [[1031, 997], [1, 100_003], [100_003, 1], [3, 70_001], [70_001, 3], [33, 31]].into_iter().try_for_each(|[x, y]| every_position_is_visited_once([x, y, 1]))
}

#[test]
fn grids_of_three_directions_run_every_position_once() -> mibri::Result<()> {
    [[101, 103, 107], [1, 1, 100_003], [3, 1, 70_001], [1, 257, 259], [2, 3, 5], [1025, 3, 2], [65, 2, 2]]
        .into_iter()
        .try_for_each(every_position_is_visited_once)
}

/// Counts the invocations and adds up their positions, in a thousand places so
/// that they do not all wait for one.
#[kernel]
fn tally(counts: &mut [u32]) {
    let id = Grid::id();
    let place = ((id.x ^ id.y ^ id.z) & 1023) * 4;
    counts.atomic_add(place, 1);
    counts.atomic_add(place + 1, id.x);
    counts.atomic_add(place + 2, id.y);
    counts.atomic_add(place + 3, id.z);
}

/// The sum of the numbers below `n`.
fn triangle(n: u64) -> u64 {
    if n.is_multiple_of(2) { (n / 2).wrapping_mul(n.wrapping_sub(1)) } else { n.wrapping_mul((n - 1) / 2) }
}

fn positions_add_up(size: [u32; 3]) -> mibri::Result<()> {
    let device = Devices::tested();
    let counts = device.buffer::<u32>(4096)?;
    device.run(tally(&counts), size)?;
    let mut sums = [0u32; 4];
    for (place, count) in counts.read()?.into_iter().enumerate() {
        sums[place % 4] = sums[place % 4].wrapping_add(count);
    }
    let [x, y, z] = size.map(u64::from);
    let all = x.wrapping_mul(y).wrapping_mul(z);
    let expected = [all, triangle(x).wrapping_mul(y).wrapping_mul(z), triangle(y).wrapping_mul(x).wrapping_mul(z), triangle(z).wrapping_mul(x).wrapping_mul(y)];
    assert_eq!(sums, expected.map(|sum| sum as u32), "a grid of {size:?}");
    Ok(())
}

#[test]
fn large_grids_run_every_position() -> mibri::Result<()> {
    [[4_000_037, 1, 1], [2003, 1999, 1], [157, 163, 167]].into_iter().try_for_each(positions_add_up)
}

/// More invocations than 32 bits count, and more along one direction than a GPU
/// may take at once. This takes minutes on a processor.
#[test]
#[ignore = "billions of invocations"]
fn huge_grids_run_every_position() -> mibri::Result<()> {
    [[(1 << 30) + 7, 3, 1], [3, (1 << 30) + 7, 1], [1, 2, (1 << 31) + 5], [70_001, 70_001, 1], [u32::MAX, 1, 1]].into_iter().try_for_each(positions_add_up)
}

#[test]
fn grids_without_invocations_do_nothing() -> mibri::Result<()> {
    let device = Devices::tested();
    let values = device.buffer_from(&[7u32; 8])?;
    for size in [[0, 1, 1], [0, 0, 0], [5, 0, 3], [5, 3, 0], [0, 4, 4]] {
        device.run(add(&values, 1), size)?;
    }
    assert_eq!(values.read()?, [7; 8]);
    Ok(())
}

#[test]
fn more_invocations_than_elements_write_nothing_outside() -> mibri::Result<()> {
    let device = Devices::tested();
    let all = device.buffer_from(&[5u32; 64])?;
    device.run(add(&all.slice(8..24), 1), 1000)?;
    // A slice of a slice begins where both say.
    device.run(add(&all.slice(30..50).slice(4..7), 2), 1000)?;
    let expected = (0..64).map(|i| 5 + (8..24).contains(&i) as u32 + 2 * (34..37).contains(&i) as u32);
    assert_eq!(all.read()?, expected.collect::<Vec<u32>>());
    Ok(())
}

#[kernel]
fn every_type(small: Vector4<u8>, a: i8, b: u16, c: i16, wide: Vector2<u64>, d: u32, e: i32, g: i64, h: f32, out: &mut [u64]) {
    out[0] = small.x as u64 + ((small.w as u64) << 8);
    out[1] = a as i64 as u64;
    out[2] = b as u64;
    out[3] = c as i64 as u64;
    out[4] = d as u64;
    out[5] = e as i64 as u64;
    out[6] = wide.x ^ wide.y;
    out[7] = g as u64;
    out[8] = h.to_bits() as u64;
}

#[test]
fn values_of_every_type_arrive() -> mibri::Result<()> {
    let device = Devices::tested();
    let out = device.buffer::<u64>(9)?;
    let (small, wide) = (Vector4::new(200, 1, 2, 250), Vector2::new(u64::MAX - 5, 1 << 40));
    device.run(every_type(small, -100, 60_000, -30_000, wide, 4_000_000_000, -2_000_000_000, i64::MIN + 7, -1.5, &out), 1)?;
    let expected = [
        200 + (250 << 8),
        -100i64 as u64,
        60_000,
        -30_000i64 as u64,
        4_000_000_000,
        -2_000_000_000i64 as u64,
        (u64::MAX - 5) ^ (1 << 40),
        (i64::MIN + 7) as u64,
        (-1.5f32).to_bits() as u64,
    ];
    assert_eq!(out.read()?, expected);
    Ok(())
}

struct Sum;

/// A kernel that adds up the elements of as many buffers as it is given.
fn sum(inputs: &[Buffer<u32>], out: &Buffer<u32>) -> Invocation {
    let count = inputs.len();
    let invocation = Invocation::new::<Sum>().constant(&count);
    let invocation = inputs.iter().fold(invocation, |invocation, input| invocation.read(input));
    invocation.write(out).body(move || {
        let inputs: Vec<View<u32>> = (0..count).map(|_| Support::view()).collect();
        let out = Support::view_mut::<u32>();
        let i = Grid::id().x;
        let mut total = Support::lift(0u32);
        for input in inputs {
            total += input.get(i);
        }
        out.set(i, total);
    })
}

#[test]
fn a_kernel_takes_many_buffers() -> mibri::Result<()> {
    let device = Devices::tested();
    // (Every browser binds eight buffers.)
    let count = if device.info().backend == BackendKind::WebGPU { 7 } else { 15u32 };
    let inputs = (0..count).map(|number| device.buffer_from(&[1 << number, 3 << number, 5 << number]));
    let inputs = inputs.collect::<mibri::Result<Vec<_>>>()?;
    let out = device.buffer::<u32>(3)?;
    device.run(sum(&inputs, &out), 3)?;
    let all = (1 << count) - 1;
    assert_eq!(out.read()?, [all, 3 * all, 5 * all]);
    Ok(())
}

#[test]
fn the_same_buffer_can_be_several_arguments() -> mibri::Result<()> {
    let device = Devices::tested();
    let input = device.buffer_from(&[1u32, 2, 3, 4])?;
    let out = device.buffer::<u32>(2)?;
    device.run(sum(&[input.slice(..2), input.slice(2..), input.slice(1..3)], &out), 2)?;
    assert_eq!(out.read()?, [1 + 3 + 2, 2 + 4 + 3]);
    Ok(())
}

#[kernel]
fn lengths(bytes: &[u8], longs: &[u64], out: &mut [u32]) {
    let i = Grid::id().x;
    out[i] = if i == 0 { bytes.len() } else { longs.len() };
}

#[test]
fn slices_have_their_own_length() -> mibri::Result<()> {
    let device = Devices::tested();
    let (bytes, longs) = (device.buffer::<u8>(100)?, device.buffer::<u64>(100)?);
    let out = device.buffer::<u32>(2)?;
    device.run(lengths(&bytes.slice(3..10), &longs.slice(90..), &out), 2)?;
    assert_eq!(out.read()?, [7, 10]);
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Debug, KernelType)]
#[repr(C)]
struct Sample {
    time: u64,
    level: f32,
    channel: u16,
    flags: u8,
    kind: i8,
}

#[kernel]
fn shift(samples: &mut [Sample], bytes: &mut [u8], shorts: &mut [i16], by: u32) {
    let i = Grid::id().x;
    samples[i].time += by as u64 + i as u64;
    samples[i].level *= 2.0;
    samples[i].channel += 1;
    samples[i].flags ^= 0xff;
    samples[i].kind = -samples[i].kind;
    bytes[i] += 1;
    shorts[i] -= 1;
}

#[test]
fn slices_begin_at_their_first_element() -> mibri::Result<()> {
    let device = Devices::tested();
    let sample = |i: u32| Sample { time: i as u64 * 1000, level: i as f32, channel: i as u16, flags: i as u8, kind: i as i8 - 20 };
    let before: Vec<Sample> = (0..40).map(sample).collect();
    let samples = device.buffer_from(&before)?;
    let bytes = device.buffer_from(&[10u8; 40])?;
    let shorts = device.buffer_from(&[-10i16; 40])?;
    // Odd numbers of elements and of bytes before the slices.
    device.run(shift(&samples.slice(13..20), &bytes.slice(5..12), &shorts.slice(3..10), 7), 7)?;

    let moved = |i: usize, sample: Sample| Sample {
        time: sample.time + 7 + (i as u64 - 13),
        level: sample.level * 2.0,
        channel: sample.channel + 1,
        flags: sample.flags ^ 0xff,
        kind: -sample.kind,
    };
    let after = before.iter().enumerate().map(|(i, sample)| if (13..20).contains(&i) { moved(i, *sample) } else { *sample });
    assert_eq!(samples.read()?, after.collect::<Vec<_>>());
    assert_eq!(samples.slice(13..15).read()?, [moved(13, before[13]), moved(14, before[14])]);
    assert_eq!(bytes.read()?, (0..40).map(|i| if (5..12).contains(&i) { 11 } else { 10 }).collect::<Vec<u8>>());
    assert_eq!(shorts.read()?, (0..40).map(|i| if (3..10).contains(&i) { -11 } else { -10 }).collect::<Vec<i16>>());

    // A slice is written and read where it lies.
    samples.slice(38..).write(&[sample(1), sample(2)])?;
    assert_eq!(samples.read()?[37..], [before[37], sample(1), sample(2)]);
    Ok(())
}

#[kernel]
fn number(out: &mut [u64]) {
    let i = Grid::id().x;
    out[i] = i as u64 * 3;
}

#[test]
fn memory_is_zero_at_first() -> mibri::Result<()> {
    let device = Devices::tested();
    // Memory that was used and freed may be given out again.
    for round in 0..4 {
        let used = device.buffer::<u64>(1 << 16)?;
        device.run(number(&used), 1 << 16)?;
        assert_eq!(used.read()?[(1 << 16) - 1], ((1 << 16) - 1) * 3, "round {round}");
        drop(used);
        let fresh = device.buffer::<u64>(1 << 16)?;
        assert!(fresh.read()?.iter().all(|element| *element == 0), "round {round}");
    }
    Ok(())
}

#[test]
fn big_buffers_are_reached_everywhere() -> mibri::Result<()> {
    let device = Devices::tested();
    // 512 MiB.
    let length = 1usize << 26;
    let out = device.buffer::<u64>(length)?;
    device.run(number(&out), length as u32)?;
    for start in [0, 12_345, length / 2 - 1, length - 4] {
        let expected: Vec<u64> = (start as u64..start as u64 + 4).map(|i| i * 3).collect();
        assert_eq!(out.slice(start..start + 4).read()?, expected, "from {start}");
    }
    Ok(())
}

/// The host writes and reads memory in pieces: 256 MiB go through all of them.
#[test]
fn big_buffers_hold_what_the_host_writes() -> mibri::Result<()> {
    let device = Devices::tested();
    let length = 1usize << 26;
    let values = device.buffer_from(&(0..length as u32).map(|i| i.wrapping_mul(40_503) ^ 7).collect::<Vec<_>>())?;
    device.run(add(&values, 1), length as u32)?;
    let wrong = values.read()?.into_iter().zip(0u32..).position(|(value, i)| value != (i.wrapping_mul(40_503) ^ 7) + 1);
    assert_eq!(wrong, None);
    Ok(())
}

#[kernel]
fn fill(out: &mut [u32], factor: u32) {
    let i = Grid::id().x;
    out[i] = i * factor ^ factor;
}

#[test]
fn thousands_of_small_buffers_are_zero_and_apart() -> mibri::Result<()> {
    let device = Devices::tested();
    let length = |number: usize| 1 + number * 7 % 61;
    let mut buffers = Vec::new();
    for number in 0..6000 {
        let buffer = device.buffer::<u32>(length(number))?;
        device.run(fill(&buffer.slice(1..), number as u32 + 1), length(number) as u32)?;
        buffers.push(buffer);
    }
    for (number, buffer) in buffers.iter().enumerate() {
        let factor = number as u32 + 1;
        // The first element is what the device gave: zero.
        let filled = (0..length(number) as u32 - 1).map(|i| i.wrapping_mul(factor) ^ factor);
        assert_eq!(buffer.read()?, [0].into_iter().chain(filled).collect::<Vec<u32>>(), "buffer {number}");
    }
    // Memory that is used again is zero again.
    for number in 0..6000 {
        buffers.pop();
        let buffer = device.buffer::<u8>(1 + number % 300)?;
        if number % 8 == 0 {
            assert!(buffer.read()?.iter().all(|byte| *byte == 0), "new buffer {number}");
        }
    }
    Ok(())
}

/// An element whose bytes begin beyond 4 GiB, which an index of 32 bits times the
/// size of an element does not reach.
#[test]
#[ignore = "5 GiB of memory"]
fn buffers_of_more_than_4_gib_are_reached_everywhere() -> mibri::Result<()> {
    let device = Devices::tested();
    let length = (5usize << 30) / 8;
    let out = device.buffer::<u64>(length)?;
    // Only the end: a slice that begins beyond 4 GiB, and elements beyond 4 GiB
    // of a slice that does not.
    device.run(number(&out.slice(length - 1000..)), 1000)?;
    assert_eq!(out.slice(length - 3..).read()?, [997 * 3, 998 * 3, 999 * 3]);
    assert_eq!(out.slice(length - 1001..length - 999).read()?, [0, 0]);
    device.run(number(&out), length as u32)?;
    for start in [0, (1 << 29) - 2, length - 4] {
        let expected: Vec<u64> = (start as u64..start as u64 + 4).map(|i| i * 3).collect();
        assert_eq!(out.slice(start..start + 4).read()?, expected, "from {start}");
    }
    Ok(())
}

#[test]
fn many_small_runs_happen_in_their_order() -> mibri::Result<()> {
    let device = Devices::tested();
    let values = device.buffer_from(&[0u32; 16])?;
    // Not commutative with the additions: the order shows.
    for round in 0..3000u32 {
        device.run(add(&values, round), 16)?;
        if round % 7 == 0 {
            device.run(halve(&values), 16)?;
        }
    }
    let mut expected = 0u32;
    for round in 0..3000u32 {
        expected += round;
        if round % 7 == 0 {
            expected /= 2;
        }
    }
    assert_eq!(values.read()?, [expected; 16]);
    device.wait()?;
    Ok(())
}

#[kernel]
fn halve(values: &mut [u32]) {
    let i = Grid::id().x;
    values[i] /= 2;
}

#[test]
fn reads_and_writes_come_between_runs() -> mibri::Result<()> {
    let device = Devices::tested();
    let values = device.buffer::<u32>(1000)?;
    let mut expected = vec![0u32; 1000];
    for round in 0..200u32 {
        device.run(add(&values, round), 1000)?;
        expected.iter_mut().for_each(|value| *value += round);
        match round % 4 {
            0 => assert_eq!(values.read()?, expected, "round {round}"),
            1 => {
                expected[10..20].fill(round);
                values.slice(10..20).write(&[round; 10])?;
            }
            2 => {
                // A write and a run without a read between them.
                expected.fill(1);
                values.write(&expected)?;
            }
            _ => {}
        }
    }
    device.wait()?;
    assert_eq!(values.read()?, expected);
    Ok(())
}

#[kernel]
fn copy_scaled(from: &[u32], to: &mut [u32], factor: u32) {
    let i = Grid::id().x;
    to[i] = from[i] * factor;
}

#[test]
fn work_keeps_the_buffers_that_it_uses() -> mibri::Result<()> {
    let device = Devices::tested();
    let length = 1 << 18;
    let out = device.buffer::<u32>(length)?;
    for round in 1..=50u32 {
        let input = device.buffer_from(&vec![round; length])?;
        let middle = device.buffer::<u32>(length)?;
        device.run(copy_scaled(&input, &middle, 2), length as u32)?;
        device.run(copy_scaled(&middle, &out, 3), length as u32)?;
        // Gone before the work is over, and maybe before it began.
        drop((input, middle));
    }
    assert!(out.read()?.iter().all(|value| *value == 50 * 6));
    Ok(())
}

#[test]
fn a_buffer_can_be_dropped_while_work_is_under_way() -> mibri::Result<()> {
    let device = Devices::tested();
    for _ in 0..20 {
        let values = device.buffer::<u32>(1 << 20)?;
        device.run(add(&values, 1), 1 << 20)?;
    }
    device.wait()
}

/// Fills an array and adds it up from its end.
#[kernel]
fn table(out: &mut [u32]) {
    let i = Grid::id().x;
    let mut multiples = [0u32; 4096];
    for n in 0..4096u32 {
        multiples[n] = n * (i + 1);
    }
    let mut sum = 0u32;
    for n in 0..4096u32 {
        sum += multiples[4095 - n];
    }
    out[i] = sum;
}

#[test]
fn every_invocation_has_arrays_of_its_own() -> mibri::Result<()> {
    let device = Devices::tested();
    let out = device.buffer::<u32>(3000)?;
    let outcome = device.run(table(&out), 3000);
    if device.info().backend == BackendKind::WebGPU {
        // The array has 16 KiB, and WebGPU promises room for 8.
        assert!(matches!(outcome, Err(Error::Invalid(_))), "{outcome:?}");
        return Ok(());
    }
    outcome?;
    let expected: Vec<u32> = (1..=3000u32).map(|i| i.wrapping_mul(4095 * 4096 / 2)).collect();
    assert_eq!(out.read()?, expected);
    Ok(())
}

#[kernel]
fn contend(counters: &mut [u32], signed: &mut [i32]) {
    let i = Grid::id().x;
    counters.atomic_add(0, 1);
    counters.atomic_max(1, i);
    counters.atomic_min(2, i + 5);
    counters.atomic_xor(3, i);
    counters.atomic_or(4, 1 << (i % 32));
    counters.atomic_and(5, !(1 << (i % 8)));
    signed.atomic_min(0, 100 - i as i32);
    signed.atomic_max(1, i as i32 - 100);
    signed.atomic_add(2, -1);
    // One invocation alone finds the zero and puts its number there.
    counters.compare_exchange(6, 0, i + 1);
    counters.atomic_add(7, counters.atomic_exchange(8, i));
}

/// What is made of exchanges, which an invocation tries again when another one
/// was faster: sums and extremes of floats, and changes of any kind.
#[kernel]
fn contend_with_exchanges(floats: &mut [f32], counters: &mut [u32]) {
    let i = Grid::id().x;
    floats.atomic_add(0, 1.0);
    floats.atomic_max(1, i as f32);
    floats.atomic_add(2, (i % 3) as f32);
    counters.atomic_update(0, |old| old * 3 + 1);
}

#[kernel]
fn contend_wide(longs: &mut [u64], signed: &mut [i64]) {
    let i = Grid::id().x as u64;
    longs.atomic_add(0, i << 20);
    longs.atomic_max(1, i << 33);
    longs.atomic_xor(2, i << 31);
    signed.atomic_min(0, 5 - (i as i64) * 4_000_000_000);
    signed.atomic_add(1, -(i as i64));
}

#[test]
fn atomic_operations_hold_under_contention() -> mibri::Result<()> {
    let device = Devices::tested();
    let invocations = 1 << 20;
    let counters = device.buffer_from(&[0u32, 0, u32::MAX, 0, 0, u32::MAX, 0, 0, 0])?;
    let signed = device.buffer_from(&[i32::MAX, i32::MIN, 0])?;
    device.run(contend(&counters, &signed), invocations)?;
    let counted = counters.read()?;
    assert_eq!(counted[..6], [invocations, invocations - 1, 5, (0..invocations).fold(0, |all, i| all ^ i), u32::MAX, u32::MAX << 8]);
    assert!((1..=invocations).contains(&counted[6]), "one invocation won: {}", counted[6]);
    // Every number was put there once and taken out once, but for the last.
    let all = (0..invocations).fold(0u32, |all, i| all.wrapping_add(i));
    assert_eq!(counted[7].wrapping_add(counted[8]), all);
    assert_eq!(signed.read()?, [100 - (invocations as i32 - 1), invocations as i32 - 101, -(invocations as i32)]);

    if device.info().atomic64 {
        let longs = device.buffer::<u64>(3)?;
        let signed = device.buffer_from(&[i64::MAX, 0])?;
        device.run(contend_wide(&longs, &signed), invocations)?;
        let (count, sum) = (invocations as u64, (0..invocations as u64).sum::<u64>());
        assert_eq!(longs.read()?, [sum << 20, (count - 1) << 33, (0..count).fold(0, |all, i| all ^ i << 31)]);
        assert_eq!(signed.read()?, [5 - (count as i64 - 1) * 4_000_000_000, -(sum as i64)]);
    }
    Ok(())
}

/// Few invocations: where all of them meet in one element, every exchange that
/// succeeds lets all others try again. A GPU, which runs thousands at once, would
/// take longer for a million of them than its driver gives one piece of work.
#[test]
fn exchanges_hold_under_contention() -> mibri::Result<()> {
    let device = Devices::tested();
    let invocations = 20_000u32;
    let floats = device.buffer_from(&[0.0f32, -1.0, 0.0])?;
    let counters = device.buffer::<u32>(1)?;
    device.run(contend_with_exchanges(&floats, &counters), invocations)?;
    let thirds = (0..invocations).map(|i| i % 3).sum::<u32>();
    assert_eq!(floats.read()?, [invocations as f32, (invocations - 1) as f32, thirds as f32]);
    assert_eq!(counters.read()?, [(0..invocations).fold(0u32, |value, _| value.wrapping_mul(3).wrapping_add(1))]);
    Ok(())
}

#[test]
#[cfg_attr(target_family = "wasm", ignore = "WebAssembly starts no threads")]
fn threads_share_a_device() -> mibri::Result<()> {
    let device = Devices::tested();
    let shared = device.buffer::<u32>(4)?;
    let threads = 8;
    let rounds = 300u32;
    std::thread::scope(|scope| {
        let workers = (0..threads).map(|thread| {
            let (device, shared) = (&device, &shared);
            scope.spawn(move || -> mibri::Result<()> {
                let own = device.buffer::<u32>(64)?;
                for round in 0..rounds {
                    device.run(add(&own, thread + 1), 64)?;
                    device.run(count_up(shared), 256)?;
                    if round % 50 == 0 {
                        assert_eq!(own.read()?, [(round + 1) * (thread + 1); 64]);
                    }
                }
                assert_eq!(own.read()?, [rounds * (thread + 1); 64]);
                Ok(())
            })
        });
        let workers: Vec<_> = workers.collect();
        workers.into_iter().try_for_each(|worker| worker.join().expect("no thread panics"))
    })?;
    assert_eq!(shared.read()?, [threads * rounds * 64; 4]);
    Ok(())
}

#[kernel]
fn count_up(counters: &mut [u32]) {
    counters.atomic_add(Grid::id().x % 4, 1);
}

#[test]
#[cfg_attr(target_family = "wasm", ignore = "WebAssembly starts no threads")]
fn threads_make_and_drop_buffers_at_once() -> mibri::Result<()> {
    let device = Devices::tested();
    let work = |thread: u32| -> mibri::Result<()> {
        for round in 0..150u32 {
            let length = 1 + (thread * 31 + round * 17) % 500;
            let factor = thread * 1000 + round + 1;
            let own = device.buffer::<u32>(length as usize)?;
            device.run(fill(&own, factor), length)?;
            device.run(add(&own, 1), length)?;
            let expected: Vec<u32> = (0..length).map(|i| (i.wrapping_mul(factor) ^ factor).wrapping_add(1)).collect();
            assert_eq!(own.read()?, expected, "thread {thread}, round {round}");
        }
        Ok(())
    };
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8u32).map(|thread| scope.spawn(move || work(thread))).collect();
        threads.into_iter().try_for_each(|thread| thread.join().expect("no thread panics"))
    })
}

#[kernel]
fn count_with<T: Integer>(out: &mut [u32], start: T, end: T) {
    let mut rounds = 0u32;
    for _ in start..end {
        rounds += 1;
    }
    out[Grid::id().x] = rounds;
}

#[test]
fn loops_count_with_every_integer_type() -> mibri::Result<()> {
    let device = Devices::tested();
    let out = device.buffer::<u32>(1)?;
    let run = |invocation: Invocation| -> mibri::Result<u32> {
        device.run(invocation, 1)?;
        Ok(out.read()?[0])
    };
    assert_eq!(run(count_with(&out, 250u8, 255u8))?, 5);
    assert_eq!(run(count_with(&out, -128i8, 127i8))?, 255);
    assert_eq!(run(count_with(&out, 65_000u16, 65_535u16))?, 535);
    assert_eq!(run(count_with(&out, -5i16, 5i16))?, 10);
    assert_eq!(run(count_with(&out, 4_294_967_000u32, 4_294_967_295u32))?, 295);
    assert_eq!(run(count_with(&out, -2_147_483_648i32, -2_147_483_600i32))?, 48);
    assert_eq!(run(count_with(&out, u64::MAX - 9, u64::MAX))?, 9);
    assert_eq!(run(count_with(&out, i64::MIN, i64::MIN + 77))?, 77);
    // Compared by the sign of the type: from above the end, nothing runs.
    assert_eq!(run(count_with(&out, 5i32, -5i32))?, 0);
    assert_eq!(run(count_with(&out, 200u8, 100u8))?, 0);
    Ok(())
}

/// A kernel whose store stands inside of many conditions. All of them hold for
/// every invocation but the innermost one, which holds for one.
struct Nest;

impl Nest {
    fn conditions(builder: &mut Builder, depth: u32, (id, size, seven, out): (Value, Value, Value, u32)) {
        let condition = match depth {
            0 => return builder.store(out, id, 0, seven),
            1 => builder.binary(BinaryOp::Eq, id, seven),
            _ => builder.binary(BinaryOp::Lt, id, size),
        };
        builder.open();
        Self::conditions(builder, depth - 1, (id, size, seven, out));
        let (block, _) = builder.close();
        builder.push(Statement::If(condition, block, Vec::new()));
    }

    fn invocation(depth: u32, out: &Buffer<u32>) -> Invocation {
        Invocation::new::<Self>().constant(&depth).write(out).body(move || {
            Builder::with(|builder| {
                let out = builder.parameter(Parameter::Buffer { stride: 4, writable: true });
                let (id, size) = (builder.compute(Operation::Id(Axis::X)), builder.compute(Operation::Size(Axis::X)));
                let seven = builder.constant(Scalar::U32, 7);
                Self::conditions(builder, depth, (id, size, seven, out));
            });
        })
    }
}

/// (Mesa's llvmpipe once had room for 80 conditions inside of each other, and
/// ignored the others.)
#[test]
fn conditions_hold_however_deep_they_are() -> mibri::Result<()> {
    let device = Devices::tested();
    // (WGSL goes 127 levels deep, and a condition is two in the browsers of today.)
    let deepest = if device.info().backend == BackendKind::WebGPU { 30 } else { 120 };
    for depth in [1, 30, 79, 80, 81, 100, 120].into_iter().filter(|depth| *depth <= deepest) {
        let out = device.buffer::<u32>(16)?;
        device.run(Nest::invocation(depth, &out), 16)?;
        let expected: Vec<u32> = (0..16).map(|i| if i == 7 { 7 } else { 0 }).collect();
        assert_eq!(out.read()?, expected, "with {depth} conditions");
    }
    Ok(())
}

struct Stray;

#[test]
fn a_kernel_that_means_nothing_is_an_error() -> mibri::Result<()> {
    let device = Devices::tested();
    let stray = || Invocation::new::<Stray>().body(|| Builder::with(|builder| builder.push(Statement::Break)));
    assert!(matches!(device.run(stray(), 4), Err(Error::Invalid(_))));
    // And again: the kernel was not kept.
    assert!(matches!(device.run(stray(), 4), Err(Error::Invalid(_))));
    // The device still works.
    let values = device.buffer_from(&[1u32, 2])?;
    device.run(add(&values, 1), 2)?;
    assert_eq!(values.read()?, [2, 3]);
    Ok(())
}

#[test]
fn arguments_that_do_not_fit_are_errors() -> mibri::Result<()> {
    let device = Devices::tested();
    let other = Devices::reference();
    let values = device.buffer_from(&[1u32, 2])?;
    let foreign = other.buffer_from(&[1u32, 2])?;
    assert!(matches!(device.run(add(&foreign, 1), 2), Err(Error::Invalid(_))));
    struct Add;
    let missing = Invocation::new::<Add>().write(&values).body(|| {
        let values = Support::view_mut::<u32>();
        let amount = Support::value::<u32>();
        values.set(Grid::id().x, amount);
    });
    assert!(matches!(device.run(missing, 2), Err(Error::Invalid(_))));
    assert_eq!(values.read()?, [1, 2]);
    Ok(())
}

#[test]
fn a_device_without_an_engine_for_a_kernel_says_why() -> mibri::Result<()> {
    // Nothing was compiled with this program, and nothing else is allowed.
    let engines = Engines { precompiled: true, jit: false, interpreter: false };
    let options = DeviceOptions { engines, ..DeviceOptions::default() };
    let device = Device::with_backend(Devices::tested().info().backend, options)?;
    let values = device.buffer_from(&[1u32, 2])?;
    match device.run(add(&values, 1), 2) {
        Err(Error::Compile(reason)) => assert!(!reason.is_empty()),
        other => panic!("not refused: {other:?}"),
    }
    assert_eq!(values.read()?, [1, 2]);
    Ok(())
}

#[test]
fn a_gpu_has_no_interpreter() -> mibri::Result<()> {
    let backend = Devices::tested().info().backend;
    if backend == BackendKind::CPU {
        return Ok(());
    }
    let options = DeviceOptions { engines: Engines::only(Engine::Interpreter), ..DeviceOptions::default() };
    let device = Device::with_backend(backend, options)?;
    let values = device.buffer_from(&[1u32, 2])?;
    assert!(matches!(device.run(add(&values, 1), 2), Err(Error::Compile(_))));
    Ok(())
}

#[test]
fn every_device_of_the_machine_opens() -> mibri::Result<()> {
    for info in Device::list() {
        let device = Device::open(&info, DeviceOptions::default())?;
        assert_eq!(device.info(), &info);
        let values = device.buffer_from(&[1u32, 2, 3])?;
        device.run(add(&values, 10), 3)?;
        assert_eq!(values.read()?, [11, 12, 13], "{info:?}");
    }
    Ok(())
}

#[kernel]
fn read_after_write(a: &mut [u32], b: &[u32], out: &mut [u32], count: u32) {
    let i = Grid::id().x;
    let before = b[i];
    a[i] = before + 1;
    out[i] = b[i] * 1000 + before;
    for k in 0..count {
        a[i] = k;
        out[i] = out[i] + b[i];
    }
}

/// What a kernel writes through one argument, it reads through another one that is
/// the same buffer.
#[test]
fn arguments_that_overlap_see_each_other() -> mibri::Result<()> {
    let device = Devices::tested();
    let values = device.buffer_from(&[1u32, 2, 3, 4])?;
    let out = device.buffer::<u32>(4)?;
    device.run(read_after_write(&values, &values, &out, 4), 4)?;
    assert_eq!(out.read()?, [2007, 3008, 4009, 5010]);
    Ok(())
}

#[kernel]
fn deep(out: &mut [u32]) {
    out[Grid::id().z] = Grid::id().z + 1;
}

/// A grid may be long along any axis.
#[test]
fn a_grid_may_be_deep() -> mibri::Result<()> {
    let out = Devices::tested().buffer::<u32>(1000)?;
    out.device().run(deep(&out), [1, 1, 1000])?;
    assert_eq!(out.read()?, (1..=1000).collect::<Vec<u32>>());
    Ok(())
}

struct ReadFirst;
struct StoredSometimes;

/// A variable that nothing was stored to is zero in every invocation, also where
/// one before it in the same row stored something.
#[test]
fn variables_start_as_zero_in_each_invocation() -> mibri::Result<()> {
    let device = Devices::tested();
    let out = device.buffer_from(&[99u32; 6])?;
    let first = Invocation::new::<ReadFirst>().write(&out).body(|| {
        let (out, i) = (Support::view_mut::<u32>(), Grid::id().x);
        let next = i + 7;
        let old = Builder::with(|builder| {
            let local = builder.local(Scalar::U32);
            let old = builder.compute(Operation::LoadLocal(local));
            builder.push(Statement::StoreLocal(local, next.value()));
            old
        });
        out.set(i, Expr::<u32>::from_value(old));
    });
    device.run(first, 6)?;
    assert_eq!(out.read()?, [0; 6]);
    let sometimes = Invocation::new::<StoredSometimes>().write(&out).body(|| {
        let (out, i) = (Support::view_mut::<u32>(), Grid::id().x);
        let few = i.lt(2);
        let value = Builder::with(|builder| {
            let local = builder.local(Scalar::U32);
            let nine = builder.constant(Scalar::U32, 9);
            builder.push(Statement::If(few.value(), vec![Statement::StoreLocal(local, nine)], vec![]));
            builder.compute(Operation::LoadLocal(local))
        });
        out.set(i, Expr::<u32>::from_value(value));
    });
    device.run(sometimes, 6)?;
    assert_eq!(out.read()?, [9, 9, 0, 0, 0, 0]);
    Ok(())
}

/// An empty slice shares elements with nothing.
#[test]
fn empty_slices_overlap_nothing() -> mibri::Result<()> {
    let buffer = Devices::tested().buffer_from(&[1u32, 2, 3, 4])?;
    assert!(!buffer.slice(2..2).overlaps(&buffer) && !buffer.overlaps(&buffer.slice(2..2)));
    assert!(buffer.slice(1..3).overlaps(&buffer.slice(2..4)) && !buffer.slice(0..2).overlaps(&buffer.slice(2..4)));
    Ok(())
}
