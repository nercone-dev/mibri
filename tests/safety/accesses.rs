//! Accesses outside, and memory that nobody has written.

use super::*;

#[kernel]
fn out_of_bounds(input: &[u32], out: &mut [u32], far: u32) {
    let i = Global::id().x;
    out[i] = input[i * far] + 1;
    out[i + 1_000_000] = 7;
}

#[test]
fn accesses_outside_do_nothing() {
    Devices::each(|device| {
        // The buffers are neighbours in one allocation, so that a stray write
        // would be seen.
        let all = device.buffer_from(&[5u32; 32]).unwrap();
        let (input, out) = (all.slice(..8), all.slice(8..16));
        device.run(out_of_bounds(&input, &out, 4), 8).unwrap();
        let all = all.read().unwrap();
        assert_eq!(all[8..16], [6, 6, 1, 1, 1, 1, 1, 1]);
        assert!(all[..8].iter().chain(&all[16..]).all(|v| *v == 5));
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

#[kernel]
fn strides(from: &[u32], pairs: &[UInt2], start: u32, out: &mut [u32], back: &mut [u32]) {
    let i = Global::id().x;
    out[i * 3] = from[i * 2 + start];
    out[i * 3 + 1] = pairs[i + start].y;
    out[i * 3 + 2] = from[start - i];
    back[i * 2 + start] = i + 1;
}

/// A row of lanes may begin inside of a buffer and end outside, or go once around
/// all numbers there are.
#[test]
fn strides_are_checked_in_every_lane() {
    Devices::each(|device| {
        const COUNT: u32 = 64;
        let numbers: Vec<u32> = (0..100).map(|i| i * 7 + 1).collect();
        let from = device.buffer_from(&numbers).unwrap();
        let pairs = from.cast::<UInt2>().unwrap();
        let get = |index: u32| numbers.get(index as usize).copied().unwrap_or(0);
        for start in [0, 1, 37, 90, 99, 100, u32::MAX, u32::MAX - 6, u32::MAX - 63, 1 << 31] {
            let out = device.buffer::<u32>(COUNT as usize * 3).unwrap();
            let guarded = device.buffer_from(&[0u32; 120]).unwrap();
            device.run(strides(&from, &pairs, start, &out, &guarded.slice(10..110)), COUNT).unwrap();
            let expected = (0..COUNT).flat_map(|i| {
                let (double, single) = ((i * 2).wrapping_add(start), i.wrapping_add(start));
                let second = if single < 50 { get(single * 2 + 1) } else { 0 };
                [get(double), second, get(start.wrapping_sub(i))]
            });
            assert_eq!(out.read().unwrap(), expected.collect::<Vec<_>>(), "from {start}");
            let mut written = [0u32; 120];
            for i in 0..COUNT {
                let index = (i * 2).wrapping_add(start);
                if index < 100 {
                    written[index as usize + 10] = i + 1;
                }
            }
            assert_eq!(guarded.read().unwrap(), written, "from {start}");
        }
    });
}

/// Fills the memory that private arrays are made of.
#[kernel]
fn dirty_private(out: &mut [u32]) {
    let i = Global::id().x;
    let array = Flow::array(0xabcdef12u32, 200);
    array[i & 127] = i;
    out[i] = array[(i * 7 + 1) & 127];
}

#[kernel]
fn untouched(out: &mut [u32]) {
    let i = Global::id().x;
    let array = View::<u32>::private(40);
    array[i] = 5;
    out[i] = array[(i * 7 + 1) % 40];
}

#[test]
fn private_arrays_start_with_zeros() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(40).unwrap();
        for _ in 0..4 {
            device.run(dirty_private(&out), 40).unwrap();
        }
        device.run(untouched(&out), 40).unwrap();
        let expected: Vec<u32> = (0..40).map(|i| if (i * 7 + 1) % 40 == i { 5 } else { 0 }).collect();
        assert_eq!(out.read().unwrap(), expected);
    });
}

#[kernel(workgroup = 64)]
fn dirty(out: &mut [u32]) {
    let shared = Group::shared::<u32>(64);
    shared[Local::index()] = 0xabcdef12u32;
    Group::barrier();
    out[Local::index()] = shared[63 - Local::index()];
}

#[kernel(workgroup = 64)]
fn undefined_choice(out: &mut [u32]) {
    let i = Local::index();
    let unwritten = Group::shared::<bool>(128);
    let x = unwritten[i];
    let chosen = x.select::<u32>(0x8000, 0x7fff);
    let mut ways = 0u32;
    if x {
        ways += 1;
    } else {
        ways += 2;
    }
    out[i] = ((chosen == 0x8000 || chosen == 0x7fff) && (ways == 1 || ways == 2)).select::<u32>(1, 0);
}

/// Shared memory starts with undefined contents, but a `bool` is one of two
/// things whatever is there.
#[test]
fn undefined_bools_are_true_or_false() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(64).unwrap();
        for _ in 0..4 {
            device.run(dirty(&out), 64).unwrap();
            device.run(undefined_choice(&out), 64).unwrap();
            assert_eq!(out.read().unwrap(), [1; 64]);
        }
    });
}
