//! Many invocations that change few elements, without a look at what was there: engines may let each
//! thread do that in memory of its own first.

use super::*;

const COUNT: u32 = 100_000;
const BINS: u32 = 37;

struct Host;

impl Host {
    fn numbers() -> Vec<u32> {
        (0..COUNT).map(|i| i.wrapping_mul(2654435761) ^ i >> 3).collect()
    }
}

/// A buffer for each operation. Some of the places are beyond its end.
#[kernel]
fn tally(
    numbers: &[u32],
    sums: &mut [u32],
    differences: &mut [i32],
    least: &mut [i32],
    most: &mut [u32],
    ands: &mut [u32],
    ors: &mut [u32],
    xors: &mut [u32],
    floats: &mut [f32],
) {
    let n = numbers[Global::id().x];
    let bin = n % 41;
    sums[bin].atomic_add(n);
    sums[bin / 2].atomic_add(1);
    differences[bin].atomic_sub(n as i32);
    if n % 3 == 0 {
        least[bin].atomic_min(n as i32);
    }
    most[bin].atomic_max(n);
    ands[bin].atomic_and(n | 0xf0f0);
    ors[bin].atomic_or(n & 0x0ff0_0ff0);
    xors[bin].atomic_xor(n);
    floats[bin].atomic_add((n % 5) as f32);
}

#[test]
fn all_threads_together_count_everything_once() {
    let numbers = Host::numbers();
    Devices::each(|device| {
        for size in [Dispatch::from(COUNT), Dispatch::from([1000, 100])] {
            let is_flat = matches!(size, Dispatch::Invocations([_, 1, 1]));
            let used = if is_flat { &numbers[..] } else { &numbers[..1000] };
            let times = COUNT as usize / used.len();
            let from = device.buffer_from(&numbers).unwrap();
            let words = |start: u32| device.buffer_from(&vec![start; BINS as usize]).unwrap();
            let signed = |start: i32| device.buffer_from(&vec![start; BINS as usize]).unwrap();
            let (sums, differences, least, most) = (words(5), signed(-3), signed(7), words(9));
            let (ands, ors, xors) = (words(u32::MAX - 1), words(1), words(3));
            let floats = device.buffer_from(&vec![0.5f32; BINS as usize]).unwrap();
            let kernel = tally(&from, &sums, &differences, &least, &most, &ands, &ors, &xors, &floats);
            // (Twice, as the second one goes on from what the first one left.)
            let mut commands = device.commands();
            commands.dispatch(kernel, size.clone()).unwrap();
            commands
                .dispatch(tally(&from, &sums, &differences, &least, &most, &ands, &ors, &xors, &floats), size)
                .unwrap();
            commands.submit().unwrap();

            let bins = BINS as usize;
            let mut expected_sums = vec![5u32; bins];
            let mut expected_differences = vec![-3i32; bins];
            let (mut expected_least, mut expected_most) = (vec![7i32; bins], vec![9u32; bins]);
            let (mut expected_ands, mut expected_ors) = (vec![u32::MAX - 1; bins], vec![1u32; bins]);
            let (mut expected_xors, mut expected_floats) = (vec![3u32; bins], vec![0.5f32; bins]);
            for n in std::iter::repeat_n(used, 2 * times).flatten().copied() {
                let bin = n as usize % 41;
                expected_sums[bin / 2] = expected_sums[bin / 2].wrapping_add(1);
                if bin >= bins {
                    continue;
                }
                expected_sums[bin] = expected_sums[bin].wrapping_add(n);
                expected_differences[bin] = expected_differences[bin].wrapping_sub(n as i32);
                if n % 3 == 0 {
                    expected_least[bin] = expected_least[bin].min(n as i32);
                }
                expected_most[bin] = expected_most[bin].max(n);
                expected_ands[bin] &= n | 0xf0f0;
                expected_ors[bin] |= n & 0x0ff0_0ff0;
                expected_xors[bin] ^= n;
                expected_floats[bin] += (n % 5) as f32;
            }
            assert_eq!(sums.read().unwrap(), expected_sums);
            assert_eq!(differences.read().unwrap(), expected_differences);
            assert_eq!(least.read().unwrap(), expected_least);
            assert_eq!(most.read().unwrap(), expected_most);
            assert_eq!(ands.read().unwrap(), expected_ands);
            assert_eq!(ors.read().unwrap(), expected_ors);
            assert_eq!(xors.read().unwrap(), expected_xors);
            assert_eq!(floats.read().unwrap(), expected_floats);
        }
    });
}

/// The same memory by another name, in which every invocation looks after it has counted: that has to
/// be there then.
#[kernel]
fn count_and_look(counts: &mut [u32], same: &mut [u32], missing: &mut [u32]) {
    let bin = Global::id().x % 16;
    counts[bin].atomic_add(1);
    if same[bin].atomic_load() == 0 {
        missing[0].atomic_add(1);
    }
}

/// Counts and keeps what was there before, so that everyone gets another number.
#[kernel]
fn draw_numbers(next: &mut [u32], to: &mut [u32]) {
    let i = Global::id().x;
    to[i] = next[0].atomic_add(1);
}

#[test]
fn counts_are_there_for_who_looks_at_them() {
    Devices::each(|device| {
        let (counts, missing) = (device.buffer_from(&[0u32; 16]).unwrap(), device.buffer_from(&[0u32]).unwrap());
        device.run(count_and_look(&counts, &counts, &missing), COUNT).unwrap();
        assert_eq!(counts.read().unwrap(), [COUNT / 16; 16]);
        assert_eq!(missing.read().unwrap(), [0]);

        let (next, to) = (device.buffer_from(&[0u32]).unwrap(), device.buffer::<u32>(COUNT as usize).unwrap());
        device.run(draw_numbers(&next, &to), COUNT).unwrap();
        assert_eq!(next.read().unwrap(), [COUNT]);
        let mut numbers = to.read().unwrap();
        numbers.sort_unstable();
        assert!(numbers.into_iter().eq(0..COUNT));
    });
}

/// Several queues that count in the same buffer at the same time.
#[test]
fn queues_count_together() {
    #[kernel]
    fn count(counts: &mut [u32]) {
        counts[Global::id().x % 16].atomic_add(1);
    }
    Devices::each(|device| {
        let counts = device.buffer_from(&[0u32; 16]).unwrap();
        let queues: Vec<_> = (0..3).map(|_| device.queue(mibri::QueueKind::Compute).unwrap()).collect();
        let fences = std::iter::repeat_n(&queues, 4).flatten().map(|queue| {
            let mut commands = queue.commands();
            commands.dispatch(count(&counts), COUNT).unwrap();
            commands.submit().unwrap()
        });
        fences.collect::<Vec<_>>().iter().for_each(|fence| fence.wait().unwrap());
        assert_eq!(counts.read().unwrap(), [COUNT / 16 * 12; 16]);
    });
}
