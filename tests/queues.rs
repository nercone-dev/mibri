//! Queues, those who wait for them, and what they share.

mod common;

use common::Devices;
use mibri::prelude::*;
use mibri::{Commands, MemoryLocation, QueueKind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[kernel]
fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let i = Global::id().x;
    y[i] = a * x[i] + y[i];
}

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

#[kernel]
fn mark(out: &mut [u32]) {
    out[Global::id().x] = 1;
}

#[test]
fn commands_take_effect_in_order() {
    Devices::each(|device| {
        let a = device.buffer_from(&[1.0f32; 1000]).unwrap();
        let b = device.buffer_from(&[0.0f32; 1000]).unwrap();
        let mut commands = device.commands();
        for _ in 0..10 {
            commands.dispatch(axpy(1.0, &a, &b), 1000).unwrap();
            commands.copy(&b, &a).unwrap();
        }
        commands.fill(&b.slice(..10), 2.5f32.to_bits()).unwrap();
        commands.write(&b.slice(10..12), &[7.0, 8.0]).unwrap();
        commands.clear(&b.slice(12..16)).unwrap();
        commands.submit().unwrap();
        assert!(a.read().unwrap().iter().all(|v| *v == 512.0));
        let b = b.read().unwrap();
        assert_eq!(b[..10], [2.5; 10]);
        assert_eq!(b[10..17], [7.0, 8.0, 0.0, 0.0, 0.0, 0.0, 512.0]);
    });
}

#[test]
fn queues_wait_for_each_other() {
    Devices::each(|device| {
        let staging = device.buffer_in::<f32>(1 << 16, MemoryLocation::HostWrite).unwrap();
        let x = device.buffer::<f32>(1 << 16).unwrap();
        let y = device.buffer_from(&vec![0.0f32; 1 << 16]).unwrap();
        let copies = device.queue(mibri::QueueKind::Copy).unwrap();
        let compute = device.queue(mibri::QueueKind::Compute).unwrap();
        staging.write(&vec![3.0; 1 << 16]).unwrap();
        for round in 1..=5 {
            let mut commands = copies.commands();
            commands.copy(&staging, &x).unwrap();
            let copied = commands.submit().unwrap();
            let mut commands = compute.commands();
            commands.wait_for(&copied);
            commands.dispatch(axpy(1.0, &x, &y), 1 << 16).unwrap();
            commands.submit().unwrap().wait().unwrap();
            assert!(y.read().unwrap().iter().all(|v| *v == 3.0 * round as f32));
        }
    });
}

/// Times below a millisecond are waited for, and the longest is no overflow.
#[test]
fn waiting_has_a_limit() {
    Devices::each(|device| {
        let numbers = device.buffer_from(&[27u32; 64]).unwrap();
        // The first run compiles the kernel.
        device.run(collatz(&numbers), 64).unwrap().wait_timeout(Duration::MAX).unwrap();
        let in_time = (0..100).any(|round| {
            // (111 steps, and 7 for processors that take long, as emulated ones.)
            numbers.write(&[if round < 50 { 27u32 } else { 3 }; 64]).unwrap();
            let fence = device.run(collatz(&numbers), 64).unwrap();
            let result = fence.wait_timeout(Duration::from_micros(900));
            fence.wait().unwrap();
            result.is_ok()
        });
        assert!(in_time, "no wait of 0.9 ms saw the end of a small kernel");
    });
}

/// Queues that only copy exist on some devices, and are refused alike on all.
#[test]
fn copy_queues_only_copy() {
    Devices::each(|device| {
        let queue = device.queue(mibri::QueueKind::Copy).unwrap();
        let (from, to) = (device.buffer_from(&[5u32; 8]).unwrap(), device.buffer::<u32>(8).unwrap());
        let mut commands = queue.commands();
        assert!(commands.dispatch(mistaken(&to), 8).is_err());
        commands.copy(&from, &to).unwrap();
        commands.submit().unwrap().wait().unwrap();
        assert_eq!(to.read().unwrap(), [5; 8]);
    });
}

#[kernel]
fn mistaken(out: &mut [u32]) {
    out[Global::id().x] = 1;
}

/// The host copies to one buffer while threads submit work on others, and all of
/// it arrives.
#[test]
fn hosts_and_queues_work_at_the_same_time() {
    Devices::each(|device| {
        std::thread::scope(|scope| {
            for thread in 0..4u32 {
                scope.spawn(move || {
                    let queue = device.queue(mibri::QueueKind::Compute).unwrap();
                    let own = device.buffer::<u32>(3000).unwrap();
                    let out = device.buffer::<u32>(3000).unwrap();
                    for round in 0..40u32 {
                        let data: Vec<u32> = (0..3000).map(|i| i * 7 + round * 1000 + thread).collect();
                        own.write(&data).unwrap();
                        let mut commands = if round % 2 == 0 { queue.commands() } else { device.commands() };
                        commands.copy(&own, &out).unwrap();
                        commands.submit().unwrap().wait().unwrap();
                        assert!(out.read().unwrap() == data, "thread {thread}, round {round}");
                    }
                });
            }
        });
    });
}

/// The longest times are no shorter than others.
#[test]
fn waits_can_be_very_long() {
    Devices::each(|device| {
        let values = device.buffer::<u32>(1 << 20).unwrap();
        for seconds in [3600, 1 << 40, u64::MAX] {
            let mut commands = device.commands();
            commands.fill(&values, 7).unwrap().fill(&values, seconds as u32 | 1).unwrap();
            commands.submit().unwrap().wait_timeout(std::time::Duration::from_secs(seconds)).unwrap();
        }
    });
}

/// Waits when its thread ends, after what others keep for the thread is gone.
struct Late(Option<mibri::Fence>);

impl Drop for Late {
    fn drop(&mut self) {
        if let Some(fence) = self.0.take() {
            fence.wait().unwrap();
        }
    }
}

#[test]
fn threads_that_end_can_wait() {
    thread_local! {
        static LATE: std::cell::RefCell<Late> = const { std::cell::RefCell::new(Late(None)) };
    }
    Devices::each(|device| {
        for _ in 0..20 {
            let (x, y) = (device.buffer_from(&[1.0f32; 4096]).unwrap(), device.buffer_from(&[2.0f32; 4096]).unwrap());
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    LATE.with(|late| late.borrow_mut().0 = None);
                    device.run(axpy(1.0, &x, &y), 1).unwrap().wait().unwrap();
                    let fence = device.run(axpy(1.0, &x, &y), 4096).unwrap();
                    LATE.with(|late| late.borrow_mut().0 = Some(fence));
                });
            });
            assert_eq!(y.read().unwrap()[4095], 3.0);
        }
    });
}

/// A program may let its threads take subnormal numbers for zero.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "x86", target_feature = "sse")))]
#[test]
fn the_processor_computes_the_same_whoever_waits() {
    Devices::each(|device| {
        if device.info().backend != mibri::BackendKind::CPU {
            return;
        }
        let smallest = f32::from_bits(1);
        for _ in 0..50 {
            let x = device.buffer_from(&[smallest; 256]).unwrap();
            let y = device.buffer_from(&[0.0f32; 256]).unwrap();
            let fence = device.run(axpy(1.0, &x, &y), 256).unwrap();
            // SAFETY: the thread computes nothing until the mode is back.
            #[cfg(target_arch = "aarch64")]
            unsafe {
                let mode: u64;
                std::arch::asm!("mrs {}, fpcr", out(reg) mode);
                std::arch::asm!("msr fpcr, {}", in(reg) mode | (1 << 24));
                let result = fence.wait();
                std::arch::asm!("msr fpcr, {}", in(reg) mode);
                result.unwrap();
            }
            // SAFETY: as above.
            #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
            unsafe {
                let (mode, flushing) = (0x1f80u32, 0x9fc0u32);
                std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const flushing);
                let result = fence.wait();
                std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const mode);
                result.unwrap();
            }
            assert!(y.read().unwrap().iter().all(|value| value.to_bits() == 1));
        }
    });
}

#[kernel]
fn slowly(values: &mut [u32]) {
    let i = Global::id().x;
    let mut x = values[i];
    for _ in 0..200 {
        x = x * 1664525u32 + 1013904223u32;
    }
    values[i] = x;
}

/// What the host writes and reads is whole, whatever other threads and queues
/// do meanwhile.
#[test]
fn the_host_waits_for_all_queues() {
    Devices::each(|device| {
        const LENGTH: usize = 1 << 16;
        let shared = device.buffer_in::<u32>(LENGTH, MemoryLocation::Device).unwrap();
        let busy = device.buffer::<u32>(LENGTH).unwrap();
        let queue = device.queue(QueueKind::Compute).unwrap();
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut commands: Commands = queue.commands();
                    commands.dispatch(slowly(&busy), LENGTH as u32).unwrap();
                    commands.submit().unwrap().wait().unwrap();
                }
            });
            scope.spawn(|| {
                for round in 0..50 {
                    shared.write(&vec![round * 2 + 1; LENGTH]).unwrap();
                }
            });
            for round in 0..50 {
                shared.write(&vec![round * 2; LENGTH]).unwrap();
                let found = shared.read().unwrap();
                assert!(found.iter().all(|value| *value == found[0]), "a read saw two writes");
            }
            stop.store(true, Ordering::Relaxed);
        });
    });
}

/// The same for more than goes to a device or comes from it at a time.
#[test]
fn large_copies_are_whole() {
    Devices::each(|device| {
        const LENGTH: usize = (13 << 20) / size_of::<UInt3>() + 5;
        let shared = device.buffer::<UInt3>(LENGTH + 3).unwrap().slice(3..);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for round in 0..6 {
                    shared.write(&vec![UInt3::splat(round * 2 + 1); LENGTH]).unwrap();
                }
            });
            for round in 0..6 {
                shared.write(&vec![UInt3::splat(round * 2); LENGTH]).unwrap();
                let found = shared.read().unwrap();
                assert!(found.iter().all(|value| *value == found[0]), "a read saw two writes");
            }
        });
        let numbers: Vec<UInt3> = (0..LENGTH as u32).map(|i| UInt3::new(i, i ^ 0x5555, !i)).collect();
        shared.write(&numbers).unwrap();
        assert!(shared.read().unwrap() == numbers);
        // Only a part, and into memory that is there.
        let mut part = vec![UInt3::splat(0); LENGTH / 2];
        shared.slice(7..).read_into(&mut part).unwrap();
        assert!(part[..] == numbers[7..7 + LENGTH / 2]);
        assert!(shared.write(&vec![UInt3::splat(0); LENGTH + 1]).is_err());
    });
}

#[kernel(workgroup = 4)]
fn counted(counts: &mut [u32], numbers: &mut [u32], late: u32) {
    let i = Global::id().x;
    let mut x = i;
    if i >= late {
        for _ in 0..3000 {
            x = x * 1664525u32 + 1013904223u32;
        }
    }
    numbers[i] = x;
    counts[i].atomic_add(1);
}

/// Also if the work is spread unevenly, or little.
#[test]
fn every_invocation_runs_once() {
    Devices::each(|device| {
        for (length, late) in [(1u32, 0u32), (5, 9), (64, 0), (1000, 990), (100_000, 99_000), (300_001, 400_000)] {
            let counts = device.buffer_from(&vec![0u32; length as usize]).unwrap();
            let numbers = device.buffer::<u32>(length as usize).unwrap();
            for _ in 0..3 {
                device.run(counted(&counts, &numbers, late), length).unwrap();
            }
            assert!(counts.read().unwrap().iter().all(|count| *count == 3), "{length}, {late}");
        }
    });
}

/// While a queue is dropped and waits, its work still counts.
#[test]
fn the_host_waits_for_queues_that_go_away() {
    Devices::each(|device| {
        const LENGTH: usize = 1 << 14;
        let values = device.buffer::<u32>(LENGTH).unwrap();
        for round in 0..20 {
            values.write(&[0; LENGTH]).unwrap();
            let queue = device.queue(QueueKind::Compute).unwrap();
            let mut commands = queue.commands();
            for _ in 0..4 {
                commands.dispatch(slowly(&values), LENGTH as u32).unwrap();
            }
            commands.submit().unwrap();
            std::thread::scope(|scope| {
                scope.spawn(move || drop(queue));
                values.write(&vec![round; LENGTH]).unwrap();
            });
            // Nobody said what comes first, but each element is one or the other number after
            // some of the kernels, and never a mixture of both.
            let step = |x: u32| (0..200).fold(x, |x, _| x.wrapping_mul(1664525).wrapping_add(1013904223));
            let after = |first: u32| std::iter::successors(Some(first), |x| Some(step(*x))).take(5);
            let possible: Vec<u32> = after(0).chain(after(round)).collect();
            let found = values.read().unwrap();
            assert!(found.iter().all(|value| possible.contains(value)), "round {round}");
        }
    });
}

/// Memory goes back to the driver when no work is left, and nobody asks a queue that is gone for that.
#[test]
fn memory_may_outlive_its_queue() {
    Devices::each(|device| {
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..50 {
                        let marks = device.buffer::<u32>(256).unwrap();
                        let queue = device.queue(QueueKind::General).unwrap();
                        let mut commands = queue.commands();
                        commands.dispatch(mark(&marks), 256).unwrap();
                        commands.submit().unwrap();
                        drop(queue);
                        assert_eq!(marks.read().unwrap(), [1; 256]);
                        drop(marks);
                        drop(device.buffer::<u32>(64).unwrap());
                    }
                });
            }
        });
    });
}
