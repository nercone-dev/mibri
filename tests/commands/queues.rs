//! The order of commands and queues, and queues that several threads use.

use super::*;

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
        let copies = device.queue(QueueKind::Copy).unwrap();
        let compute = device.queue(QueueKind::Compute).unwrap();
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

/// Queues that only copy exist on some devices, and are refused alike on all.
#[test]
fn copy_queues_only_copy() {
    Devices::each(|device| {
        let queue = device.queue(QueueKind::Copy).unwrap();
        let (from, to) = (device.buffer_from(&[5u32; 8]).unwrap(), device.buffer::<u32>(8).unwrap());
        let mut commands = queue.commands();
        assert!(commands.dispatch(mark(&to), 8).is_err());
        commands.copy(&from, &to).unwrap();
        commands.submit().unwrap().wait().unwrap();
        assert_eq!(to.read().unwrap(), [5; 8]);
    });
}

/// The host copies to one buffer while threads submit work on others, and all of
/// it arrives.
#[test]
fn hosts_and_queues_work_at_the_same_time() {
    Devices::each(|device| {
        std::thread::scope(|scope| {
            for thread in 0..4u32 {
                scope.spawn(move || {
                    let queue = device.queue(QueueKind::Compute).unwrap();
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
