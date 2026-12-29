//! How many invocations run, and where each of them is.

use super::*;

#[test]
fn axpy_of_any_length() {
    Devices::each(|device| {
        for length in [1usize, 7, 64, 65, 1000, 100_003] {
            let x: Vec<f32> = (0..length).map(|i| i as f32).collect();
            let xs = device.buffer_from(&x).unwrap();
            let ys = device.buffer_from(&vec![1.0f32; length]).unwrap();
            device.run(axpy(2.0, &xs, &ys), length as u32).unwrap().wait().unwrap();
            let expected: Vec<f32> = x.iter().map(|x| 2.0 * x + 1.0).collect();
            assert_eq!(ys.read().unwrap(), expected);
        }
    });
}

#[kernel(workgroup = [4, 4, 2])]
fn volume(out: &mut [UInt4]) {
    let (id, size) = (Global::id(), Global::size());
    out[(id.z * size.y + id.y) * size.x + id.x] = uint4(id.x, id.y, id.z, Group::id().x + Local::index() * 100);
}

#[test]
fn three_dimensions() {
    Devices::each(|device| {
        let [width, height, depth] = [37u32, 29, 15];
        let out = device.buffer::<UInt4>((width * height * depth) as usize).unwrap();
        device.run(volume(&out), [width, height, depth]).unwrap();
        for (i, value) in (0u32..).zip(out.read().unwrap()) {
            let (x, y, z) = (i % width, i / width % height, i / width / height);
            let local = x % 4 + y % 4 * 4 + z % 2 * 16;
            assert_eq!(value, Vector([x, y, z, x / 4 + local * 100]));
        }
    });
}

#[kernel(workgroup = 1)]
fn write_size(size: &mut [u32]) {
    size[0u32] = 5;
    size[1u32] = 1;
    size[2u32] = 1;
}

#[test]
fn indirect_dispatch() {
    Devices::each(|device| {
        let size = device.buffer_from(&[0u32; 4]).unwrap();
        let out = device.buffer_from(&[0u32; 200]).unwrap();
        let mut commands = device.commands();
        commands.dispatch(write_size(&size), 1).unwrap();
        commands.dispatch(count(&out), Dispatch::Indirect(size.clone())).unwrap();
        commands.submit().unwrap().wait().unwrap();
        let out = out.read().unwrap();
        assert!(out[..80].iter().all(|v| *v == 1) && out[80..].iter().all(|v| *v == 0), "{out:?}");
    });
}

#[kernel(workgroup = 1)]
fn one_by_one(out: &mut [u32], counts: &mut [u32]) {
    let id = Global::id();
    out[id.y] = Group::id().y + id.x * 7;
    counts[0].atomic_max(Group::count().y);
}

#[test]
fn dispatches_can_have_many_workgroups() {
    Devices::each(|device| {
        const COUNT: u32 = 200_001;
        let out = device.buffer::<u32>(COUNT as usize).unwrap();
        let counts = device.buffer_from(&[0u32]).unwrap();
        device.run(one_by_one(&out, &counts), [1, COUNT]).unwrap();
        assert!(out.read().unwrap().into_iter().eq(0..COUNT));
        assert_eq!(counts.read().unwrap(), [COUNT]);
    });
}

#[kernel]
fn unused_reduction(counter: &mut [u32]) {
    let _unused = Subgroup::add(Global::id().x);
    counter[0].atomic_add(1);
}

#[test]
fn no_more_invocations_run_than_asked_for() {
    Devices::each(|device| {
        let counter = device.buffer_from(&[0u32]).unwrap();
        match device.run(unused_reduction(&counter), 10) {
            Ok(_) => assert_eq!(counter.read().unwrap(), [10]),
            Err(error) => assert!(error.to_string().contains("whole workgroups"), "{error}"),
        }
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

/// As many as an axis can have at most, or an error: never none without a word.
#[test]
fn the_largest_dispatches_are_not_lost() {
    // (Others would go through all of them, which takes seconds.)
    for device in Devices::all().iter().filter(|device| device.info().backend == BackendKind::Metal) {
        let out = device.buffer_from(&[0u32; 4]).unwrap();
        let ran = device.run(mark(&out), u32::MAX).and_then(|fence| fence.wait());
        assert!(ran.is_err() || out.read().unwrap() == [1; 4]);
        // The device goes on.
        device.run(mark(&out), 4).unwrap().wait().unwrap();
        assert_eq!(out.read().unwrap(), [1; 4]);
    }
}
