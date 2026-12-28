//! Schedules have the same observable effects as the original sequence.

mod common;

use common::Devices;
use mibri::QueueKind;
use mibri::algorithm::{Operation, Scan};
use mibri::prelude::*;

#[kernel(workgroup = 64)]
fn add(amount: u32, input: &[u32], output: &mut [u32]) {
    let i = Global::id().x;
    output[i] = input[i] + amount;
}

#[test]
fn independent_chains_share_batches() {
    Devices::each(|device| {
        const N: usize = 320;
        let input = device.buffer::<u32>(N).unwrap();
        let output = device.buffer::<u32>(N).unwrap();
        let mut commands = device.commands();
        for i in 0..N {
            let from = input.slice(i..=i);
            let to = output.slice(i..=i);
            commands.dispatch(add(i as u32, &from, &to), 1).unwrap();
            // Aliased read and write in one command must not depend on itself.
            commands.dispatch(add(1, &to, &to), 1).unwrap();
        }
        let plan = commands.finish();
        assert_eq!(plan.batches(), 2);
        for value in [7, 31] {
            input.write(&[value; N]).unwrap();
            plan.submit().unwrap().wait().unwrap();
            assert_eq!(output.read().unwrap(), (1..=N as u32).map(|i| i + value).collect::<Vec<_>>());
        }
    });
}

#[test]
fn readers_can_move_earlier_but_a_write_waits_for_every_reader() {
    Devices::each(|device| {
        let from = device.buffer_from(&[7u32; 16]).unwrap();
        let a = device.buffer::<u32>(8).unwrap();
        let b = device.buffer::<u32>(8).unwrap();
        let mut commands = device.commands();
        commands.fill(&a, 1).unwrap();
        commands.fill(&a, 2).unwrap();
        commands.copy(&from.slice(4..12), &a).unwrap(); // batch 3
        commands.copy(&from.slice(8..), &b).unwrap(); // batch 1
        commands.fill(&from.slice(10..14), 9).unwrap(); // batch 4
        let plan = commands.finish();
        assert_eq!(plan.batches(), 4);
        plan.submit().unwrap().wait().unwrap();
        assert_eq!(a.read().unwrap(), [7; 8]);
        assert_eq!(b.read().unwrap(), [7; 8]);
        assert_eq!(from.slice(8..).read().unwrap(), [7, 7, 9, 9, 9, 9, 7, 7]);
    });
}

#[test]
fn uploads_are_snapshots_but_indirect_counts_are_live() {
    Devices::each(|device| {
        let counts = device.buffer::<u32>(3).unwrap();
        let out = device.buffer::<u32>(128).unwrap();
        let mut commands = device.commands();
        let mut data = [4u32; 128];
        commands.write(&out, &data).unwrap();
        data.fill(42);
        commands.dispatch(add(3, &out, &out), Dispatch::Indirect(counts.clone())).unwrap();
        let plan = commands.finish();
        for n in [2, 1, 0] {
            counts.write(&[n, 1, 1]).unwrap();
            plan.submit().unwrap().wait().unwrap();
            let mut expected = [4; 128];
            expected[..n as usize * 64].fill(7);
            assert_eq!(out.read().unwrap(), expected);
        }
    });
}

#[test]
fn each_submission_can_follow_a_new_upload() {
    Devices::each(|device| {
        let upload = device.queue(QueueKind::Copy).unwrap();
        let compute = device.queue(QueueKind::Compute).unwrap();
        let from = device.buffer::<u32>(4096).unwrap();
        let to = device.buffer::<u32>(4096).unwrap();
        let mut commands = compute.commands();
        commands.dispatch(add(6, &from, &to), 4096).unwrap();
        let plan = commands.finish();
        for value in [8, 17, 23] {
            let mut copy = upload.commands();
            copy.fill(&from, value).unwrap();
            let ready = copy.submit().unwrap();
            let done = plan.submit_after(&[ready.clone(), ready]).unwrap();
            done.wait().unwrap();
            assert_eq!(to.read().unwrap(), [value + 6; 4096]);
        }
        from.write(&[2; 4096]).unwrap();
        plan.submit().unwrap().wait().unwrap();
        assert_eq!(to.read().unwrap(), [8; 4096]);
    });
}

#[test]
fn scratch_and_staged_data_survive_until_the_last_execution() {
    Devices::each(|device| {
        let input = device.buffer::<u32>(8193).unwrap();
        let output = device.buffer::<u32>(8193).unwrap();
        let mut commands = device.commands();
        commands.write(&input, &[3; 8193]).unwrap();
        Scan::inclusive(Operation::Sum).record(&mut commands, &input, &output).unwrap();
        let plan = commands.finish();
        drop(input);
        for _ in 0..3 {
            plan.submit().unwrap();
        }
        let done = plan.submit().unwrap();
        drop(plan);
        done.wait().unwrap();
        assert_eq!(output.read().unwrap(), (1..=8193u32).map(|i| 3 * i).collect::<Vec<_>>());
    });
}

#[test]
#[cfg(not(target_family = "wasm"))]
fn clones_submit_on_the_same_queue() {
    Devices::each(|device| {
        let counter = device.buffer_from(&[0u32]).unwrap();
        let mut commands = device.commands();
        commands.dispatch(add(1, &counter, &counter), 1).unwrap();
        let plan = commands.finish();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let plan = plan.clone();
                scope.spawn(move || {
                    for _ in 0..8 {
                        plan.submit().unwrap();
                    }
                });
            }
        });
        let empty = device.commands().finish();
        assert_eq!(empty.batches(), 0);
        empty.submit().unwrap().wait().unwrap();
        assert_eq!(counter.read().unwrap(), [32]);
    });
}

#[vertex]
fn corner(points: &[Float4]) -> Float4 {
    points[Vertex::index()]
}

#[fragment]
fn shade(colors: &[Float4]) -> Float4 {
    colors[0]
}

#[test]
fn each_frame_draws_with_current_colors_before_readback() {
    Devices::each(|device| {
        let target = device.texture(TextureDescriptor::new(TextureFormat::RGBA32Float, 8, 8).target()).unwrap();
        let points = [(-1., -1.), (3., -1.), (-1., 3.)].map(|(x, y)| Vector([x, y, 0.5f32, 1.]));
        let points = device.buffer_from(&points).unwrap();
        let colors = device.buffer::<Float4>(1).unwrap();
        let pixels = device.buffer::<u8>(8 * 8 * 16).unwrap();
        let mut commands = device.commands();
        commands
            .render(&Targets::new(&target, Load::Clear([0.; 4])), |pass| {
                pass.draw(corner(&points), shade(&colors), DrawState::default(), 0..3, 0..1)
            })
            .unwrap();
        commands.copy_texture_to_buffer(&target, 0, &pixels).unwrap();
        let plan = commands.finish();
        for color in [[1., 0., 0., 1.], [0., 0.5, 1., 1.]] {
            colors.write(&[Vector(color)]).unwrap();
            plan.submit().unwrap().wait().unwrap();
            let bytes = pixels.read().unwrap();
            assert!(bytes.as_chunks::<16>().0.iter().all(|pixel| pixel == mibri::bytemuck::bytes_of(&color)));
        }
    });
}

#[test]
fn transfer_runs_stop_at_gaps_and_dependencies() {
    Devices::each(|device| {
        for planned in [false, true] {
            let data = (0..320u32).collect::<Vec<_>>();
            let input = device.buffer_from(&data).unwrap();
            let out = device.buffer_from(&[1000u32; 320]).unwrap();
            let mut commands = device.commands();
            for i in 0..300 {
                commands.copy(&input.slice(i..=i), &out.slice(i..=i)).unwrap();
            }
            for i in [301, 302, 303, 305, 306, 307] {
                commands.fill(&out.slice(i..=i), if i < 303 { 42 } else { 43 }).unwrap();
            }
            // Each copy is legal only after the previous write. Joining
            // even two of them would overlap the destination.
            for i in 11..19 {
                commands.copy(&out.slice(i - 1..i), &out.slice(i..=i)).unwrap();
            }
            commands.copy(&out.slice(301..308), &out.slice(310..317)).unwrap();
            if planned {
                commands.finish().submit().unwrap().wait().unwrap();
            } else {
                commands.submit().unwrap().wait().unwrap();
            }
            let mut expected = [1000u32; 320];
            expected[..300].copy_from_slice(&data[..300]);
            expected[11..19].fill(10);
            expected[301..303].fill(42);
            expected[303] = 43;
            expected[305..308].fill(43);
            expected.copy_within(301..308, 310);
            assert_eq!(out.read().unwrap(), expected);
        }
    });
}
