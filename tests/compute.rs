//! Kernels compute what the same Rust code computes on the host.

mod common;

use common::Devices;
use mibri::Access;
use mibri::prelude::*;

#[kernel]
fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let i = Global::id().x;
    y[i] = a * x[i] + y[i];
}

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

#[test]
fn loops_end_for_each_invocation_by_itself() {
    fn steps(mut n: u32) -> u32 {
        let mut steps = 0;
        while n != 1 {
            n = if n.is_multiple_of(2) { n / 2 } else { 3 * n + 1 };
            steps += 1;
        }
        steps
    }
    Devices::each(|device| {
        let numbers: Vec<u32> = (1..=5000).collect();
        let buffer = device.buffer_from(&numbers).unwrap();
        device.run(collatz(&buffer), numbers.len() as u32).unwrap();
        assert_eq!(buffer.read().unwrap(), numbers.iter().map(|n| steps(*n)).collect::<Vec<_>>());
    });
}

#[kernel]
fn control_flow(out: &mut [u32]) {
    let i = Global::id().x;
    let mut sum = 0u32;
    for j in 0..20 {
        if j == i % 7 {
            continue;
        }
        if j > i {
            break;
        }
        for k in 0..j {
            if k == 5 {
                break;
            }
            sum += k * j;
        }
        sum += 1;
    }
    if sum % 3 == 0 {
        out[i] = sum;
        return;
    }
    out[i] = sum + 1000;
}

#[test]
fn nested_breaks_continues_and_returns() {
    fn expected(i: u32) -> u32 {
        let mut sum = 0;
        for j in 0..20 {
            if j == i % 7 {
                continue;
            }
            if j > i {
                break;
            }
            for k in 0..j {
                if k == 5 {
                    break;
                }
                sum += k * j;
            }
            sum += 1;
        }
        if sum % 3 == 0 { sum } else { sum + 1000 }
    }
    Devices::each(|device| {
        let out = device.buffer::<u32>(300).unwrap();
        device.run(control_flow(&out), 300).unwrap();
        assert_eq!(out.read().unwrap(), (0..300).map(expected).collect::<Vec<_>>());
    });
}

#[kernel(workgroup = 64)]
fn sum_groups(values: &[u32], sums: &mut [u32]) {
    let shared = Group::shared::<u32>(64);
    let i = Local::index();
    shared[i] = values[Global::id().x];
    Group::barrier();
    let mut width = 32u32;
    while width > 0 {
        if i < width {
            shared[i] += shared[i + width];
        }
        Group::barrier();
        width /= 2;
    }
    if i == 0 {
        sums[Group::id().x] = shared[0];
    }
}

#[test]
fn barriers_order_shared_memory() {
    Devices::each(|device| {
        let values: Vec<u32> = (0..64 * 50).map(|i| i * 7 + 3).collect();
        let input = device.buffer_from(&values).unwrap();
        let sums = device.buffer::<u32>(50).unwrap();
        device.run(sum_groups(&input, &sums), values.len() as u32).unwrap();
        let expected: Vec<u32> = values.chunks(64).map(|c| c.iter().sum()).collect();
        assert_eq!(sums.read().unwrap(), expected);
    });
}

#[test]
fn collective_kernels_need_whole_groups() {
    Devices::each(|device| {
        let input = device.buffer_from(&[1u32; 100]).unwrap();
        let sums = device.buffer::<u32>(2).unwrap();
        assert!(matches!(device.run(sum_groups(&input, &sums), 100), Err(mibri::Error::Invalid(_))));
    });
}

#[kernel(workgroup = 64)]
fn subgroups(out: &mut [u32], floats: &mut [f32]) {
    let i = Global::id().x;
    let lanes = Subgroup::size();
    let first = i - Subgroup::lane();
    out[i * 8] = Subgroup::add(i);
    out[i * 8 + 1] = Subgroup::max(i);
    out[i * 8 + 2] = Subgroup::min(i);
    out[i * 8 + 3] = Subgroup::exclusive_add(1u32.constant());
    out[i * 8 + 4] = Subgroup::shuffle(i, Subgroup::lane() ^ 1);
    out[i * 8 + 5] = Subgroup::any(i == first + 1) as u32 + 2 * Subgroup::all(i >= first) as u32;
    out[i * 8 + 6] = lanes;
    out[i * 8 + 7] = Subgroup::lane();
    floats[i] = Subgroup::add(i as f32 * 0.5);
}

#[test]
fn subgroup_operations() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(256 * 8).unwrap();
        let floats = device.buffer::<f32>(256).unwrap();
        device.run(subgroups(&out, &floats), 256).unwrap();
        let (out, floats) = (out.read().unwrap(), floats.read().unwrap());
        for (i, values) in (0u32..).zip(out.chunks(8)) {
            let (lanes, lane) = (values[6], values[7]);
            assert_eq!(lanes, device.info().subgroup_size);
            assert_eq!(lane, i % lanes, "invocations of a subgroup are neighbours");
            let members = i - lane..i - lane + lanes;
            let expected = [members.clone().sum(), members.end - 1, members.start, lane, members.start + (lane ^ 1), 3];
            assert_eq!(values[..6], expected, "invocation {i}");
            assert_eq!(floats[i as usize], members.map(|m| m as f32 * 0.5).sum::<f32>());
        }
    });
}

#[kernel]
fn count(bins: &mut [u32], flags: &mut [u32], total: &mut [f32]) {
    let i = Global::id().x;
    bins[i % 10].atomic_add(1);
    flags[0].atomic_max(i);
    flags[1].atomic_or(1u32 << (i % 32));
    flags[2].atomic_min(i + 5);
    total[0].atomic_add(0.5);
}

#[test]
fn atomics() {
    Devices::each(|device| {
        let bins = device.buffer_from(&[0u32; 10]).unwrap();
        let flags = device.buffer_from(&[0, 0, u32::MAX]).unwrap();
        let total = device.buffer_from(&[0.0f32]).unwrap();
        device.run(count(&bins, &flags, &total), 10_000).unwrap();
        assert_eq!(bins.read().unwrap(), [1000; 10]);
        assert_eq!(flags.read().unwrap(), [9999, u32::MAX, 5]);
        assert_eq!(total.read().unwrap(), [5000.0]);
    });
}

#[derive(Clone, Copy, Debug, PartialEq, KernelType)]
#[repr(C)]
struct Particle {
    position: Float3,
    mass: f32,
    velocity: Float3,
    id: u32,
}

#[kernel]
fn step(particles: &mut [Particle], time: f32) {
    let i = Global::id().x;
    let mut particle = particles[i];
    if particle.mass > 1.0 {
        particle.velocity = particle.velocity + float3(0.0, -10.0, 0.0) * time;
    }
    particle.position += particle.velocity * time;
    particles[i] = particle;
    particles[i].id += 1;
}

#[test]
fn structures() {
    Devices::each(|device| {
        let before: Vec<Particle> = (0..100)
            .map(|i| Particle {
                position: Vector([i as f32, 0.0, 1.0]),
                mass: (i % 3) as f32,
                velocity: Vector([1.0, 2.0, 0.0]),
                id: i,
            })
            .collect();
        let buffer = device.buffer_from(&before).unwrap();
        device.run(step(&buffer, 0.5), 100).unwrap();
        for (after, before) in buffer.read().unwrap().iter().zip(&before) {
            let velocity_y = if before.mass > 1.0 { -3.0 } else { 2.0 };
            assert_eq!(after.velocity, Vector([1.0, velocity_y, 0.0]));
            assert_eq!(after.position, Vector([before.position.0[0] + 0.5, velocity_y * 0.5, 1.0]));
            assert_eq!(after.id, before.id + 1);
        }
    });
}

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
fn through_pointer(node: Pointer<Node>, out: &mut [u32]) {
    let mut at = node;
    let mut sum = 0u32;
    for _ in 0..8 {
        let node = unsafe { at.view(1) };
        sum += node[0].value;
        at = node[0].next;
    }
    out[Global::id().x] = sum;
}

#[derive(Clone, Copy, KernelType)]
#[repr(C)]
struct Node {
    next: Pointer<Node>,
    value: u32,
    padding: u32,
}

#[test]
fn pointers_in_memory() {
    Devices::each(|device| {
        let nodes = device.buffer::<Node>(8).unwrap();
        let list: Vec<Node> = (0..8usize)
            .map(|i| Node { next: nodes.slice((i + 3) % 8..).pointer(), value: 1 << i, padding: 0 })
            .collect();
        nodes.write(&list).unwrap();
        let out = device.buffer::<u32>(3).unwrap();
        let mut kernel = through_pointer(nodes.pointer(), &out);
        kernel.uses(&nodes, Access::Read);
        device.run(kernel, 3).unwrap();
        assert_eq!(out.read().unwrap(), [255; 3]);
    });
}

#[kernel]
fn powers<T: Integer>(out: &mut [T], #[constant] exponent: u32) {
    let i = Global::id().x;
    let mut value = 1u32.constant().cast::<T>();
    #[unroll]
    for _ in 0..exponent {
        value *= i.cast::<T>();
    }
    out[i] = value;
}

#[test]
fn constants_and_generics_make_different_kernels() {
    Devices::each(|device| {
        let wide = device.buffer::<u32>(50).unwrap();
        let narrow = device.buffer::<u8>(50).unwrap();
        device.run(powers(&wide, 2), 50).unwrap();
        assert_eq!(wide.read().unwrap(), (0..50).map(|i| i * i).collect::<Vec<u32>>());
        device.run(powers(&wide, 3), 50).unwrap();
        assert_eq!(wide.read().unwrap(), (0..50).map(|i| i * i * i).collect::<Vec<u32>>());
        device.run(powers(&narrow, 3), 50).unwrap();
        assert_eq!(narrow.read().unwrap(), (0..50u32).map(|i| (i * i * i) as u8).collect::<Vec<u8>>());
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

#[kernel(workgroup = 16)]
fn mark(out: &mut [u32]) {
    out[Global::id().x].atomic_add(1);
}

#[test]
fn indirect_dispatch() {
    Devices::each(|device| {
        let size = device.buffer_from(&[0u32; 4]).unwrap();
        let out = device.buffer_from(&[0u32; 200]).unwrap();
        let mut commands = device.commands();
        commands.dispatch(write_size(&size), 1).unwrap();
        commands.dispatch(mark(&out), Dispatch::Indirect(size.clone())).unwrap();
        commands.submit().unwrap().wait().unwrap();
        let out = out.read().unwrap();
        assert!(out[..80].iter().all(|v| *v == 1) && out[80..].iter().all(|v| *v == 0), "{out:?}");
    });
}

#[test]
fn mistakes_are_errors() {
    Devices::each(|device| {
        assert!(matches!(device.buffer::<f32>(0), Err(mibri::Error::Invalid(_))));
        let small = device.buffer::<f32>(4).unwrap();
        let large = device.buffer::<f32>(8).unwrap();
        assert!(device.commands().copy(&large, &small).is_err());
        assert!(device.commands().write(&small, &[0.0; 5]).is_err());
        assert!(device.commands().copy(&large.slice(..4), &large.slice(2..6)).is_err());
    });
}

#[kernel(workgroup = 32)]
fn sums_of_halves(values: &[f16], out: &mut [f16], doubles: &mut [f32]) {
    let i = Global::id().x;
    let sum = Subgroup::add(values[i] * (0.1 as f16));
    out[i] = sum;
    // Whether all lanes have the same.
    doubles[i] = Subgroup::max(sum as f32) - Subgroup::min(sum as f32);
}

/// All lanes of a subgroup get one sum, whatever the target computes halves with.
#[test]
fn lanes_agree_about_sums_of_halves() {
    Devices::each(|device| {
        let values: Vec<f16> = (0..32).map(|i| f16::from_f32(i as f32 * 0.37 + 0.01)).collect();
        let (values, out) = (device.buffer_from(&values).unwrap(), device.buffer::<f16>(32).unwrap());
        let differences = device.buffer::<f32>(32).unwrap();
        device.run(sums_of_halves(&values, &out, &differences), 32).unwrap();
        assert_eq!(differences.read().unwrap(), [0.0; 32]);
    });
}

#[kernel(workgroup = 64)]
fn sums_of_products(values: &[f32], differences: &mut [f32]) {
    let i = Global::id().x;
    let sum = Subgroup::add(values[i] * 0.1);
    differences[i] = Subgroup::max(sum) - Subgroup::min(sum);
}

/// The product may be a part of the sum, but then for every lane.
#[test]
fn lanes_agree_about_sums_of_products() {
    Devices::each(|device| {
        // (Most sums hide it.)
        let values: Vec<f32> = (0..4096).map(|i| i as f32 * 0.37 + 0.01).collect();
        let (values, differences) = (device.buffer_from(&values).unwrap(), device.buffer::<f32>(4096).unwrap());
        device.run(sums_of_products(&values, &differences), 4096).unwrap();
        assert_eq!(differences.read().unwrap(), [0.0; 4096]);
    });
}

/// Copies of any bytes, right after a kernel and by themselves.
#[test]
fn copies_begin_and_end_at_any_byte() {
    Devices::each(|device| {
        const LENGTH: usize = 3_000_001;
        let values: Vec<u8> = (0..LENGTH).map(|i| (i * 7 % 251) as u8).collect();
        let from = device.buffer_from(&values).unwrap();
        let marks = device.buffer::<u32>(8).unwrap();
        for (start, to, length) in [(0, 0, LENGTH), (1, 0, 5), (3, 5, LENGTH - 100), (4, 8, 1_000_003), (2, 2, 4096)] {
            for after_kernel in [true, false] {
                let copy = device.buffer_from(&vec![255u8; LENGTH]).unwrap();
                let mut commands = device.commands();
                if after_kernel {
                    commands.dispatch(mark(&marks), 8).unwrap();
                }
                commands.copy(&from.slice(start..start + length), &copy.slice(to..to + length)).unwrap();
                commands.submit().unwrap();
                let copy = copy.read().unwrap();
                assert!(copy[to..to + length] == values[start..start + length], "{start} {to} {length}");
                assert!(
                    copy[..to].iter().chain(&copy[to + length..]).all(|byte| *byte == 255),
                    "{start} {to} {length}"
                );
            }
        }
    });
}

#[kernel(workgroup = 8)]
fn only_constants(out: &mut [u32]) {
    // SAFETY: the buffer has two elements.
    unsafe { Language::unchecked(|| out[0] = 7) };
    Group::barrier();
}

#[kernel(workgroup = 8)]
fn unreachable_barrier(out: &mut [u32]) {
    let i = Global::id().x;
    out[i] = i + 5;
    return;
    #[allow(unreachable_code)]
    Group::barrier();
}

/// What is done before a barrier is done, also if nothing of it is needed afterwards.
#[test]
fn barriers_need_nothing_to_wait_with() {
    Devices::each(|device| {
        let out = device.buffer_from(&[1u32, 2]).unwrap();
        device.run(only_constants(&out), 8).unwrap();
        assert_eq!(out.read().unwrap(), [7, 2]);
        let out = device.buffer::<u32>(8).unwrap();
        device.run(unreachable_barrier(&out), 8).unwrap();
        assert_eq!(out.read().unwrap(), [5, 6, 7, 8, 9, 10, 11, 12]);
    });
}

/// Values and variables that are computed, changed and read on different sides of barriers, in
/// loops and around them.
#[kernel(workgroup = 8)]
fn across_barriers(out: &mut [u32]) {
    let shared = Group::shared::<u32>(8);
    let (i, local) = (Global::id().x, Local::index());
    let early = i * 3;
    let dead = i * 100 + 1;
    let mut sum = dead ^ (i * 100 + 1);
    let mut late = 0u32;
    let mut carried = i;
    for round in 0..3 {
        let before = i + round;
        shared[local] = carried;
        Group::barrier();
        // `carried` comes from the round before, `before` from this one.
        sum += shared[(local + 1) % 8] + before;
        carried += early;
        Group::barrier();
        if round == 1 {
            late = sum;
        }
    }
    Group::barrier();
    out[i] = sum + late * 1000 + early;
}

#[test]
fn values_outlive_barriers() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(16).unwrap();
        device.run(across_barriers(&out), 16).unwrap();
        let expected = |i: u32| {
            let next = i / 8 * 8 + (i % 8 + 1) % 8;
            let (mut sum, mut late) = (0, 0);
            for round in 0..3 {
                sum += next + next * 3 * round + i + round;
                late = if round == 1 { sum } else { late };
            }
            sum + late * 1000 + i * 3
        };
        assert_eq!(out.read().unwrap(), (0..16).map(expected).collect::<Vec<_>>());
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
