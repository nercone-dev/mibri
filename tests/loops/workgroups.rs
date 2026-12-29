//! Invocations that run in rows: where they are, also in workgroups smaller than a row, and that each starts anew.

use super::*;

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
