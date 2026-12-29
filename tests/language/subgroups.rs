//! What the lanes of a subgroup do together. (`tests/scalars` has every type.)

use super::*;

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
fn shuffled(values: &[u32], out: &mut [u32]) {
    let i = Global::id().x;
    out[i] = Subgroup::shuffle(values[i], 3u32);
}

#[test]
fn shuffles_from_a_constant_lane() {
    Devices::each(|device| {
        let values: Vec<u32> = (0..256).map(|i| i * 3 + 1).collect();
        let out = device.buffer::<u32>(256).unwrap();
        device.run(shuffled(&device.buffer_from(&values).unwrap(), &out), 256).unwrap();
        let lanes = device.info().subgroup_size;
        let expected: Vec<u32> = (0..256).map(|i| values[(i / lanes * lanes + 3) as usize]).collect();
        assert_eq!(out.read().unwrap(), expected);
    });
}

#[kernel(workgroup = 6)]
fn small_group(out: &mut [u64], halves: &mut [f16]) {
    let i = Global::id().x;
    let value = (i + 1) as u64;
    out[i * 3] = Subgroup::add(value);
    out[i * 3 + 1] = Subgroup::max(value);
    out[i * 3 + 2] = Subgroup::inclusive_add(value);
    halves[i] = Subgroup::min(value as f16);
}

/// Lanes that do not exist take no part.
#[test]
fn subgroups_can_have_missing_lanes() {
    Devices::each(|device| {
        if device.info().subgroup_size < 6 {
            return;
        }
        let out = device.buffer::<u64>(18).unwrap();
        let halves = device.buffer::<f16>(6).unwrap();
        device.run(small_group(&out, &halves), 6).unwrap();
        let expected: Vec<u64> = (1..=6).flat_map(|i| [21, 6, i * (i + 1) / 2]).collect();
        assert_eq!(out.read().unwrap(), expected);
        assert_eq!(halves.read().unwrap(), [f16::ONE; 6]);
    });
}

#[kernel(workgroup = 5)]
fn extremes(values: &[f32], out: &mut [f32]) {
    let i = Global::id().x;
    out[i * 2] = Subgroup::min(values[i]);
    out[i * 2 + 1] = Subgroup::max(values[i]);
}

/// Lanes that do not exist add nothing, not even where there is no number.
#[test]
fn extremes_of_no_numbers() {
    Devices::each(|device| {
        let values = device.buffer_from(&[f32::NAN; 5]).unwrap();
        let out = device.buffer_from(&[0f32; 10]).unwrap();
        device.run(extremes(&values, &out), 5).unwrap();
        let result = out.read().unwrap();
        // (SPIR-V does not say what becomes of a NaN here.)
        if device.info().backend == BackendKind::Vulkan {
            return;
        }
        assert!(result.iter().all(|value| value.is_nan()), "{result:?}");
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
