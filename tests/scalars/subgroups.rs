//! What the lanes of a subgroup compute together.

use super::*;

#[kernel(workgroup = 64)]
fn together<T: Number>(values: &[T], out: &mut [T], lanes: &mut [UInt2]) {
    let i = Global::id().x;
    let value = values[i];
    let at = i * 6;
    out[at] = Subgroup::add(value);
    out[at + 1] = Subgroup::mul(value);
    out[at + 2] = Subgroup::min(value);
    out[at + 3] = Subgroup::max(value);
    out[at + 4] = Subgroup::inclusive_add(value);
    out[at + 5] = Subgroup::exclusive_add(value);
    lanes[i] = uint2(Group::id().x * 64 + Subgroup::id(), Subgroup::lane());
}

/// Lanes put numbers of every type together, which wrap as others do.
#[test]
fn subgroups_of_every_type() {
    fn check<T: Number + PartialEq + PartialOrd + Debug>(
        device: &Device,
        make: impl Fn(u32) -> T,
        add: fn(T, T) -> T,
        mul: fn(T, T) -> T,
    ) {
        const COUNT: usize = 256;
        let values: Vec<T> = (0..COUNT as u32).map(make).collect();
        let given = device.buffer_from(&values).unwrap();
        let (out, lanes) = (device.buffer::<T>(COUNT * 6).unwrap(), device.buffer::<UInt2>(COUNT).unwrap());
        device.run(together(&given, &out, &lanes), COUNT as u32).unwrap();
        let (out, lanes) = (out.read().unwrap(), &lanes.read().unwrap());
        for i in 0..COUNT {
            // Which invocations are in a subgroup is up to the device.
            let mut own: Vec<usize> = (0..COUNT).filter(|other| lanes[*other].0[0] == lanes[i].0[0]).collect();
            own.sort_by_key(|other| lanes[*other].0[1]);
            let own_values = || own.iter().map(|other| values[*other]);
            let below =
                |last: u32| own.iter().filter(move |other| lanes[**other].0[1] < last).map(|other| values[*other]);
            let lane = lanes[i].0[1];
            let zero = T::from_f64(0.0);
            let expected = [
                own_values().reduce(add).unwrap(),
                own_values().reduce(mul).unwrap(),
                own_values().reduce(|a, b| if b < a { b } else { a }).unwrap(),
                own_values().reduce(|a, b| if b > a { b } else { a }).unwrap(),
                below(lane + 1).fold(zero, add),
                below(lane).fold(zero, add),
            ];
            assert_eq!(out[i * 6..][..6], expected, "{:?}: invocation {i}", T::SCALAR);
        }
    }
    Devices::each(|device| {
        macro_rules! integers {
            ($($type:ty),*) => {
                $(check::<$type>(
                    device,
                    |i| (i as $type).wrapping_mul(37).wrapping_add(11) | 1,
                    <$type>::wrapping_add,
                    <$type>::wrapping_mul,
                );)*
            };
        }
        integers!(i8, u8, i16, u16, i32, u32, i64, u64);
        // Small whole numbers, so that the order of sums and products does not count.
        let small = |i: u32| if i.is_multiple_of(9) { -2.0 } else { 1.0 };
        check::<f32>(device, |i| small(i) as f32, |a, b| a + b, |a, b| a * b);
        check::<f16>(device, |i| f16::from_f64(small(i)), |a, b| a + b, |a, b| a * b);
        if device.info().float64 {
            check::<f64>(device, small, |a, b| a + b, |a, b| a * b);
        }
    });
}
