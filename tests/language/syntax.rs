//! What the macros make of names, macros, `cfg`, the order of evaluation and code of the host.

use super::*;

macro_rules! constant_kernels {
    ($($name:ident $value:literal;)*) => {
        $(
            #[kernel]
            fn $name(out: &mut [u32]) {
                out[0] = $value;
            }
        )*
    };
}

constant_kernels! {
    one 1;
    two 2;
}

#[test]
fn kernels_of_one_macro_are_different_programs() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(1).unwrap();
        for (kernel, value) in [(one(&out), 1), (two(&out), 2)] {
            device.run(kernel, 1).unwrap();
            assert_eq!(out.read().unwrap(), [value]);
        }
    });
}

macro_rules! typed_kernel {
    ($name:ident, $type:ty, $slice:ty, $range:expr) => {
        #[kernel]
        fn $name(values: $slice) {
            let mut sum: $type = 0.0;
            for i in $range {
                sum += values[i];
            }
            values[Global::id().x] = sum;
        }
    };
}

typed_kernel!(sum_of_four, f32, &mut [f32], 0..4u32);

/// Types and ranges that come out of a macro are what they look like.
#[test]
fn macros_can_write_kernels() {
    Devices::each(|device| {
        let values = device.buffer_from(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        device.run(sum_of_four(&values), 1).unwrap();
        assert_eq!(values.read().unwrap()[0], 10.0);
    });
}

/// The names are ones that generated code could use too.
#[kernel]
fn names(place: u32, invocation: u32, out: &mut [u32]) {
    let mut target = 10u32;
    target += place;
    let value = target;
    let right = value + invocation;
    let result = right * 2;
    out[0] = target;
    out[1] = result;
}

#[test]
fn names_of_the_user_are_kept_apart() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(2).unwrap();
        device.run(names(3, 4, &out), 1).unwrap();
        assert_eq!(out.read().unwrap(), [13, 34]);
    });
}

#[kernel]
#[allow(unexpected_cfgs)]
fn conditional(out: &mut [u32]) {
    let mut sum = 0u32;
    #[cfg(any())]
    {
        sum += 1;
    }
    #[cfg(test)]
    {
        sum += 2;
    }
    #[cfg(any())]
    for i in 0..4 {
        sum += 4 + i;
    }
    #[cfg(test)]
    let more = 8u32;
    out[0] = sum + more;
}

#[test]
fn cfg_removes_statements() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(1).unwrap();
        device.run(conditional(&out), 1).unwrap();
        assert_eq!(out.read().unwrap(), [10]);
    });
}

macro_rules! put {
    ($out:expr, $value:expr) => {
        Variable::set(&$out.at(0u32), $value)
    };
}

#[kernel]
fn left_out(out: &mut [u32]) {
    put! { out, 1u32 }
    #[cfg(any())]
    put! { out, 2u32 }
}

#[test]
fn what_is_configured_away_is_not_there() {
    Devices::each(|device| {
        let out = device.buffer_from(&[0u32]).unwrap();
        device.run(left_out(&out), 1).unwrap();
        assert_eq!(out.read().unwrap(), [1]);
    });
}

#[function]
fn next(i: &mut u32) -> u32 {
    *i += 1;
    *i * 10
}

#[kernel]
fn order(out: &mut [u32]) {
    let mut i = 0u32;
    out[i] = next(&mut i);
    out[i] += next(&mut i);
}

#[test]
fn the_right_side_is_computed_first() {
    fn next(i: &mut usize) -> u32 {
        *i += 1;
        *i as u32 * 10
    }
    let mut expected = [0u32; 4];
    let mut i = 0;
    let value = next(&mut i);
    expected[i] = value;
    let value = next(&mut i);
    expected[i] += value;
    Devices::each(|device| {
        let out = device.buffer_from(&[0u32; 4]).unwrap();
        device.run(order(&out), 1).unwrap();
        assert_eq!(out.read().unwrap(), expected);
    });
}

struct Settings {
    x: Option<u32>,
    list: [Option<u32>; 2],
}

/// Named as code that the macros write could be.
#[derive(Clone, Copy, Debug, PartialEq, KernelType)]
#[repr(C)]
struct Counterpart {
    value: i64,
}

#[kernel]
fn of_the_host(out: &mut [Counterpart], #[constant] first: Option<u32>, #[constant] second: Option<u32>) {
    let settings = host!(Settings { x: first, list: [None, second] });
    if let Some(x) = settings.x {
        out[0] = Counterpart { value: x as i64 };
    }
    if let Some(x) = settings.list[1]
        && host!(settings.x) == Some(4)
    {
        out[1] = Counterpart { value: x as i64 };
    }
    out[2] = Counterpart { value: -9_223_372_036_854_775_808 as i64 };
}

#[test]
fn conditions_on_the_host_are_plain_rust() {
    Devices::each(|device| {
        let out = device.buffer_from(&[Counterpart { value: 0 }; 3]).unwrap();
        device.run(of_the_host(&out, Some(4), Some(5)), 1).unwrap();
        let found: Vec<i64> = out.read().unwrap().iter().map(|element| element.value).collect();
        assert_eq!(found, [4, 5, i64::MIN]);
    });
}
