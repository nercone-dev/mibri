//! Literals, and constants that make a kernel of their own.

use super::*;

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

#[allow(clippy::excessive_precision)]
#[kernel]
fn literals(out: &mut [f32]) {
    let typed: f32 = 1.00000017881393432617187499;
    out[0] = typed;
    out[1] = -1.00000017881393432617187499;
    out[2] = 0.1;
}

/// Literals are the nearest number of their own type.
#[test]
#[allow(clippy::excessive_precision)]
fn literals_are_rounded_once() {
    Devices::each(|device| {
        let out = device.buffer::<f32>(3).unwrap();
        device.run(literals(&out), 1).unwrap();
        let expected = [1.00000017881393432617187499f32, -1.00000017881393432617187499, 0.1];
        assert_eq!(out.read().unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(), expected.map(f32::to_bits));
    });
}

#[kernel]
fn folded_double(values: &mut [f32]) {
    let third: f64 = 0.25;
    let i = Global::id().x;
    values[i] = values[i] * (third as f32);
}

/// Types that only constants had are no reason to refuse a kernel.
#[test]
fn constants_of_doubles_need_no_doubles() {
    Devices::each(|device| {
        let values = device.buffer_from(&[8.0f32]).unwrap();
        device.run(folded_double(&values), 1).unwrap();
        assert_eq!(values.read().unwrap(), [2.0]);
    });
}

#[kernel]
fn large_literals(out: &mut [u64], halves: &mut [f16], #[constant] number: f64, #[constant] step: Option<u32>) {
    out[0] = 3_000_000_000 as u64;
    out[1] = 0xFFFF_FFFF_FFFF as u64;
    // No such element.
    out[3_000_000_000] = 1;
    if let Some(step) = host!(step) {
        out[2] = step as u64;
    }
    halves[0] = number as f16;
}

/// Literals have the type they are cast to, and conversions to halves round once.
#[test]
fn constants_are_what_they_are_in_rust() {
    // A little more than the middle of two halves: by way of an `f32` it is the middle.
    let number = 1.0 + 2f64.powi(-11) + 2f64.powi(-40);
    Devices::each(|device| {
        let (out, halves) = (device.buffer_from(&[0u64; 3]).unwrap(), device.buffer::<f16>(1).unwrap());
        device.run(large_literals(&out, &halves, number, Some(7)), 1).unwrap();
        assert_eq!(out.read().unwrap(), [3_000_000_000, 0xFFFF_FFFF_FFFF, 7]);
        assert_eq!(halves.read().unwrap()[0].to_bits(), 0x3C01);
    });
}
