//! Casts between all types.

use super::*;

#[kernel]
fn conversions<From: Number, To: Number>(from: &[From], to: &mut [To]) {
    let i = Global::id().x;
    to[i] = from[i].cast::<To>();
}

/// Converts on the device and compares with `as`.
fn check_cast<A: Number + Element + Debug, B: Number + Element + Debug>(
    device: &Device,
    values: &[A],
    cast: impl Fn(A) -> B,
) {
    let from = device.buffer_from(values).unwrap();
    let to = device.buffer::<B>(values.len()).unwrap();
    device.run(conversions(&from, &to), values.len() as u32).unwrap();
    for (from, to) in values.iter().zip(to.read().unwrap()) {
        let expected = cast(*from);
        let (from_name, to_name) = (std::any::type_name::<A>(), std::any::type_name::<B>());
        let is_nan = |value: &B| value.partial_cmp(value).is_none();
        let both_nan = is_nan(&expected) && is_nan(&to);
        assert!(to == expected || both_nan, "{from:?}: {from_name} as {to_name} is {expected:?}, not {to:?}");
    }
}

macro_rules! check_casts {
    ($device:ident $from:ident $values:ident: $($to:ident)*) => {
        $(check_cast::<$from, $to>($device, &$values, |v| v as $to);)*
        check_cast::<$from, f16>($device, &$values, |v| {
            // One rounding for what fits in f32 and two as documented for the
            // rest.
            f16::from_f32(v as f32)
        });
    };
}

macro_rules! check_integer_casts {
    ($($name:ident $from:ident;)*) => {
        $(
            #[test]
            fn $name() {
                let mut values: Vec<$from> = vec![0, 1, 2, 5, 127, $from::MIN, $from::MAX, $from::MAX / 3];
                values.extend([1000u64, 65535, 65537, 16_777_217, 0x8000_0001, 1 << 40, u64::MAX - 5].map(|v| v as $from));
                values.extend([(-1i64) as $from, (-300i64) as $from, (-70_000i64) as $from]);
                Devices::each(|device| {
                    check_casts!(device $from values: i8 u8 i16 u16 i32 u32 i64 u64 f32);
                    if device.info().float64 {
                        check_cast::<$from, f64>(device, &values, |v| v as f64);
                    }
                });
            }
        )*
    };
}

check_integer_casts! {
    casts_from_i8 i8;
    casts_from_u8 u8;
    casts_from_i16 i16;
    casts_from_u16 u16;
    casts_from_i32 i32;
    casts_from_u32 u32;
    casts_from_i64 i64;
    casts_from_u64 u64;
}

const FLOATS: [f64; 40] = [
    0.0,
    -0.0,
    0.5,
    -0.5,
    0.99,
    1.0,
    -1.0,
    1.5,
    2.5,
    -2.5,
    3.7,
    -3.7,
    126.9,
    127.0,
    128.0,
    -128.0,
    -129.0,
    255.0,
    256.0,
    32767.4,
    32768.0,
    -32769.0,
    65504.0,
    65519.0,
    65520.0,
    65536.0,
    2147483520.0,
    2147483648.0,
    -2147483648.0,
    4294967040.0,
    4294967296.0,
    1.0e19,
    -1.0e19,
    9.223372036854775e18,
    1.0e30,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    6.0e-8,
    6.1e-5,
];

#[test]
fn casts_from_f32() {
    let values: Vec<f32> = FLOATS.iter().map(|v| *v as f32).collect();
    Devices::each(|device| {
        check_casts!(device f32 values: i8 u8 i16 u16 i32 u32 i64 u64);
        if device.info().float64 {
            check_cast::<f32, f64>(device, &values, |v| v as f64);
        }
    });
}

#[test]
fn casts_from_f64() {
    Devices::each(|device| {
        if device.info().float64 {
            check_casts!(device f64 FLOATS: i8 u8 i16 u16 i32 u32 i64 u64 f32);
        }
    });
}

/// Every half can be told from every other, so all of them are tried.
#[test]
fn casts_from_f16() {
    let values: Vec<f16> = (0..=u16::MAX).map(f16::from_bits).collect();
    Devices::each(|device| {
        check_cast::<f16, f32>(device, &values, f16::to_f32);
        check_cast::<f16, i32>(device, &values, |v| v.to_f32() as i32);
        check_cast::<f16, u8>(device, &values, |v| v.to_f32() as u8);
        check_cast::<f16, i64>(device, &values, |v| v.to_f32() as i64);
        check_cast::<f16, f16>(device, &values, |v| v);
    });
}

#[test]
fn rounding_to_f16() {
    // Around every half: itself, the middle to the next, and both sides of it.
    let values: Vec<f32> = (0..0x7c00u16)
        .flat_map(|bits| {
            let (here, next) = (f16::from_bits(bits).to_f32(), f16::from_bits(bits + 1).to_f32());
            let middle = if next.is_infinite() { 65520.0 } else { (here + next) / 2.0 };
            let around = [middle, f32::from_bits(middle.to_bits() - 1), f32::from_bits(middle.to_bits() + 1)];
            around.into_iter().flat_map(|v| [v, -v])
        })
        .collect();
    Devices::each(|device| check_cast::<f32, f16>(device, &values, f16::from_f32));
}

#[kernel]
fn thirds(numbers: &[f16], third: f16, out: &mut [f32], whole: &mut [i32]) {
    let i = Global::id().x;
    let mut products = [third; 4];
    products[i & 3] = numbers[i] * third;
    out[i] = products[i & 3] as f32;
    whole[i] = (numbers[i] * third) as i32;
}

/// A half is rounded when it becomes something else, also where it is computed
/// with more digits.
#[test]
fn halves_are_rounded_before_conversions() {
    Devices::each(|device| {
        let numbers: Vec<f16> = (1..200).map(|i| f16::from_f32(i as f32)).collect();
        let (out, whole) = (device.buffer(numbers.len()).unwrap(), device.buffer(numbers.len()).unwrap());
        let input = device.buffer_from(&numbers).unwrap();
        let third = f16::from_f32(1.0 / 3.0);
        device.run(thirds(&input, third, &out, &whole), numbers.len() as u32).unwrap();
        for ((x, out), whole) in numbers.iter().zip(out.read().unwrap()).zip(whole.read().unwrap()) {
            // The product of two halves is exact in `f32`.
            let expected = f16::from_f32(x.to_f32() * third.to_f32()).to_f32();
            assert_eq!((out, whole), (expected, expected as i32), "{x}");
        }
    });
}

#[kernel]
fn long_to_half(numbers: &[i64], signed: &mut [f16], unsigned: &mut [f16]) {
    let i = Global::id().x;
    signed[i] = numbers[i] as f16;
    unsigned[i] = (numbers[i] as u64) as f16;
}

#[test]
fn long_integers_to_halves() {
    Devices::each(|device| {
        let near = (65400..65600i64).chain(2040..2060).chain([0, 1, 1 << 24, (1 << 40) + 1, i64::MAX]);
        let numbers: Vec<i64> = near.flat_map(|n| [n, -n]).collect();
        let (signed, unsigned) = (device.buffer(numbers.len()).unwrap(), device.buffer(numbers.len()).unwrap());
        let input = device.buffer_from(&numbers).unwrap();
        device.run(long_to_half(&input, &signed, &unsigned), numbers.len() as u32).unwrap();
        for ((n, signed), unsigned) in numbers.iter().zip(signed.read().unwrap()).zip(unsigned.read().unwrap()) {
            // Everything a half can tell apart is exact in `f64`.
            assert_eq!(signed, f16::from_f64(*n as f64), "{n}");
            assert_eq!(unsigned, f16::from_f64(*n as u64 as f64), "{n}");
        }
    });
}

#[kernel]
fn halves(out: &mut [f16]) {
    let i = Global::id().x;
    out[i] = out[i] * (1.5 as f16) + (0.25f32 as f16);
}

#[test]
fn constants_of_halves() {
    Devices::each(|device| {
        let out = device.buffer_from(&[f16::from_f32(2.0)]).unwrap();
        device.run(halves(&out), 1).unwrap();
        assert_eq!(out.read().unwrap(), [f16::from_f32(3.25)]);
    });
}

#[kernel]
fn doubles_to_halves(values: &[f64], out: &mut [u16]) {
    let i = Global::id().x;
    out[i] = (values[i] as f16).bitcast::<u16>();
}

/// Conversions round once: to the nearest, not to the nearest of the nearest
/// `f32`.
#[test]
fn halves_of_doubles_are_rounded_once() {
    let small = 2f64.powi(-40);
    let cases = [
        (1.0 + 2f64.powi(-11) + small, 0x3c01),
        (1.0 + 2f64.powi(-11) - small, 0x3c00),
        (1.0 + 2f64.powi(-11), 0x3c00),
        (1.0 + 3.0 * 2f64.powi(-11) - small, 0x3c01),
        (-1.0 - 2f64.powi(-11) - small, 0xbc01),
        (65519.99999999, 0x7bff),
        (65520.0, 0x7c00),
        (f64::MAX, 0x7c00),
        (2f64.powi(-25), 0x0000),
        (2f64.powi(-25) + 2f64.powi(-60), 0x0001),
        (1.0e-300, 0x0000),
        (0.0, 0x0000),
        (f64::NEG_INFINITY, 0xfc00),
    ];
    for (value, bits) in cases {
        assert_eq!(f16::from_bits(bits), <f16 as Number>::from_f64(value), "{value:e} on the host");
    }
    Devices::each(|device| {
        // Without `f16` of its own a Vulkan device goes by way of `f32`.
        if !device.info().float64 || !device.info().float16 || !Devices::is_exact(device) {
            return;
        }
        let values = device.buffer_from(&cases.map(|(value, _)| value)).unwrap();
        let out = device.buffer::<u16>(cases.len()).unwrap();
        device.run(doubles_to_halves(&values, &out), cases.len() as u32).unwrap();
        for ((value, bits), found) in cases.iter().zip(out.read().unwrap()) {
            assert_eq!(found, *bits, "{value:e}");
        }
    });
}

/// Numbers between ends that are known when the kernel is compiled, which engines may convert
/// without asking whether they fit.
#[kernel]
fn bounded_conversions<To: Number>(from: &[f32], to: &mut [To], halves: &mut [To], #[constant] ends: [f32; 2]) {
    let i = Global::id().x;
    let [least, most] = host!(ends);
    let x = from[i].clamp(least, most);
    to[i] = Language::precise(|| x * 1.5 - 0.25).cast::<To>();
    halves[i] = (x as f16).cast::<To>();
}

fn check_bounded<To: Number + Element + Debug>(device: &Device, values: &[f32], ends: [f32; 2], cast: fn(f32) -> To) {
    let from = device.buffer_from(values).unwrap();
    let [to, halves] = [(); 2].map(|()| device.buffer::<To>(values.len()).unwrap());
    device.run(bounded_conversions(&from, &to, &halves, ends), values.len() as u32).unwrap();
    let (to, halves) = (to.read().unwrap(), halves.read().unwrap());
    for ((from, to), half) in values.iter().zip(to).zip(halves) {
        // (As documented, a NaN gives the lower limit.)
        let x = if from.is_nan() { ends[0] } else { from.clamp(ends[0], ends[1]) };
        let name = std::any::type_name::<To>();
        assert_eq!(to, cast(x * 1.5 - 0.25), "{from:?} within {ends:?} as {name}");
        assert_eq!(half, cast(f16::from_f32(x).to_f32()), "{from:?} within {ends:?} as a half as {name}");
    }
}

#[test]
fn casts_of_numbers_with_known_ends() {
    let mut values: Vec<f32> = FLOATS.iter().map(|value| *value as f32).collect();
    values.extend((-40..300).map(|i| i as f32 * 0.4999));
    values.extend([f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 170.16, 170.17, 255.9, 254.99, -0.4, 3e9]);
    Devices::each(|device| {
        for ends in [
            [0.0f32, 1.0],
            [0.0, 170.16],
            [0.0, 170.17],
            [0.0, 255.9],
            [-0.5, 127.0],
            [-100.0, 100.0],
            [0.0, 2147483648.0],
            [0.0, 4e9],
            [-2147483648.0, 1.4e9],
        ] {
            check_bounded::<u8>(device, &values, ends, |x| x as u8);
            check_bounded::<i8>(device, &values, ends, |x| x as i8);
            check_bounded::<u16>(device, &values, ends, |x| x as u16);
            check_bounded::<i32>(device, &values, ends, |x| x as i32);
            check_bounded::<u32>(device, &values, ends, |x| x as u32);
        }
    });
}
