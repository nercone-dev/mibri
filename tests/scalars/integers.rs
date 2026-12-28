//! Arithmetic of integers and `bool`.

use super::*;

const INTEGER_RESULTS: usize = 16;

/// Divides what the kernel is compiled for by numbers that were shorter.
macro_rules! divisions {
    ($($name:ident: $type:ty;)*) => {
        $(
            #[kernel]
            fn $name(
                #[constant] dividends: [$type; 5],
                divisors: &[u32],
                quotients: &mut [$type],
                remainders: &mut [$type],
            ) {
                let i = Global::id().x;
                let divisor = divisors[i] as $type;
                #[unroll]
                for (n, dividend) in dividends.into_iter().enumerate() {
                    let at = i * 5 + n as u32;
                    quotients[at] = dividend.constant() / divisor;
                    remainders[at] = dividend.constant() % divisor;
                }
            }
        )*
    };
}

#[kernel]
fn integers<T: Integer>(a: &[T], b: &[T], out: &mut [T]) {
    let i = Global::id().x;
    let (a, b) = (a[i], b[i]);
    let at = i * 16;
    out[at] = a + b;
    out[at + 1] = a - b;
    out[at + 2] = a * b;
    out[at + 3] = a / b;
    out[at + 4] = a % b;
    out[at + 5] = a & b;
    out[at + 6] = a | b;
    out[at + 7] = a ^ b;
    out[at + 8] = a << (b & T::from_f64(7.0));
    out[at + 9] = a >> (b & T::from_f64(7.0));
    out[at + 10] = a.min(b);
    out[at + 11] = a.max(b);
    out[at + 12] = -a;
    out[at + 13] = !a;
    out[at + 14] = a.abs();
    out[at + 15] = a.reverse_bits();
}

divisions! {
    divide_signed: i64;
    divide_unsigned: u64;
}

/// The same with values that all invocations share, known only when the
/// kernel runs or already when it is compiled.
#[kernel]
fn shared_integers<T: Integer>(a: T, b: T, #[constant] c: i32, out: &mut [T]) {
    let c = c.constant().cast::<T>();
    let i = Global::id().x;
    if i == 0 {
        out[0] = a + b;
        out[1] = a - b;
        out[2] = a * b;
        out[3] = a / b;
        out[4] = a % b;
        out[5] = a.min(b);
        out[6] = a / c;
        out[7] = a % c;
        out[8] = a * c;
        out[9] = a.abs();
    }
    // Divisions by a constant are rewritten, also for whole vectors.
    out[10 + i] = (a + i.cast::<T>()) / c;
    out[42 + i] = (a + i.cast::<T>()) % c;
}

#[kernel]
fn bits_and_order<T: Integer>(a: &[T], b: &[T], out: &mut [u32]) {
    let i = Global::id().x;
    let (a, b) = (a[i], b[i]);
    out[i * 4] = a.count_ones().cast::<u32>();
    out[i * 4 + 1] = a.leading_zeros().cast::<u32>();
    out[i * 4 + 2] = a.trailing_zeros().cast::<u32>();
    out[i * 4 + 3] = (a == b) as u32
        | ((a != b) as u32) << 1
        | ((a < b) as u32) << 2
        | ((a <= b) as u32) << 3
        | ((a > b) as u32) << 4
        | ((a >= b) as u32) << 5;
}

macro_rules! check_integers {
    ($($name:ident: $type:ident $abs:expr;)*) => {
        $(
            #[test]
            fn $name() {
                let mut values: Vec<$type> = vec![0, 1, 2, 3, 7, 10, 100, $type::MIN, $type::MAX, $type::MIN + 1];
                values.extend([$type::MAX - 1, $type::MAX / 2, (0x5a5a_5a5a_5a5a_5a5a_u64 as $type)]);
                values.extend([(-1i64 as $type), (-7i64 as $type), (0x1234_5678_9abc_def1_u64 as $type)]);
                let (a, b) = pairs(&values);
                Devices::each(|device| {
                    let (ab, bb) = (device.buffer_from(&a).unwrap(), device.buffer_from(&b).unwrap());
                    let out = device.buffer::<$type>(a.len() * INTEGER_RESULTS).unwrap();
                    device.run(integers(&ab, &bb, &out), a.len() as u32).unwrap();
                    let bits = device.buffer::<u32>(a.len() * 4).unwrap();
                    device.run(bits_and_order(&ab, &bb, &bits), a.len() as u32).unwrap();
                    let (out, bits) = (out.read().unwrap(), bits.read().unwrap());
                    for (i, (a, b)) in a.iter().copied().zip(b.iter().copied()).enumerate() {
                        let shift = (b & 7) as u32;
                        let expected: [$type; INTEGER_RESULTS] = [
                            a.wrapping_add(b),
                            a.wrapping_sub(b),
                            a.wrapping_mul(b),
                            if b == 0 { 0 } else { a.wrapping_div(b) },
                            if b == 0 { 0 } else { a.wrapping_rem(b) },
                            a & b,
                            a | b,
                            a ^ b,
                            a << shift,
                            a >> shift,
                            a.min(b),
                            a.max(b),
                            a.wrapping_neg(),
                            !a,
                            $abs(a),
                            a.reverse_bits(),
                        ];
                        let found = &out[i * INTEGER_RESULTS..][..INTEGER_RESULTS];
                        assert_eq!(found, expected, "{a} and {b}");
                        let order = (a == b) as u32
                            | ((a != b) as u32) << 1
                            | ((a < b) as u32) << 2
                            | ((a <= b) as u32) << 3
                            | ((a > b) as u32) << 4
                            | ((a >= b) as u32) << 5;
                        let expected = [a.count_ones(), a.leading_zeros(), a.trailing_zeros(), order];
                        assert_eq!(bits[i * 4..][..4], expected, "{a} and {b}");
                    }
                    let out = device.buffer::<$type>(74).unwrap();
                    for (a, b, c) in [
                        (100 as $type, 7 as $type, 7i32),
                        ($type::MIN, -1i64 as $type, -1),
                        ($type::MAX, 0, 3),
                        ($type::MIN, 3, 8),
                        (-77i64 as $type, 5, -5),
                        (0x1234_5678_9abc_def1_u64 as $type, 9, 10),
                        (1, 2, 0),
                    ] {
                        device.run(shared_integers(a, b, c, &out), 32).unwrap();
                        let out = out.read().unwrap();
                        let c = c as $type;
                        let div = |a: $type, b: $type| if b == 0 { 0 } else { a.wrapping_div(b) };
                        let rem = |a: $type, b: $type| if b == 0 { 0 } else { a.wrapping_rem(b) };
                        let expected = [
                            a.wrapping_add(b),
                            a.wrapping_sub(b),
                            a.wrapping_mul(b),
                            div(a, b),
                            rem(a, b),
                            a.min(b),
                            div(a, c),
                            rem(a, c),
                            a.wrapping_mul(c),
                            $abs(a),
                        ];
                        assert_eq!(out[..10], expected, "{a}, {b} and {c}");
                        for i in 0..32 {
                            let sum = a.wrapping_add(i as $type);
                            assert_eq!(out[10 + i], div(sum, c), "{sum} / {c}");
                            assert_eq!(out[42 + i], rem(sum, c), "{sum} % {c}");
                        }
                    }
                });
            }
        )*
    };
}

check_integers! {
    i8_operations: i8 i8::wrapping_abs;
    u8_operations: u8 std::convert::identity::<u8>;
    i16_operations: i16 i16::wrapping_abs;
    u16_operations: u16 std::convert::identity::<u16>;
    i32_operations: i32 i32::wrapping_abs;
    u32_operations: u32 std::convert::identity::<u32>;
    i64_operations: i64 i64::wrapping_abs;
    u64_operations: u64 std::convert::identity::<u64>;
}

#[kernel]
fn wide_products(a: &[u32], b: &[u32], out: &mut [u32]) {
    let i = Global::id().x;
    let (a, b) = (a[i], b[i]);
    out[i * 5] = a.mul_high(b);
    out[i * 5 + 1] = a.dot4_signed(b) as u32;
    out[i * 5 + 2] = a.dot4_unsigned(b);
    out[i * 5 + 3] = a.saturating_sub(b);
    out[i * 5 + 4] = a.max(1u32).div_ceil(b.max(1u32));
}

#[test]
fn products_of_words() {
    let values = [0, 1, 2, 0x7f80_ff01, 0x8080_8080, 0xffff_ffff, 0x0102_0304, 0xdead_beef, 0x7f7f_7f7f];
    let (a, b) = pairs(&values);
    Devices::each(|device| {
        let (ab, bb) = (device.buffer_from(&a).unwrap(), device.buffer_from(&b).unwrap());
        let out = device.buffer::<u32>(a.len() * 5).unwrap();
        device.run(wide_products(&ab, &bb, &out), a.len() as u32).unwrap();
        for ((a, b), found) in a.iter().zip(&b).zip(out.read().unwrap().chunks(5)) {
            let bytes = || a.to_le_bytes().into_iter().zip(b.to_le_bytes());
            let expected = [
                ((*a as u64 * *b as u64) >> 32) as u32,
                bytes().map(|(a, b)| a as i8 as i32 * b as i8 as i32).sum::<i32>() as u32,
                bytes().map(|(a, b)| a as u32 * b as u32).sum(),
                a.saturating_sub(*b),
                a.max(&1).div_ceil(*b.max(&1)),
            ];
            assert_eq!(found, expected, "{a:#x} and {b:#x}");
        }
    });
}

/// Numbers that a processor may know something about.
#[kernel]
fn masked(values: &[u32], floats: &mut [f32], dots: &mut [i32]) {
    let i = Global::id().x;
    let (a, b) = (values[i], values[values.len() - 1 - i]);
    let numbers = [a & 0x7fff_ffff, a >> 1, a >> 0, a & 0x8000_00ff, (a & 0xff) | (b & 0xff00), (a & 0xff) | b];
    #[unroll]
    for (k, number) in (0u32..).zip(numbers) {
        floats[i * 6 + k] = number as f32;
    }
    dots[i * 4] = (a & 0x7f7f_7f7f).dot4_signed(b);
    dots[i * 4 + 1] = a.dot4_signed(b & 0x0f0f_0f0f);
    dots[i * 4 + 2] = (a & 0x7f7f_7f80).dot4_signed(b);
    dots[i * 4 + 3] = ((a & 0x0f0f_0f0f) | (b & 0x7070_7070)).dot4_signed(a);
}

#[test]
fn masked_numbers_are_like_all_others() {
    let mut values = vec![0, 1, 0x7f7f_7f7f, 0x8080_8080, u32::MAX, 0x7fff_ffff, 0x8000_0000, 0x7f80_7f80, 0x0180_ff7f];
    values.extend((0..23u32).map(|i| i.wrapping_mul(0x9e37_79b9)));
    let dot4 = |a: u32, b: u32| -> i32 {
        a.to_le_bytes().into_iter().zip(b.to_le_bytes()).map(|(a, b)| a as i8 as i32 * b as i8 as i32).sum()
    };
    Devices::each(|device| {
        let length = values.len();
        let from = device.buffer_from(&values).unwrap();
        let (floats, dots) = (device.buffer::<f32>(length * 6).unwrap(), device.buffer::<i32>(length * 4).unwrap());
        device.run(masked(&from, &floats, &dots), length as u32).unwrap();
        let (floats, dots) = (floats.read().unwrap(), dots.read().unwrap());
        for (i, a) in values.iter().enumerate() {
            let b = values[length - 1 - i];
            let numbers = [a & 0x7fff_ffff, a >> 1, *a, a & 0x8000_00ff, (a & 0xff) | (b & 0xff00), (a & 0xff) | b];
            assert_eq!(floats[i * 6..][..6], numbers.map(|number| number as f32), "{a:#x} and {b:#x}");
            let products = [
                dot4(a & 0x7f7f_7f7f, b),
                dot4(*a, b & 0x0f0f_0f0f),
                dot4(a & 0x7f7f_7f80, b),
                dot4((a & 0x0f0f_0f0f) | (b & 0x7070_7070), *a),
            ];
            assert_eq!(dots[i * 4..][..4], products, "{a:#x} and {b:#x}");
        }
    });
}

#[kernel]
fn order_of_bools(values: &[u32], out: &mut [u32]) {
    let i = Global::id().x;
    let (a, b) = (values[i / 2] != 0, values[i % 2] != 0);
    let bit = |is: Expr<bool>, place: u32| is.select::<u32>(1 << place, 0);
    out[i] = bit(a < b, 0) | bit(a <= b, 1) | bit(a > b, 2) | bit(a >= b, 3);
}

/// `false` is less than `true`, as in Rust.
#[test]
fn bools_have_an_order() {
    Devices::each(|device| {
        let values = device.buffer_from(&[0u32, 1]).unwrap();
        let out = device.buffer::<u32>(4).unwrap();
        device.run(order_of_bools(&values, &out), 4).unwrap();
        // `<`, `<=`, `>` and `>=` from the lowest bit on, for (false, false),
        // (false, true), (true, false) and (true, true).
        let expected = [0b1010, 0b0011, 0b1100, 0b1010];
        assert_eq!(out.read().unwrap(), expected);
    });
}

#[kernel]
fn divide_large(#[constant] large: u32, out: &mut [u32]) {
    let i = Global::id().x;
    let mut hidden = [0u32; 1];
    hidden[0] = large;
    out[i * 4] = large / i;
    out[i * 4 + 1] = large % i;
    out[i * 4 + 2] = hidden[i / 1000] / i;
    out[i * 4 + 3] = hidden[i / 1000] % i;
}

/// Metal's compiler divides some numbers wrongly when it knows them.
#[test]
fn large_constants_are_divided_exactly() {
    const COUNT: u32 = 70;
    Devices::each(|device| {
        let out = device.buffer::<u32>(COUNT as usize * 4).unwrap();
        for large in [1 << 31, u32::MAX - 128, u32::MAX - 127, u32::MAX - 5, u32::MAX - 1, u32::MAX] {
            device.run(divide_large(large, &out), COUNT).unwrap();
            for (i, found) in (0u32..).zip(out.read().unwrap().chunks(4)) {
                let [quotient, rest] = [large.checked_div(i), large.checked_rem(i)].map(Option::unwrap_or_default);
                assert_eq!(found, [quotient, rest, quotient, rest], "{large} / {i}");
            }
        }
    });
}

#[kernel(workgroup = 32)]
fn index_by_remainder(#[constant] large: u32, out: &mut [u32]) {
    let mut private = [7u32; 32];
    let place = large % Local::index();
    private[place] = 1;
    out[Global::id().x] = private[place] * 100 + place;
}

/// What the builder knows of a remainder has to hold, as it leaves out checks.
#[test]
fn remainders_are_as_small_as_they_should_be() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(32).unwrap();
        device.run(index_by_remainder(u32::MAX - 127, &out), 32).unwrap();
        let expected = |i: u32| 100 + (u32::MAX - 127).checked_rem(i).unwrap_or(0);
        assert_eq!(out.read().unwrap(), (0..32).map(expected).collect::<Vec<_>>());
    });
}

/// Compilers divide what they know in other ways than what they read.
#[test]
fn known_numbers_are_divided_as_others() {
    let divisors: Vec<u32> = (1..64).chain([127, 1 << 16, (1 << 31) - 1, 1 << 31, u32::MAX]).collect();
    Devices::each(|device| {
        let given = device.buffer_from(&divisors).unwrap();
        macro_rules! check {
            ($kernel:ident, $type:ty, $dividends:expr) => {
                let dividends: [$type; 5] = $dividends;
                let count = divisors.len() * dividends.len();
                let [quotients, remainders] = [(); 2].map(|()| device.buffer::<$type>(count).unwrap());
                device.run($kernel(dividends, &given, &quotients, &remainders), divisors.len() as u32).unwrap();
                let found: Vec<_> = quotients.read().unwrap().into_iter().zip(remainders.read().unwrap()).collect();
                let results = |divisor: $type| dividends.map(|dividend| (dividend / divisor, dividend % divisor));
                let expected: Vec<_> = divisors.iter().flat_map(|divisor| results(*divisor as $type)).collect();
                assert_eq!(found, expected, "{dividends:?}");
            };
        }
        for bits in [31, 32, 33, 34, 62] {
            let near = [-200i64, -2, -1, 0, 1].map(|n| (1i64 << bits) + n);
            check!(divide_signed, i64, near);
            check!(divide_signed, i64, near.map(|n| -n));
            check!(divide_unsigned, u64, near.map(|n| n as u64));
        }
    });
}

const DIVISORS: [u32; 16] =
    [2, 3, 5, 7, 10, 31, 125, 255, 641, 65535, 1000, 65537, 1 << 20, (1 << 31) - 1, (1 << 31) + 1, u32::MAX];

#[kernel]
fn divide_by_known(values: &[u32], out: &mut [u32]) {
    let i = Global::id().x;
    let value = values[i];
    #[unroll]
    for (n, divisor) in DIVISORS.into_iter().enumerate() {
        let at = (i * DIVISORS.len() as u32 + n as u32) * 2;
        out[at] = value / divisor;
        out[at + 1] = value % divisor;
    }
}

#[test]
fn numbers_are_divided_by_known_ones() {
    let near = |n: u32| [n.wrapping_sub(1), n, n.wrapping_add(1)];
    let multiples = DIVISORS.into_iter().flat_map(|divisor| near(u32::MAX / divisor * divisor));
    let values: Vec<u32> = (0..32).flat_map(|bit| near(1 << bit)).chain(multiples).chain(near(0)).collect();
    Devices::each(|device| {
        let given = device.buffer_from(&values).unwrap();
        let out = device.buffer::<u32>(values.len() * DIVISORS.len() * 2).unwrap();
        device.run(divide_by_known(&given, &out), values.len() as u32).unwrap();
        let expected = values.iter().flat_map(|value| DIVISORS.map(|divisor| [value / divisor, value % divisor]));
        assert_eq!(out.read().unwrap(), expected.flatten().collect::<Vec<_>>());
    });
}

#[kernel]
fn narrow_bits(values: &[u32], out: &mut [u32]) {
    let i = Global::id().x;
    let (short, byte) = (values[i] as i16, values[i] as i8);
    let at = i * 8;
    out[at] = (short as i32).count_ones() as u32;
    out[at + 1] = (short as u32).leading_zeros() as u32;
    out[at + 2] = (short as i64).count_ones() as u32;
    out[at + 3] = ((values[i] << 16) as i32 >> 16).leading_zeros() as u32;
    out[at + 4] = (byte as i32).count_ones() as u32;
    out[at + 5] = (byte as i32).leading_zeros() as u32;
    out[at + 6] = (short as i32).trailing_zeros() as u32;
    out[at + 7] = (short as i32).reverse_bits() as u32;
}

/// Numbers that were made of smaller ones have all of their bits.
#[test]
fn bits_of_extended_numbers() {
    Devices::each(|device| {
        let values = [0u32, 1, 0xffff, 0x8000, 0x7fff, 0xff, 0x80, 0xfffe, 0x1234_8001];
        let given = device.buffer_from(&values).unwrap();
        let out = device.buffer::<u32>(values.len() * 8).unwrap();
        device.run(narrow_bits(&given, &out), values.len() as u32).unwrap();
        let expected = values.into_iter().flat_map(|value| {
            let (short, byte) = (value as i16, value as i8);
            [
                (short as i32).count_ones(),
                (short as u32).leading_zeros(),
                (short as i64).count_ones(),
                ((value << 16) as i32 >> 16).leading_zeros(),
                (byte as i32).count_ones(),
                (byte as i32).leading_zeros(),
                (short as i32).trailing_zeros(),
                (short as i32).reverse_bits() as u32,
            ]
        });
        assert_eq!(out.read().unwrap(), expected.collect::<Vec<_>>());
    });
}
