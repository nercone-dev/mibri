//! The remainder of floats, which is exact whatever the target's division is like.

use super::Math;
use crate::ir::Builder;
use mibri_macros::function;

/// Writes the remainder for a float type, given the type of its bits. A mantissa has its
/// `leading one` and `spare` bits above that, which is also how many digits the long division
/// can take at once. Below the last number the quotient of a division is good enough.
macro_rules! remainders {
    ($(
        $name:ident, $long:ident for $float:ident as $bits:ident:
            leading one $one:literal at $digits:literal, sign at $sign:literal, spare $spare:literal,
            divides below $close:literal;
    )*) => {
        impl Math {
            $(
                /// What is left of `x` after taking away `y` as often as it
                /// fits. The result has the sign of `x` and is exact.
                #[function]
                pub(in crate::kernel) fn $name(x: $float, y: $float) -> $float {
                    let (size, divisor) = (x.abs(), y.abs());
                    // The quotient of numbers that are not too far apart is
                    // wrong by one at most, even where a division may be off
                    // by 2.5 units in the last place.
                    let quotient = (size / divisor).trunc();
                    let left = quotient.mul_add(-divisor, size);
                    let more = (left >= divisor).select::<$float>(1.0, 0.0);
                    let less = (left < 0.0).select::<$float>(1.0, 0.0);
                    let mut result = (quotient + more - less).mul_add(-divisor, size);
                    if !host!(Builder::with(|b| b.target().exact_fma)) || !(quotient < $close) {
                        result = Math::$long(size, divisor);
                    }
                    let result = (divisor == $float::INFINITY).select::<$float>(size, result);
                    let valid = (size < $float::INFINITY) & (divisor > 0.0);
                    let result = valid.select::<$float>(result, $float::NAN);
                    (x.bitcast::<$bits>() >> $sign == 1).select::<$float>(-result, result)
                }

                /// The same digit by digit, for finite `x` and positive `y`.
                #[function]
                fn $long(x: $float, y: $float) -> $float {
                    let one = $one;
                    let (a, b) = (x.bitcast::<$bits>(), y.bitcast::<$bits>());
                    // Mantissas with their leading one, and exponents.
                    let (mut m, mut n) = (a & (one - 1), b & (one - 1));
                    let mut e = (a >> $digits) as i32;
                    let mut f = (b >> $digits) as i32;
                    if e == 0 {
                        let shift = m.leading_zeros() - $spare;
                        m = m << shift;
                        e = 1 - shift as i32;
                    } else {
                        m = m | one;
                    }
                    if f == 0 {
                        let shift = n.leading_zeros() - $spare;
                        n = n << shift;
                        f = 1 - shift as i32;
                    } else {
                        n = n | one;
                    }
                    let mut distance = e - f;
                    let mut result = x;
                    if distance >= 0 && m != 0 {
                        m = m % n;
                        while distance > 0 {
                            let step = distance.min($spare as i32);
                            m = (m << step as $bits) % n;
                            distance -= step;
                        }
                        result = 0.0;
                        if m != 0 {
                            let shift = m.leading_zeros() - $spare;
                            let exponent = f - shift as i32;
                            m = m << shift;
                            let normal = (exponent.max(1) as $bits) << $digits | (m & (one - 1));
                            let tiny = m >> (1 - exponent.min(1)) as $bits;
                            result = (exponent > 0).select::<$bits>(normal, tiny).bitcast::<$float>();
                        }
                    }
                    result
                }
            )*
        }
    };
}

remainders! {
    remainder, long_remainder for f32 as u32:
        leading one 0x80_0000u32 at 23u32, sign at 31u32, spare 8u32,
        divides below 1_048_576.0;
    remainder_f64, long_remainder_f64 for f64 as u64:
        leading one 0x10_0000_0000_0000u64 at 52u64, sign at 63u64, spare 11u64,
        divides below 562_949_953_421_312.0;
}
