//! Exponentials, logarithms and powers.

use super::Math;
use crate::kernel::Language;
use mibri_macros::function;

impl Math {
    /// `2^n` for an integral `n` from -252 to 254, by way of its two halves,
    /// times `x`.
    #[function]
    fn scale(x: f32, n: i32) -> f32 {
        let half = n >> 1;
        let rest = n - half;
        x * ((half + 127) << 23).bitcast::<f32>() * ((rest + 127) << 23).bitcast::<f32>()
    }

    /// `e^r` for `|r| <= ln(2) / 2`.
    #[function]
    fn exp_near_zero(r: f32) -> f32 {
        let p = r.mul_add(1.987_569_1e-4, 1.398_199_9e-3);
        let p = p.mul_add(r, 8.333_452e-3);
        let p = p.mul_add(r, 4.166_579_6e-2);
        let p = p.mul_add(r, 1.666_666_5e-1);
        let p = p.mul_add(r, 0.5);
        (p * r).mul_add(r, r) + 1.0
    }

    /// e to the power of `x`.
    #[function]
    pub fn exp(x: f32) -> f32 {
        let clamped = x.clamp(-104.0, 89.0);
        let n = (clamped * std::f32::consts::LOG2_E).round_ties_even();
        let r = n.mul_add(-0.693_359_4, clamped);
        let r = n.mul_add(2.121_944_4e-4, r);
        let result = Math::scale(Math::exp_near_zero(r), n as i32);
        x.is_nan().select::<f32>(x, result)
    }

    /// 2 to the power of `x`.
    #[function]
    pub fn exp2(x: f32) -> f32 {
        let clamped = x.clamp(-151.0, 129.0);
        let n = clamped.round_ties_even();
        let r = (clamped - n) * std::f32::consts::LN_2;
        let result = Math::scale(Math::exp_near_zero(r), n as i32);
        x.is_nan().select::<f32>(x, result)
    }

    /// Splits `x` into `m * 2^e` with `m` around one, and gives `ln(m)` as two
    /// parts to be added, `m - 1` and the rest, and `e`.
    #[function]
    fn split_logarithm(x: f32) -> (f32, f32, f32) {
        let tiny = x < 1.175_494_4e-38;
        let scaled = tiny.select::<f32>(x * 8_388_608.0, x);
        let bits = scaled.bitcast::<i32>();
        // Mantissas from sqrt(1/2) to sqrt(2).
        let shifted = bits - 0x3f35_04f3;
        let e = shifted >> 23;
        let m = (bits - (e << 23)).bitcast::<f32>() - 1.0;
        let p = m.mul_add(7.037_683_6e-2, -1.151_461e-1);
        let p = p.mul_add(m, 1.167_699_9e-1);
        let p = p.mul_add(m, -1.242_014_1e-1);
        let p = p.mul_add(m, 1.424_932_3e-1);
        let p = p.mul_add(m, -1.666_805_8e-1);
        let p = p.mul_add(m, 2.000_071_5e-1);
        let p = p.mul_add(m, -2.499_999_4e-1);
        let p = p.mul_add(m, 3.333_333e-1);
        let square = m * m;
        let rest = (p * m).mul_add(square, square * -0.5);
        (m, rest, e as f32 - tiny.select::<f32>(23.0, 0.0))
    }

    /// The logarithm of zero, negative numbers, infinity and NaN.
    #[function]
    fn logarithm_edges(x: f32, result: f32) -> f32 {
        let result = (x == f32::INFINITY).select::<f32>(x, result);
        let result = (x == 0.0).select::<f32>(f32::NEG_INFINITY, result);
        (x >= 0.0).select::<f32>(result, f32::NAN)
    }

    /// The natural logarithm of `x`.
    #[function]
    pub fn ln(x: f32) -> f32 {
        let (m, rest, e) = Math::split_logarithm(x);
        let result = e.mul_add(-2.121_944_4e-4, rest) + m;
        Math::logarithm_edges(x, e.mul_add(0.693_359_4, result))
    }

    /// The logarithm of `x` to the base 2.
    #[function]
    pub fn log2(x: f32) -> f32 {
        let (m, rest, e) = Math::split_logarithm(x);
        // log2(e) = 1 + 0.4426950408889634, to keep the large part exact.
        let tail = 0.442_695_05;
        let result = rest.mul_add(tail, m * tail) + rest + m;
        Math::logarithm_edges(x, result + e)
    }

    /// `x^y`, also for negative `x` and integral `y`. The logarithm has some 26 digits, so
    /// the error grows with that of the result: from an ulp near 1 to about 80 where `f32`
    /// ends.
    #[function]
    pub fn powf(x: f32, y: f32) -> f32 {
        let size = x.abs();
        // With larger exponents every x but 1 is at zero or infinity already.
        let exponent = y.clamp(-1.0e10, 1.0e10);
        // y * log2(|x|) as a rounded product and its error, so that the error
        // is not multiplied by a large y.
        let (m, rest, e) = Math::split_logarithm(size);
        let tail = 0.442_695_05;
        let fraction = rest.mul_add(tail, m * tail) + rest;
        let high = fraction + m;
        let low = fraction - (high - m);
        let whole = exponent * e;
        let whole_rest = Math::product_error(exponent, e, whole);
        let part = exponent * high;
        let part_rest = Math::product_error(exponent, high, part) + exponent * low + whole_rest;
        // Fused with the products, whose errors are kept already, the sums
        // would count them twice.
        let n = Language::precise(|| whole + part).clamp(-300.0, 300.0).round_ties_even();
        let r = Language::precise(|| ((whole - n) + part) + part_rest);
        let r = r.clamp(-1.0, 1.0) * std::f32::consts::LN_2;
        let bounded = n.clamp(-200.0, 200.0);
        let result = Math::scale(Math::exp_near_zero(r), bounded as i32);
        // Zero, infinity and exponents too large for the splitting above.
        let grows = (size > 1.0) == (y > 0.0);
        let limit = grows.select::<f32>(f32::INFINITY, 0.0);
        let extreme = size == 0.0 || size == f32::INFINITY || y.abs() == f32::INFINITY;
        let result = extreme.select::<f32>(limit, result);
        let integral = y.trunc() == y;
        let halved = y * 0.5;
        let odd = integral & (halved.trunc() != halved);
        let negative = x.bitcast::<u32>() >> 31 == 1;
        let result = (negative & odd).select::<f32>(-result, result);
        let invalid = (x < 0.0) & !integral & (size != f32::INFINITY) | x.is_nan() | y.is_nan();
        let result = invalid.select::<f32>(f32::NAN, result);
        let flat = (size == 1.0) & (y.abs() == f32::INFINITY);
        ((y == 0.0) | (x == 1.0) | flat).select::<f32>(1.0, result)
    }

    /// The hyperbolic tangent of `x`.
    #[function]
    pub fn tanh(x: f32) -> f32 {
        let size = x.abs();
        let square = x * x;
        let p = square.mul_add(-5.704_988_7e-3, 2.063_909e-2);
        let p = p.mul_add(square, -5.373_971_6e-2);
        let p = p.mul_add(square, 1.333_144_2e-1);
        let p = p.mul_add(square, -3.333_328e-1);
        let small = (p * square).mul_add(x, x);
        let large = 1.0 - 2.0 / (Math::exp(size * 2.0) + 1.0);
        let large = (x < 0.0).select::<f32>(-large, large);
        let result = (size < 0.625).select::<f32>(small, large);
        (x == 0.0).select::<f32>(x, result)
    }
}
