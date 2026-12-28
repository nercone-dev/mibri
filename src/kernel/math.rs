//! Functions of floats.

use super::{Expr, Float, IntoValue, Language, Real};
use crate::ir::{BinaryOp, Builder, UnaryOp};
use mibri_macros::function;

/// Mibri's own approximations of the elementary functions, for targets whose
/// functions are missing or too coarse. Relative errors are a few units in the
/// last place, except near the zeros of the sine and cosine, where the
/// absolute error is about 1e-7.
#[derive(Debug)]
pub struct Math;

impl Math {
    /// `2^n` for an integral `n` from -252 to 254, by way of its two halves,
    /// times `x`.
    #[function]
    pub fn scale(x: f32, n: i32) -> f32 {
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

    /// The nearest multiple of pi/2 and what is left of `x`, which is precise
    /// for `|x|` up to about 1e5. For numbers so large that nothing is left,
    /// it is zero.
    #[function]
    fn quadrant(x: f32) -> (i32, f32) {
        let n = (x * std::f32::consts::FRAC_2_PI).round_ties_even();
        let turns = n * 1.570_796_4;
        let r = if host!(Builder::with(|b| b.target().exact_fma)) {
            n.mul_add(-1.570_796_4, x)
        } else {
            // Nearly all of `x` goes away here, and what the product lost is a large part of
            // what is left.
            Language::precise(|| (x - turns) - Math::product_error(n, 1.570_796_4, turns))
        };
        let r = n.mul_add(4.371_139e-8, r);
        let r = n.mul_add(1.715_124_4e-15, r);
        // (The error of a product is no number either where `x` is very large.)
        (n as i32, (r.abs() <= 1.0).select::<f32>(r, x * 0.0))
    }

    /// Sine and cosine, up to sign and order, by the quadrant.
    #[function]
    fn turn(n: i32, r: f32) -> f32 {
        let square = r * r;
        let s = square.mul_add(-1.951_529_6e-4, 8.332_161e-3);
        let s = s.mul_add(square, -1.666_665_5e-1);
        let s = (s * square).mul_add(r, r);
        let c = square.mul_add(2.443_315_7e-5, -1.388_731_6e-3);
        let c = c.mul_add(square, 4.166_664_6e-2);
        let c = c.mul_add(square, -0.5);
        let c = c.mul_add(square, 1.0);
        let value = ((n & 1) == 0).select::<f32>(s, c);
        ((n & 2) == 0).select::<f32>(value, -value)
    }

    /// The sine of `x`.
    #[function]
    pub fn sin(x: f32) -> f32 {
        let (n, r) = Math::quadrant(x);
        // (The sums inside lose the sign of zero.)
        (x == 0.0).select::<f32>(x, Math::turn(n, r))
    }

    /// The cosine of `x`.
    #[function]
    pub fn cos(x: f32) -> f32 {
        let (n, r) = Math::quadrant(x);
        Math::turn(n + 1, r)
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

    /// The angle of the point `(x, y)`.
    #[function]
    pub fn atan2(y: f32, x: f32) -> f32 {
        let (ay, ax) = (y.abs(), x.abs());
        let (low, high) = (ay.min(ax), ay.max(ax));
        let quotient = low / high;
        // Zero by zero and infinity by infinity have a direction too.
        let quotient = (high == 0.0).select::<f32>(0.0, quotient);
        let q = (low == f32::INFINITY).select::<f32>(1.0, quotient);
        let square = q * q;
        let p = square.mul_add(2.823_639e-3, -1.595_690_3e-2);
        let p = p.mul_add(square, 4.250_499e-2);
        let p = p.mul_add(square, -7.489_009e-2);
        let p = p.mul_add(square, 1.063_479_3e-1);
        let p = p.mul_add(square, -1.420_273_6e-1);
        let p = p.mul_add(square, 1.999_269_6e-1);
        let p = p.mul_add(square, -3.333_310_2e-1);
        let angle = (p * square).mul_add(q, q);
        let angle = (ay > ax).select::<f32>(std::f32::consts::FRAC_PI_2 - angle, angle);
        let left = x.bitcast::<u32>() >> 31 == 1;
        let angle = left.select::<f32>(std::f32::consts::PI - angle, angle);
        let below = y.bitcast::<u32>() >> 31 == 1;
        let angle = below.select::<f32>(-angle, angle);
        (y.is_nan() | x.is_nan()).select::<f32>(f32::NAN, angle)
    }

    /// What was lost when `a * b` was rounded to `product`. The factors are below
    /// 2^100.
    #[function]
    fn product_error(a: f32, b: f32, product: f32) -> f32 {
        if host!(Builder::with(|b| b.target().exact_fma)) {
            return a.mul_add(b, -product);
        }
        // Without a sum that is rounded once: the products of halves of the
        // mantissas are exact (Dekker).
        Language::precise(|| {
            let split = |x: Expr<f32>| {
                let large = x * 4097.0;
                let high = large - (large - x);
                (high, x - high)
            };
            let ((a_high, a_low), (b_high, b_low)) = (split(a), split(b));
            (((a_high * b_high - product) + a_high * b_low) + a_low * b_high) + a_low * b_low
        })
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
}

/// Writes the remainder for a float type, given the type of its bits, the
/// leading one of a mantissa and its position, the free bits above it (also as
/// a number of steps), the position of the sign, and the largest quotient a
/// division is good enough for.
macro_rules! remainders {
    ($($name:ident $long:ident: $float:ident $bits:ident $one:literal $digits:literal $spare:literal $step:literal $sign:literal $close:literal;)*) => {
        impl Math {
            $(
                /// What is left of `x` after taking away `y` as often as it
                /// fits. The result has the sign of `x` and is exact.
                #[function]
                pub fn $name(x: $float, y: $float) -> $float {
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
            )*
        }

        $(
            impl Math {
                /// The same digit by digit, for finite `x` and positive `y`.
                #[function]
                pub fn $long(x: $float, y: $float) -> $float {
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
                            let step = distance.min($step);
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
            }
        )*
    };
}

remainders! {
    remainder divide_long: f32 u32 0x80_0000u32 23u32 8u32 8i32 31u32 1_048_576.0;
    remainder_f64 divide_long_f64: f64 u64 0x10_0000_0000_0000u64 52u64 11u64 11i32 63u64 562_949_953_421_312.0;
}

/// Functions that exist for `f16` and `f32` on every target.
impl<T: Real> Expr<T> {
    /// Computes in `f32`: with the target's operation, or with Mibri's own.
    fn real(self, op: UnaryOp, own: impl FnOnce(Expr<f32>) -> Expr<f32>) -> Self {
        let x = self.cast::<f32>();
        let result = if Builder::with(|b| b.target().own_math) { own(x) } else { x.unary(op) };
        result.cast::<T>()
    }

    /// e to the power of `self`.
    pub fn exp(self) -> Self {
        self.real(UnaryOp::Exp, Math::exp)
    }

    /// 2 to the power of `self`.
    pub fn exp2(self) -> Self {
        self.real(UnaryOp::Exp2, Math::exp2)
    }

    /// The natural logarithm. NaN for numbers below zero.
    pub fn ln(self) -> Self {
        self.real(UnaryOp::Ln, Math::ln)
    }

    /// The logarithm to the base 2. NaN for numbers below zero.
    pub fn log2(self) -> Self {
        self.real(UnaryOp::Log2, Math::log2)
    }

    /// The logarithm to the base 10. NaN for numbers below zero.
    pub fn log10(self) -> Self {
        (self.cast::<f32>().ln() * std::f32::consts::LOG10_E).cast::<T>()
    }

    /// The sine of an angle in radians, for angles of some turns.
    pub fn sin(self) -> Self {
        self.real(UnaryOp::Sin, Math::sin)
    }

    /// The cosine of an angle in radians, for angles of some turns.
    pub fn cos(self) -> Self {
        self.real(UnaryOp::Cos, Math::cos)
    }

    /// The tangent of an angle in radians, for angles of some turns.
    pub fn tan(self) -> Self {
        self.sin() / self.cos()
    }

    /// The hyperbolic tangent.
    pub fn tanh(self) -> Self {
        self.real(UnaryOp::Tanh, Math::tanh)
    }

    /// `1 / self.sqrt()`, which targets compute faster than its parts.
    pub fn recip_sqrt(self) -> Self {
        self.unary(UnaryOp::Rsqrt)
    }

    /// `self^exponent`, as Rust's `powf` defines the special cases.
    pub fn powf(self, exponent: impl IntoValue<T>) -> Self {
        Math::powf(self.cast::<f32>(), exponent.into_value().cast::<f32>()).cast::<T>()
    }

    /// The angle of the point `(x, self)`.
    pub fn atan2(self, x: impl IntoValue<T>) -> Self {
        let (y, x) = (self.cast::<f32>(), x.into_value().cast::<f32>());
        let own = Builder::with(|b| b.target().own_math);
        let result = if own { Math::atan2(y, x) } else { y.binary(BinaryOp::Atan2, x) };
        result.cast::<T>()
    }

    /// The angle in radians whose tangent this is, from -pi/2 to pi/2.
    pub fn atan(self) -> Self {
        self.atan2(T::from_f64(1.0))
    }

    /// Beyond -1 and 1 the angle there, unlike in Rust.
    pub fn asin(self) -> Self {
        let x = self.cast::<f32>();
        x.atan2(((1.0 - x) * (1.0 + x)).max(0.0).sqrt()).cast::<T>()
    }

    /// Beyond -1 and 1 the angle there, unlike in Rust.
    pub fn acos(self) -> Self {
        let x = self.cast::<f32>();
        ((1.0 - x) * (1.0 + x)).max(0.0).sqrt().atan2(x).cast::<T>()
    }
}

impl<T: Float> Expr<T> {
    /// `self * (1 - t) + other * t`. For finite numbers that is exactly one of them where `t`
    /// is 0 or 1; an infinity gives NaN there. In between it is rounded, also if both are the
    /// same.
    pub fn mix(self, other: impl IntoValue<T>, t: impl IntoValue<T>) -> Self {
        let t = t.into_value();
        self * (T::from_f64(1.0).constant() - t) + other.into_value() * t
    }

    /// 0 below `low`, 1 above `high`, smooth in between.
    pub fn smoothstep(self, low: impl IntoValue<T>, high: impl IntoValue<T>) -> Self {
        let low = low.into_value();
        let t = ((self - low) / (high.into_value() - low)).clamp(T::from_f64(0.0), T::from_f64(1.0));
        t * t * (Language::float::<T>(3.0) - t * T::from_f64(2.0))
    }

    /// 0 below `edge`, 1 from it on.
    pub fn step(self, edge: impl IntoValue<T>) -> Self {
        let (zero, one) = (T::from_f64(0.0), T::from_f64(1.0));
        self.compare(crate::ir::CompareOp::Ge, edge).select::<T>(one, zero.constant())
    }
}
