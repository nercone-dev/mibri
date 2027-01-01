//! Functions of floats, written in the kernel language itself: every device
//! computes them with the same operations, and gives the same bits.
//!
//! Each brings its argument into a small range and sums a series there. In the
//! usual ranges the results are within a few units in the last place of the exact
//! value; what each function does beyond is said with it.

use super::{Expr, Float, Integer, Primitive};
use crate::ir::Scalar;

/// The numbers of a float type that the functions need.
struct Format {
    /// The bits of the fraction, and the exponent of 1.0 as it is stored.
    fraction: u32,
    bias: i32,
    /// The terms that series are summed to, so that what is left out is below the
    /// last place: for `exp`, the logarithm, `sin` and `cos`, and `atan`.
    exponential: u32,
    logarithm: u32,
    sine: u32,
    arc: u32,
    /// ln 2 in two parts: the first has zeros at its end, so that a whole number
    /// times it is exact.
    ln2: [f64; 2],
    /// π/2 in three parts of the same kind.
    half_pi: [f64; 3],
    /// Beyond these, `exp` is infinite or zero.
    exp_limits: [f64; 2],
}

impl Format {
    const SINGLE: Self = Self {
        fraction: 23,
        bias: 127,
        exponential: 7,
        logarithm: 5,
        sine: 5,
        arc: 5,
        ln2: [0.693359375, -0.00021219444],
        half_pi: [1.5703125, 0.0004837512969970703, 7.549789954891882e-08],
        exp_limits: [88.8, -104.0],
    };
    const DOUBLE: Self = Self {
        fraction: 52,
        bias: 1023,
        exponential: 13,
        logarithm: 11,
        sine: 9,
        arc: 11,
        ln2: [0.6931471803691238, 1.9082149292705877e-10],
        half_pi: [1.5707963267341256, 6.077100506303966e-11, 2.0222662487111665e-21],
        exp_limits: [709.8, -745.2],
    };

    fn of<T: Float>() -> &'static Self {
        match T::SCALAR {
            Scalar::F32 => &Self::SINGLE,
            _ => &Self::DOUBLE,
        }
    }
}

impl<T: Float> Expr<T> {
    fn number(value: f64) -> Self {
        Self::new(T::from_f64(value))
    }

    /// A whole number as a float.
    fn whole(value: Expr<i32>) -> Self {
        value.cast()
    }

    /// `first + x * (second + x * (...))`.
    fn series(x: Self, terms: impl DoubleEndedIterator<Item = f64>) -> Self {
        let mut terms = terms.rev();
        let last = Self::number(terms.next().expect("a series has terms"));
        terms.fold(last, |sum, term| sum * x + T::from_f64(term))
    }

    /// The value times a power of two. Powers beyond the range of the type are
    /// reached in two steps, so that the result is infinite, tiny or zero as it
    /// should be.
    fn scaled(self, power: Expr<i32>) -> Self {
        let format = Format::of::<T>();
        // Each step is a power that the type has; further out the result is
        // infinite or zero anyway.
        let power = power.clamp(-2 * (format.bias - 1), 2 * format.bias);
        let half = power >> 1;
        let two = |power: Expr<i32>| {
            let exponent: Expr<T::Unsigned> = (power + format.bias).cast();
            let fraction: Expr<T::Unsigned> = Expr::new(Primitive::from_bits(format.fraction as u64));
            Self::from_bits(exponent << fraction)
        };
        self * two(half) * two(power - half)
    }

    /// The fraction of a positive number in [√½, √2), and the power of two that
    /// it is to be scaled with.
    fn parts(self) -> (Self, Expr<i32>) {
        let format = Format::of::<T>();
        // Numbers below the least one with a whole fraction are scaled up first.
        let tiny = self.lt(Self::number(1.0).scaled(Expr::new(1 - format.bias)));
        let lift = format.fraction as i32 + 1;
        let x = tiny.select(self.scaled(Expr::new(lift)), self);
        let shift: Expr<T::Unsigned> = Expr::new(Primitive::from_bits(format.fraction as u64));
        let one: Expr<T::Unsigned> = Expr::new(Primitive::from_bits(1));
        let stored: Expr<i32> = (x.to_bits() >> shift).cast();
        let mask = (one << shift) - one;
        let bias: Expr<T::Unsigned> = Expr::new(Primitive::from_bits(format.bias as u64));
        let fraction = Self::from_bits((x.to_bits() & mask) | (bias << shift));
        let power = stored - format.bias - tiny.select(Expr::new(lift), Expr::new(0));
        let high = fraction.gt(Self::number(std::f64::consts::SQRT_2));
        (high.select(fraction * Self::number(0.5), fraction), power + high.select(Expr::new(1), Expr::new(0)))
    }

    /// e to the power of a number of small size, less 1: `x + x²/2 + x³/6 + ...`.
    fn exp_tail(self) -> Self {
        let format = Format::of::<T>();
        let mut factorial = 1.0;
        let terms: Vec<f64> = (1..=format.exponential)
            .map(|n| {
                factorial *= n as f64;
                1.0 / factorial
            })
            .collect();
        self * Self::series(self, terms.into_iter())
    }

    /// The logarithm to base e of a fraction in [√½, √2), as a sum that is small
    /// where the fraction is near 1: `2 (s + s³/3 + s⁵/5 + ...)` with
    /// `s = (m - 1) / (m + 1)`.
    fn ln_fraction(self) -> Self {
        let format = Format::of::<T>();
        let s = (self - Self::number(1.0)) / (self + Self::number(1.0));
        let terms = (0..format.logarithm).map(|n| 2.0 / (2 * n + 1) as f64);
        s * Self::series(s * s, terms)
    }

    /// What `ln` and its kin give for arguments that have no logarithm.
    fn ln_edges(self, result: Self) -> Self {
        let zero = Self::number(0.0);
        // Infinity and NaN give themselves.
        let result = self.is_finite().select(result, self + self);
        let result = self.eq(zero).select(Self::number(f64::NEG_INFINITY), result);
        self.lt(zero).select(Self::number(f64::NAN), result)
    }

    /// e to the power of the number.
    pub fn exp(self) -> Self {
        let format = Format::of::<T>();
        let count = (self * Self::number(std::f64::consts::LOG2_E)).round_ties_even();
        let rest = self - count * Self::number(format.ln2[0]) - count * Self::number(format.ln2[1]);
        let result = (Self::number(1.0) + rest.exp_tail()).scaled(count.cast());
        let result = self.gt(Self::number(format.exp_limits[0])).select(Self::number(f64::INFINITY), result);
        let result = self.lt(Self::number(format.exp_limits[1])).select(Self::number(0.0), result);
        self.is_nan().select(self, result)
    }

    /// 2 to the power of the number. Whole numbers give exact powers.
    pub fn exp2(self) -> Self {
        let format = Format::of::<T>();
        let limit = (format.bias * 2 + format.fraction as i32) as f64;
        let x = self.clamp(Self::number(-limit), Self::number(limit));
        let count = x.round_ties_even();
        let rest = (x - count) * Self::number(std::f64::consts::LN_2);
        let result = (Self::number(1.0) + rest.exp_tail()).scaled(count.cast());
        self.is_nan().select(self, result)
    }

    /// The logarithm to base e. Zero gives minus infinity, and numbers below zero
    /// give NaN.
    pub fn ln(self) -> Self {
        let format = Format::of::<T>();
        let (fraction, power) = self.parts();
        let power = Self::whole(power);
        let sum = fraction.ln_fraction() + power * Self::number(format.ln2[1]);
        self.ln_edges(power * Self::number(format.ln2[0]) + sum)
    }

    /// The logarithm to base 2. Powers of two give whole numbers.
    pub fn log2(self) -> Self {
        let (fraction, power) = self.parts();
        self.ln_edges(Self::whole(power) + fraction.ln_fraction() * Self::number(std::f64::consts::LOG2_E))
    }

    /// The logarithm to base 10.
    pub fn log10(self) -> Self {
        self.ln() * Self::number(std::f64::consts::LOG10_E)
    }

    /// The number to a power. A base below zero has a power only for whole
    /// exponents. Results near 1 are within a few units in the last place; the
    /// error grows with the size of the exponent of the result, up to some dozens
    /// of units at the ends of the range.
    pub fn powf(self, exponent: impl Into<Self>) -> Self {
        let exponent = exponent.into();
        let (zero, one) = (Self::number(0.0), Self::number(1.0));
        let whole = exponent.trunc().eq(exponent);
        let half = exponent * Self::number(0.5);
        let odd = whole & half.trunc().ne(half);
        let size = (exponent * self.abs().log2()).exp2();
        let negative = self.lt(zero);
        let result = (negative & odd).select(-size, size);
        let result = (negative & !whole).select(Self::number(f64::NAN), result);
        // Anything to the power of zero is 1, and so is 1 to any power.
        (exponent.eq(zero) | self.eq(one)).select(one, result)
    }

    /// The number to a whole power that is known when the kernel is recorded.
    pub fn powi(self, exponent: i32) -> Self {
        let mut result = Self::number(1.0);
        let (mut square, mut left) = (self, exponent.unsigned_abs());
        while left != 0 {
            if left & 1 == 1 {
                result *= square;
            }
            square = square * square;
            left >>= 1;
        }
        if exponent < 0 { result.recip() } else { result }
    }

    /// The sine and the cosine of an angle in a quarter turn around zero, and the
    /// quarter turns that were taken off (modulo four).
    fn quarter(self) -> (Self, Self, Expr<i32>) {
        let format = Format::of::<T>();
        let count = (self * Self::number(std::f64::consts::FRAC_2_PI)).round_ties_even();
        let rest = format.half_pi.iter().fold(self, |rest, part| rest - count * Self::number(*part));
        let square = rest * rest;
        // sin x = x (1 - x²/3! + x⁴/5! - ...), and cos x = 1 - x²/2! + x⁴/4! - ...
        let terms = |first: u32| {
            (0..format.sine).map(move |n| {
                let factorial: f64 = (1..=first + 2 * n).map(f64::from).product();
                if n % 2 == 0 { 1.0 / factorial } else { -1.0 / factorial }
            })
        };
        let sine = rest * Self::series(square, terms(1));
        let cosine = Self::series(square, terms(0));
        (sine, cosine, count.cast::<i32>() & 3)
    }

    /// The sine of an angle in radians. Angles of more than some thousand turns
    /// lose digits, and beyond a billion turns nothing is left: bring large
    /// angles into a few turns first.
    pub fn sin(self) -> Self {
        let (sine, cosine, quarter) = self.quarter();
        let value = (quarter & 1).eq(0).select(sine, cosine);
        let result = (quarter & 2).eq(0).select(value, -value);
        // A zero keeps its sign.
        let result = self.eq(Self::number(0.0)).select(self, result);
        self.is_finite().select(result, Self::number(f64::NAN))
    }

    /// The cosine of an angle in radians. See [`Expr::sin`] for large angles.
    pub fn cos(self) -> Self {
        let (sine, cosine, quarter) = self.quarter();
        let value = (quarter & 1).eq(0).select(cosine, sine);
        let result = ((quarter + 1) & 2).eq(0).select(value, -value);
        self.is_finite().select(result, Self::number(f64::NAN))
    }

    /// The tangent of an angle in radians. See [`Expr::sin`] for large angles.
    pub fn tan(self) -> Self {
        let (sine, cosine, quarter) = self.quarter();
        let result = (quarter & 1).eq(0).select(sine / cosine, -cosine / sine);
        let result = self.eq(Self::number(0.0)).select(self, result);
        self.is_finite().select(result, Self::number(f64::NAN))
    }

    /// The angle in radians whose tangent the number is: between -π/2 and π/2.
    pub fn atan(self) -> Self {
        let format = Format::of::<T>();
        let (one, size) = (Self::number(1.0), self.abs());
        // Above 1, the angle of the inverse is what is missing to a quarter turn.
        let inverted = size.gt(one);
        let t = inverted.select(one / size, size);
        // The nearest of 0, π/8 and π/4 is taken off, which leaves a small angle.
        // (The tangents of π/16, 3π/16 and π/8, written out: what the host
        // computes for them could differ from machine to machine.)
        let (low, high) = (Self::number(0.198_912_367_379_658), Self::number(0.668_178_637_919_298_9));
        let eighth = Self::number(std::f64::consts::FRAC_PI_8);
        let (middle, upper) = (t.gt(low), t.gt(high));
        let tangent = Self::number(0.414_213_562_373_095_05);
        let center = upper.select(one, middle.select(tangent, Self::number(0.0)));
        let base = upper.select(eighth + eighth, middle.select(eighth, Self::number(0.0)));
        let u = (t - center) / (one + t * center);
        let terms = (0..format.arc).map(|n| if n % 2 == 0 { 1.0 } else { -1.0 } / (2 * n + 1) as f64);
        let angle = base + u * Self::series(u * u, terms);
        let angle = inverted.select(Self::number(std::f64::consts::FRAC_PI_2) - angle, angle);
        self.is_nan().select(self, angle.copysign(self))
    }

    /// The angle in radians of the point (`x`, `self`): between -π and π.
    pub fn atan2(self, x: impl Into<Self>) -> Self {
        let x = x.into();
        let (zero, pi) = (Self::number(0.0), Self::number(std::f64::consts::PI));
        let both_infinite = !self.is_finite() & !x.is_finite() & !self.is_nan() & !x.is_nan();
        let ratio = both_infinite.select(Self::number(1.0), self.abs() / x.abs());
        let angle = self.eq(zero).select(zero, ratio.atan());
        // The sign bit of `x` decides, so that -0 counts as below zero.
        let left = Self::number(1.0).copysign(x).lt(zero);
        let angle = left.select(pi - angle, angle).copysign(self);
        (self.is_nan() | x.is_nan()).select(self + x, angle)
    }

    /// The angle in radians whose sine the number is: between -π/2 and π/2.
    pub fn asin(self) -> Self {
        let one = Self::number(1.0);
        self.atan2(((one - self) * (one + self)).sqrt())
    }

    /// The angle in radians whose cosine the number is: between 0 and π.
    pub fn acos(self) -> Self {
        let one = Self::number(1.0);
        ((one - self) * (one + self)).sqrt().atan2(self)
    }

    /// The hyperbolic sine.
    pub fn sinh(self) -> Self {
        let format = Format::of::<T>();
        let size = self.abs();
        let grown = size.exp();
        let large = (grown - grown.recip()) * Self::number(0.5);
        // Near zero the two parts above take each other's digits away.
        let mut factorial = 1.0;
        let terms: Vec<f64> = (0..format.sine)
            .map(|n| {
                factorial *= if n == 0 { 1.0 } else { (2 * n * (2 * n + 1)) as f64 };
                1.0 / factorial
            })
            .collect();
        let small = size * Self::series(size * size, terms.into_iter());
        size.lt(Self::number(0.5)).select(small, large).copysign(self)
    }

    /// The hyperbolic cosine.
    pub fn cosh(self) -> Self {
        let grown = self.abs().exp();
        (grown + grown.recip()) * Self::number(0.5)
    }

    /// The hyperbolic tangent.
    pub fn tanh(self) -> Self {
        let format = Format::of::<T>();
        let (one, two) = (Self::number(1.0), Self::number(2.0));
        let size = self.abs();
        // Away from zero it is what 1 lacks, which is small: its error counts for
        // little.
        let large = one - two / ((size * two).exp() + one);
        // Near zero it is the number less a small part of it, which is
        // (x cosh x - sinh x) / cosh x, so that rounding the part hardly shows.
        let mut factorial = 1.0;
        let terms: Vec<f64> = (1..=format.sine)
            .map(|n| {
                factorial *= (2 * n * (2 * n + 1)) as f64;
                (2 * n) as f64 / factorial
            })
            .collect();
        let square = size * size;
        let small = size - size * square * Self::series(square, terms.into_iter()) / size.cosh();
        let result = size.lt(Self::number(0.5)).select(small, large).copysign(self);
        self.is_nan().select(self, result)
    }
}

/// Floats of 16 bits (IEEE 754 binary16), which buffers hold as `u16`: a form to
/// store numbers in, as the weights of a model. Kernels compute with `f32`.
impl Expr<f32> {
    /// The number that 16 bits stand for. Every one is an `f32`.
    pub fn from_half(bits: impl Into<Expr<u16>>) -> Self {
        let bits = bits.into().cast::<u32>();
        // The fraction and the exponent at their places in an `f32`, whose exponents
        // count from another number.
        let moved = ((bits & 0x7fff) << 13) + ((127 - 15) << 23);
        let exponent = bits & 0x7c00;
        let endless = Self::from_bits(moved + ((128 - 16) << 23));
        // Below the least exponent the leading one is missing: it is added, and taken
        // off as a number.
        let small = Self::from_bits(moved + (1 << 23)) - Self::from_bits((127 - 14) << 23);
        let size = exponent.eq(0x7c00).select(endless, exponent.eq(0).select(small, Self::from_bits(moved)));
        Self::from_bits(size.to_bits() | ((bits & 0x8000) << 16))
    }

    /// The nearest float of 16 bits, and the even one of two that are as near.
    /// Numbers that are too large become infinite, and a NaN stays one.
    pub fn to_half(self) -> Expr<u16> {
        let bits = self.to_bits();
        let (sign, size) = ((bits >> 16) & 0x8000, bits & 0x7fff_ffff);
        // Adding a half leaves the wanted digits, rounded, at the end of the sum.
        let half = 126u32 << 23;
        let small = (Self::from_bits(size) + Self::from_bits(half)).to_bits() - half;
        // A carry out of the fraction goes to the exponent, as it should.
        let usual = (size - ((127 - 15) << 23) + 0xfff + ((size >> 13) & 1)) >> 13;
        let endless = size.gt(255 << 23).select(0x7e00u32, 0x7c00u32);
        let rounded = size.ge((127 + 16) << 23).select(endless, size.lt((127 - 14) << 23).select(small, usual));
        (rounded | sign).cast()
    }
}

impl<T: Integer> Expr<T> {
    /// The number to a whole power that is known when the kernel is recorded;
    /// wraps as products do.
    pub fn pow(self, exponent: u32) -> Self {
        let mut result = Self::new(T::from_f64(1.0));
        let (mut square, mut left) = (self, exponent);
        while left != 0 {
            if left & 1 == 1 {
                result *= square;
            }
            square = square * square;
            left >>= 1;
        }
        result
    }
}
