//! Functions of floats.

mod angle;
mod exponential;
mod remainder;

use super::{Expr, Float, IntoValue, Language, Real};
use crate::ir::{BinaryOp, Builder, CompareOp, UnaryOp};
use mibri_macros::function;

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
        t * t * (T::from_f64(3.0).constant() - t * T::from_f64(2.0))
    }

    /// 0 below `edge`, 1 from it on.
    pub fn step(self, edge: impl IntoValue<T>) -> Self {
        let (zero, one) = (T::from_f64(0.0), T::from_f64(1.0));
        self.compare(CompareOp::Ge, edge).select::<T>(one, zero.constant())
    }
}

/// Mibri's own approximations of the elementary functions, for targets whose
/// functions are missing or too coarse. Relative errors are a few units in the
/// last place, except near the zeros of the sine and cosine, where the
/// absolute error is about 1e-7.
#[derive(Debug)]
pub struct Math;

impl Math {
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
}
