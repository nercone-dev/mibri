//! Functions of vectors, in kernels and on the host.

use super::Vector;
use crate::ir::{BinaryOp, CompareOp};
use crate::kernel::{Expr, Integer, IntoValue, KernelType, Number, Real};

/// Per component, like the operators.
impl<T: Number, const N: usize> Vector<Expr<T>, N> {
    fn with(self, op: BinaryOp, other: impl PerComponent<T, N>) -> Self {
        self.zip(Vector(other.components()), |a, b| a.binary(op, b))
    }

    /// The smaller of each two components.
    pub fn min(self, other: impl PerComponent<T, N>) -> Self {
        self.with(BinaryOp::Min, other)
    }

    /// The larger of each two components.
    pub fn max(self, other: impl PerComponent<T, N>) -> Self {
        self.with(BinaryOp::Max, other)
    }

    /// Each component held to the range from `low` to `high`.
    pub fn clamp(self, low: impl PerComponent<T, N>, high: impl PerComponent<T, N>) -> Self {
        self.max(low).min(high)
    }

    /// The components without their signs.
    pub fn abs(self) -> Self {
        self.map(Expr::abs)
    }

    /// Converts each component as `as` does.
    pub fn cast<U: Number>(self) -> Vector<Expr<U>, N> {
        self.map(Expr::cast)
    }

    /// The sum of the components.
    pub fn sum(self) -> Expr<T> {
        let [first, rest @ ..] = &self.0[..] else { return T::from_f64(0.0).constant() };
        rest.iter().fold(*first, |sum, v| sum + *v)
    }

    /// The scalar product.
    pub fn dot(self, other: Self) -> Expr<T> {
        (self * other).sum()
    }

    /// The component `index`, or the last one beyond the end.
    pub fn component(self, index: impl IntoValue<u32>) -> Expr<T> {
        let index = index.into_value();
        let last = self.0[N - 1];
        (0..N - 1).rev().fold(last, |other, i| index.compare(CompareOp::Eq, i as u32).select::<T>(self.0[i], other))
    }
}

impl<T: Integer, const N: usize> Vector<Expr<T>, N> {
    /// Whether all components are equal.
    pub fn equals(self, other: impl PerComponent<T, N>) -> Expr<bool> {
        let other = other.components();
        let mut result = true.constant();
        for (a, b) in self.0.into_iter().zip(other) {
            result = result & a.compare(CompareOp::Eq, b);
        }
        result
    }
}

impl<T: Real, const N: usize> Vector<Expr<T>, N> {
    /// The length of the vector.
    pub fn length(self) -> Expr<T> {
        self.dot(self).sqrt()
    }

    /// The distance between two points.
    pub fn distance(self, other: Self) -> Expr<T> {
        (self - other).length()
    }

    /// The vector of length one in the same direction. A zero vector gives NaN.
    pub fn normalize(self) -> Self {
        self * self.dot(self).recip_sqrt()
    }

    /// Each component rounded down.
    pub fn floor(self) -> Self {
        self.map(Expr::floor)
    }

    /// What each component has beyond the whole number below it.
    pub fn fract(self) -> Self {
        self.map(Expr::fract)
    }

    /// The square root of each component.
    pub fn sqrt(self) -> Self {
        self.map(Expr::sqrt)
    }

    /// Each component to the power of the one of `exponent`.
    pub fn powf(self, exponent: impl PerComponent<T, N>) -> Self {
        self.zip(Vector(exponent.components()), |a, b| a.powf(b))
    }

    /// `self * (1 - t) + other * t`
    pub fn mix(self, other: Self, t: impl IntoValue<T>) -> Self {
        let t = t.into_value();
        self.zip(other, |a, b| a.mix(b, t))
    }

    /// The direction of light coming along `self` off a surface with this
    /// normal.
    pub fn reflect(self, normal: Self) -> Self {
        self - normal * (self.dot(normal) * T::from_f64(2.0))
    }
}

impl<T: Number> Vector<Expr<T>, 3> {
    /// The vector product.
    pub fn cross(self, other: Self) -> Self {
        self.yzx() * other.zxy() - self.zxy() * other.yzx()
    }
}

impl<const N: usize> Vector<f32, N> {
    /// The scalar product.
    pub fn dot(self, other: Self) -> f32 {
        self.0.iter().zip(other.0).map(|(a, b)| a * b).sum()
    }

    /// The length of the vector.
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    /// The vector of length one in the same direction. A zero vector gives NaN.
    pub fn normalize(self) -> Self {
        self / self.length()
    }
}

impl Vector<f32, 3> {
    /// The vector product.
    pub fn cross(self, other: Self) -> Self {
        self.yzx() * other.zxy() - self.zxy() * other.yzx()
    }
}

/// One number or one per component.
pub trait PerComponent<T: Number, const N: usize> {
    /// A value for each component.
    fn components(self) -> [Expr<T>; N];
}

impl<T: Number, const N: usize> PerComponent<T, N> for Vector<Expr<T>, N> {
    fn components(self) -> [Expr<T>; N] {
        self.0
    }
}

impl<T: Number, const N: usize> PerComponent<T, N> for Vector<T, N> {
    fn components(self) -> [Expr<T>; N] {
        self.0.map(KernelType::constant)
    }
}

impl<T: Number, const N: usize> PerComponent<T, N> for Expr<T> {
    fn components(self) -> [Expr<T>; N] {
        [self; N]
    }
}

impl<T: Number, const N: usize> PerComponent<T, N> for T {
    fn components(self) -> [Expr<T>; N] {
        [self.constant(); N]
    }
}
