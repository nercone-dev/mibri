//! Scalars that a kernel computes.

use super::{Float, Integer, IntoValue, KernelType, Number, Primitive, Staged};
use crate::ir::{BinaryOp, Builder, CompareOp, Constant, Op, Scalar, UnaryOp, ValueID};
use std::marker::PhantomData;

/// A scalar computed by the kernel.
pub struct Expr<T> {
    pub(super) id: ValueID,
    of: PhantomData<fn() -> T>,
}

impl<T> std::fmt::Debug for Expr<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Expr").field(&self.id).finish()
    }
}

impl<T> Clone for Expr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Expr<T> {}

impl<T: Primitive> Expr<T> {
    /// The value `id` of the kernel being built, which must have the type `T`.
    pub fn new(id: ValueID) -> Self {
        Self { id, of: PhantomData }
    }

    /// The number of the value in the kernel that is being built.
    pub fn id(self) -> ValueID {
        self.id
    }

    /// The value, if it is already known while the kernel is built.
    pub fn known(self) -> Option<Constant> {
        Builder::with(|b| b.constant_of(self.id))
    }

    /// One operation of the representation on the value.
    pub fn unary(self, op: UnaryOp) -> Self {
        Self::new(Builder::with(|b| b.unary(op, self.id)))
    }

    /// One operation of the representation on two values.
    pub fn binary(self, op: BinaryOp, other: impl IntoValue<T>) -> Self {
        let other = other.into_value().id;
        Self::new(Builder::with(|b| b.binary(op, self.id, other)))
    }

    /// Compares two values. Every comparison with NaN is false, except for "not equal".
    pub fn compare(self, op: CompareOp, other: impl IntoValue<T>) -> Expr<bool> {
        let other = other.into_value().id;
        Expr::new(Builder::with(|b| b.compare(op, self.id, other)))
    }
}

impl<T: Primitive> IntoValue<T> for Expr<T> {
    fn into_value(self) -> Self {
        self
    }
}

impl<T: Primitive> Staged for Expr<T> {
    type Type = T;

    fn stage(self) -> Self {
        self
    }
}

impl Expr<bool> {
    /// `yes` where this is true, `no` elsewhere. Both are computed.
    pub fn select<T: KernelType>(self, yes: impl IntoValue<T>, no: impl IntoValue<T>) -> T::Value {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        T::to_leaves(&yes.into_value(), &mut a);
        T::to_leaves(&no.into_value(), &mut b);
        let leaves: Vec<_> =
            Builder::with(|builder| a.iter().zip(&b).map(|(a, b)| builder.select(self.id, *a, *b)).collect());
        // SAFETY: either all are the leaves of `yes` or all those of `no`.
        unsafe { T::from_leaves(&leaves) }
    }
}

impl<T: Number> Expr<T> {
    /// Integers wrap at the minimum.
    pub fn abs(self) -> Self {
        self.unary(UnaryOp::Abs)
    }

    /// A NaN loses against a number.
    pub fn min(self, other: impl IntoValue<T>) -> Self {
        self.binary(BinaryOp::Min, other)
    }

    /// A NaN loses against a number.
    pub fn max(self, other: impl IntoValue<T>) -> Self {
        self.binary(BinaryOp::Max, other)
    }

    /// `max(low)`, then `min(high)`: a NaN becomes `low`, unlike in Rust.
    pub fn clamp(self, low: impl IntoValue<T>, high: impl IntoValue<T>) -> Self {
        self.max(low).min(high)
    }

    /// Converts as Rust's `as`.
    pub fn cast<U: Number>(self) -> Expr<U> {
        Expr::new(Builder::with(|b| b.cast(self.id, U::SCALAR)))
    }

    /// The same bits as a type of the same size.
    pub fn bitcast<U: Number>(self) -> Expr<U> {
        const { assert!(size_of::<T>() == size_of::<U>()) };
        Expr::new(Builder::with(|b| b.bitcast(self.id, U::SCALAR)))
    }
}

impl<T: Integer> Expr<T> {
    /// The number of bits that are one.
    pub fn count_ones(self) -> Self {
        self.unary(UnaryOp::CountOnes)
    }

    /// The width of the type for zero.
    pub fn leading_zeros(self) -> Self {
        self.unary(UnaryOp::LeadingZeros)
    }

    /// The width of the type for zero.
    pub fn trailing_zeros(self) -> Self {
        self.unary(UnaryOp::TrailingZeros)
    }

    /// The bits in the opposite order.
    pub fn reverse_bits(self) -> Self {
        self.unary(UnaryOp::ReverseBits)
    }
}

impl Expr<u32> {
    /// `self - other`, or zero where that would be negative.
    pub fn saturating_sub(self, other: impl IntoValue<u32>) -> Self {
        let other = other.into_value();
        self.compare(CompareOp::Gt, other).select::<u32>(self - other, 0)
    }

    /// The quotient rounded up.
    pub fn div_ceil(self, other: impl IntoValue<u32>) -> Self {
        let other = other.into_value();
        let remainder = (self % other).compare(CompareOp::Ne, 0);
        self / other + remainder.select::<u32>(1, 0)
    }

    /// The high half of the 64-bit product.
    pub fn mul_high(self, other: impl IntoValue<u32>) -> Self {
        self.binary(BinaryOp::MulHigh, other)
    }

    /// The dot product of four signed bytes, packed lowest first.
    pub fn dot4_signed(self, other: impl IntoValue<u32>) -> Expr<i32> {
        let other = other.into_value().id;
        Expr::new(Builder::with(|b| b.emit(Scalar::I32, Op::Dot4 { signed: true, a: self.id, b: other })))
    }

    /// The dot product of four unsigned bytes, packed lowest first.
    pub fn dot4_unsigned(self, other: impl IntoValue<u32>) -> Expr<u32> {
        let other = other.into_value().id;
        Expr::new(Builder::with(|b| b.emit(Scalar::U32, Op::Dot4 { signed: false, a: self.id, b: other })))
    }
}

impl<T: Float> Expr<T> {
    /// The largest whole number that is not above it.
    pub fn floor(self) -> Self {
        self.unary(UnaryOp::Floor)
    }

    /// The smallest whole number that is not below it.
    pub fn ceil(self) -> Self {
        self.unary(UnaryOp::Ceil)
    }

    /// To the nearest integer, ties to even.
    pub fn round_ties_even(self) -> Self {
        self.unary(UnaryOp::Round)
    }

    /// The whole number next to it in the direction of zero.
    pub fn trunc(self) -> Self {
        self.unary(UnaryOp::Trunc)
    }

    /// `self - self.floor()`
    pub fn fract(self) -> Self {
        self - self.floor()
    }

    /// The square root. NaN for numbers below zero.
    pub fn sqrt(self) -> Self {
        self.unary(UnaryOp::Sqrt)
    }

    /// `self * a + b`, rounded once. Slow on a processor without the
    /// instruction; plain `*` and `+` are fused where it exists. Vulkan
    /// devices without `VK_KHR_shader_fma` may round twice.
    pub fn mul_add(self, a: impl IntoValue<T>, b: impl IntoValue<T>) -> Self {
        let (a, b) = (a.into_value().id, b.into_value().id);
        Self::new(Builder::with(|builder| builder.emit(T::SCALAR, Op::Fma(self.id, a, b))))
    }

    /// Whether it is NaN.
    pub fn is_nan(self) -> Expr<bool> {
        self.compare(CompareOp::Ne, self)
    }

    /// 1 or -1, by the sign bit; NaN stays NaN.
    pub fn signum(self) -> Self {
        let one = T::from_f64(1.0).constant();
        // The reciprocal tells the two zeros apart.
        let zero = T::from_f64(0.0);
        let negative = self.compare(CompareOp::Lt, zero) | (one / self).compare(CompareOp::Lt, zero);
        let sign = negative.select::<T>(-one, one);
        self.is_nan().select::<T>(self, sign)
    }
}
