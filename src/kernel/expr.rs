use super::{Bits, Float, Integer, Lift, Merge, Number, Primitive, Signed};
use crate::ir::{BinaryOp, Builder, Scalar, UnaryOp, Value};
use std::marker::PhantomData;
use std::ops;

/// A scalar of a kernel.
///
/// Computing with it records what the kernel does; the host never sees a number.
pub struct Expr<T> {
    value: Value,
    marker: PhantomData<fn() -> T>,
}

impl<T> Clone for Expr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Expr<T> {}

impl<T> std::fmt::Debug for Expr<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Expr({})", self.value.0)
    }
}

impl<T: Primitive> Expr<T> {
    /// A constant.
    pub fn new(value: T) -> Self {
        Self::from_value(Builder::with(|builder| builder.constant(T::SCALAR, value.to_bits())))
    }

    /// A value of the kernel that is being recorded, which has to be a `T`: a
    /// kernel with another type there is refused when it is checked.
    pub const fn from_value(value: Value) -> Self {
        Self { value, marker: PhantomData }
    }

    pub const fn value(self) -> Value {
        self.value
    }

    fn unary(self, op: UnaryOp) -> Self {
        Self::from_value(Builder::with(|builder| builder.unary(op, self.value)))
    }

    fn binary(self, op: BinaryOp, other: Self) -> Self {
        Self::from_value(Builder::with(|builder| builder.binary(op, self.value, other.value)))
    }

    fn compare(self, op: BinaryOp, other: Self) -> Expr<bool> {
        Expr::from_value(Builder::with(|builder| builder.binary(op, self.value, other.value)))
    }

    pub fn eq(self, other: impl Into<Self>) -> Expr<bool> {
        self.compare(BinaryOp::Eq, other.into())
    }

    pub fn ne(self, other: impl Into<Self>) -> Expr<bool> {
        self.compare(BinaryOp::Ne, other.into())
    }

    /// The same bits as another type of the same size.
    ///
    /// # Panics
    ///
    /// If the sizes differ, or one of the types is `bool`.
    pub fn bitcast<U: Primitive>(self) -> Expr<U> {
        let fits = T::SCALAR.bytes() == U::SCALAR.bytes() && T::SCALAR != Scalar::Bool && U::SCALAR != Scalar::Bool;
        assert!(fits, "a {} has not the bits of a {}", T::SCALAR.name(), U::SCALAR.name());
        Expr::from_value(Builder::with(|builder| builder.bitcast(self.value, U::SCALAR)))
    }

    /// Converts as Rust's `as` does: floats saturate on their way to integers, and
    /// NaN becomes zero.
    pub fn cast<U: Number>(self) -> Expr<U> {
        Expr::from_value(Builder::with(|builder| builder.cast(self.value, U::SCALAR)))
    }
}

impl<T: Primitive> From<T> for Expr<T> {
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

impl<T> Merge for Expr<T> {
    fn each(&mut self, visit: &mut dyn FnMut(&mut Value)) {
        visit(&mut self.value);
    }

    fn dead() -> Self {
        Self { value: Value::NONE, marker: PhantomData }
    }
}

impl<T> Lift for Expr<T> {
    type Kernel = Self;

    fn lift(self) -> Self {
        self
    }
}

impl Lift for bool {
    type Kernel = Expr<bool>;

    fn lift(self) -> Expr<bool> {
        Expr::new(self)
    }
}

impl Expr<bool> {
    /// One of two scalars, both of which are computed.
    pub fn select<T: Primitive>(self, a: impl Into<Expr<T>>, b: impl Into<Expr<T>>) -> Expr<T> {
        let (a, b) = (a.into(), b.into());
        Expr::from_value(Builder::with(|builder| builder.select(self.value, a.value, b.value)))
    }

    /// One of two values of any kind, both of which are computed.
    pub fn choose<V: Merge>(self, mut a: V, mut b: V) -> V {
        let mut others = Vec::new();
        b.each(&mut |value| others.push(*value));
        let mut others = others.into_iter();
        a.each(&mut |value| {
            let other = others.next().expect("both values have the same scalars");
            *value = Builder::with(|builder| builder.select(self.value, *value, other));
        });
        a
    }
}

impl<T: Number> Expr<T> {
    pub fn lt(self, other: impl Into<Self>) -> Expr<bool> {
        self.compare(BinaryOp::Lt, other.into())
    }

    pub fn le(self, other: impl Into<Self>) -> Expr<bool> {
        self.compare(BinaryOp::Le, other.into())
    }

    pub fn gt(self, other: impl Into<Self>) -> Expr<bool> {
        other.into().compare(BinaryOp::Lt, self)
    }

    pub fn ge(self, other: impl Into<Self>) -> Expr<bool> {
        other.into().compare(BinaryOp::Le, self)
    }

    /// The lesser one. A NaN loses against a number, and of two equal numbers
    /// (as zeros of both signs) `self` comes out.
    pub fn min(self, other: impl Into<Self>) -> Self {
        self.binary(BinaryOp::Min, other.into())
    }

    /// The greater one. A NaN loses against a number, and of two equal numbers
    /// (as zeros of both signs) `self` comes out.
    pub fn max(self, other: impl Into<Self>) -> Self {
        self.binary(BinaryOp::Max, other.into())
    }

    /// The value, or the limit that it is beyond. A NaN gives `low`.
    pub fn clamp(self, low: impl Into<Self>, high: impl Into<Self>) -> Self {
        self.max(low).min(high)
    }
}

impl<T: Signed> Expr<T> {
    /// Without the sign. The least integer stays what it is.
    pub fn abs(self) -> Self {
        self.unary(UnaryOp::Abs)
    }

    /// 1, 0 or -1, as the value is above, at or below zero; and what a NaN is.
    pub fn signum(self) -> Self {
        let zero = Self::new(T::from_f64(0.0));
        let sign = self.gt(zero).select(Self::new(T::from_f64(1.0)), Self::new(T::from_f64(-1.0)));
        self.eq(zero).select(zero, self.ne(self).select(self, sign))
    }
}

impl<T: Integer> Expr<T> {
    pub fn count_ones(self) -> Expr<u32> {
        self.unary(UnaryOp::CountOnes).cast()
    }

    pub fn leading_zeros(self) -> Expr<u32> {
        self.unary(UnaryOp::LeadingZeros).cast()
    }

    pub fn trailing_zeros(self) -> Expr<u32> {
        self.unary(UnaryOp::TrailingZeros).cast()
    }
}

impl<T: Float> Expr<T> {
    pub fn sqrt(self) -> Self {
        self.unary(UnaryOp::Sqrt)
    }

    pub fn floor(self) -> Self {
        self.unary(UnaryOp::Floor)
    }

    pub fn ceil(self) -> Self {
        self.unary(UnaryOp::Ceil)
    }

    pub fn trunc(self) -> Self {
        self.unary(UnaryOp::Trunc)
    }

    /// To the nearest integer, and to the even one of two that are as near.
    pub fn round_ties_even(self) -> Self {
        self.unary(UnaryOp::RoundEven)
    }

    /// To the nearest integer, and away from zero between two.
    pub fn round(self) -> Self {
        let whole = self.trunc();
        let half = Self::new(T::from_f64(0.5));
        let away = (self - whole).abs().ge(half);
        away.select(whole + Self::new(T::from_f64(1.0)).copysign(self), whole)
    }

    /// What is left of the value without its whole part.
    pub fn fract(self) -> Self {
        self - self.trunc()
    }

    pub fn recip(self) -> Self {
        Self::new(T::from_f64(1.0)) / self
    }

    pub fn is_nan(self) -> Expr<bool> {
        self.ne(self)
    }

    /// Neither infinite nor NaN.
    pub fn is_finite(self) -> Expr<bool> {
        self.abs().lt(T::from_f64(f64::INFINITY))
    }

    /// The bits of the float.
    pub fn to_bits(self) -> Expr<T::Unsigned> {
        self.bitcast()
    }

    /// The float that has these bits.
    pub fn from_bits(bits: impl Into<Expr<T::Unsigned>>) -> Self {
        bits.into().bitcast()
    }

    /// The size of the value with the sign of `sign`.
    pub fn copysign(self, sign: impl Into<Self>) -> Self {
        let top = Expr::<T::Unsigned>::new(Primitive::from_bits(1 << (T::SCALAR.bits() - 1)));
        Self::from_bits((self.to_bits() & !top) | (sign.into().to_bits() & top))
    }

    /// The value between `self` and `other` that `t` names: `self` for 0, `other`
    /// for 1.
    pub fn mix(self, other: impl Into<Self>, t: impl Into<Self>) -> Self {
        self + (other.into() - self) * t.into()
    }

    /// 0 below `edge`, and 1 from it on.
    pub fn step(self, edge: impl Into<Self>) -> Self {
        self.lt(edge).select(Self::new(T::from_f64(0.0)), Self::new(T::from_f64(1.0)))
    }

    /// A smooth way from 0 at `low` to 1 at `high`.
    pub fn smoothstep(self, low: impl Into<Self>, high: impl Into<Self>) -> Self {
        let (low, high) = (low.into(), high.into());
        let t = ((self - low) / (high - low)).clamp(T::from_f64(0.0), T::from_f64(1.0));
        t * t * (Self::new(T::from_f64(3.0)) - t * T::from_f64(2.0))
    }
}

macro_rules! operator {
    ($bound:ident: $($trait:ident $method:ident $assign:ident $assign_method:ident;)*) => {$(
        impl<T: $bound> ops::$trait for Expr<T> {
            type Output = Self;

            fn $method(self, other: Self) -> Self {
                Operator::$method(self, other)
            }
        }

        impl<T: $bound> ops::$trait<T> for Expr<T> {
            type Output = Self;

            fn $method(self, other: T) -> Self {
                Operator::$method(self, Self::new(other))
            }
        }

        impl<T: $bound, R> ops::$assign<R> for Expr<T>
        where
            Self: ops::$trait<R, Output = Self>,
        {
            fn $assign_method(&mut self, other: R) {
                *self = ops::$trait::$method(*self, other);
            }
        }
    )*};
}

operator!(Number: Add add AddAssign add_assign; Sub sub SubAssign sub_assign; Mul mul MulAssign mul_assign;
    Div div DivAssign div_assign; Rem rem RemAssign rem_assign;);
operator!(Bits: BitAnd bitand BitAndAssign bitand_assign; BitOr bitor BitOrAssign bitor_assign;
    BitXor bitxor BitXorAssign bitxor_assign;);
operator!(Integer: Shl shl ShlAssign shl_assign; Shr shr ShrAssign shr_assign;);

/// What the operators of [`Expr`] record.
struct Operator;

impl Operator {
    fn add<T: Primitive>(a: Expr<T>, b: Expr<T>) -> Expr<T> {
        a.binary(BinaryOp::Add, b)
    }

    fn sub<T: Primitive>(a: Expr<T>, b: Expr<T>) -> Expr<T> {
        a.binary(BinaryOp::Sub, b)
    }

    fn mul<T: Primitive>(a: Expr<T>, b: Expr<T>) -> Expr<T> {
        a.binary(BinaryOp::Mul, b)
    }

    fn div<T: Primitive>(a: Expr<T>, b: Expr<T>) -> Expr<T> {
        a.binary(BinaryOp::Div, b)
    }

    /// Floats have no remainder in kernels: it is what the division leaves, which
    /// is exact only while the quotient has few digits.
    fn rem<T: Primitive>(a: Expr<T>, b: Expr<T>) -> Expr<T> {
        if !T::SCALAR.is_float() {
            return a.binary(BinaryOp::Rem, b);
        }
        let whole = a.binary(BinaryOp::Div, b).unary(UnaryOp::Trunc);
        a.binary(BinaryOp::Sub, whole.binary(BinaryOp::Mul, b))
    }

    fn bitand<T: Primitive>(a: Expr<T>, b: Expr<T>) -> Expr<T> {
        a.binary(BinaryOp::And, b)
    }

    fn bitor<T: Primitive>(a: Expr<T>, b: Expr<T>) -> Expr<T> {
        a.binary(BinaryOp::Or, b)
    }

    fn bitxor<T: Primitive>(a: Expr<T>, b: Expr<T>) -> Expr<T> {
        a.binary(BinaryOp::Xor, b)
    }

    fn shl<T: Primitive>(a: Expr<T>, b: Expr<T>) -> Expr<T> {
        a.binary(BinaryOp::Shl, b)
    }

    fn shr<T: Primitive>(a: Expr<T>, b: Expr<T>) -> Expr<T> {
        a.binary(BinaryOp::Shr, b)
    }
}

impl<T: Signed> ops::Neg for Expr<T> {
    type Output = Self;

    fn neg(self) -> Self {
        self.unary(UnaryOp::Neg)
    }
}

impl<T: Bits> ops::Not for Expr<T> {
    type Output = Self;

    fn not(self) -> Self {
        self.unary(UnaryOp::Not)
    }
}

/// The operators with a value of the host on the left.
macro_rules! host_left {
    ($($type:ident: $($trait:ident $method:ident)*;)*) => {$($(
        impl ops::$trait<Expr<$type>> for $type {
            type Output = Expr<$type>;

            fn $method(self, other: Expr<$type>) -> Expr<$type> {
                ops::$trait::$method(Expr::new(self), other)
            }
        }
    )*)*};
}

host_left! {
    u8: Add add Sub sub Mul mul Div div Rem rem BitAnd bitand BitOr bitor BitXor bitxor Shl shl Shr shr;
    u16: Add add Sub sub Mul mul Div div Rem rem BitAnd bitand BitOr bitor BitXor bitxor Shl shl Shr shr;
    u32: Add add Sub sub Mul mul Div div Rem rem BitAnd bitand BitOr bitor BitXor bitxor Shl shl Shr shr;
    u64: Add add Sub sub Mul mul Div div Rem rem BitAnd bitand BitOr bitor BitXor bitxor Shl shl Shr shr;
    i8: Add add Sub sub Mul mul Div div Rem rem BitAnd bitand BitOr bitor BitXor bitxor Shl shl Shr shr;
    i16: Add add Sub sub Mul mul Div div Rem rem BitAnd bitand BitOr bitor BitXor bitxor Shl shl Shr shr;
    i32: Add add Sub sub Mul mul Div div Rem rem BitAnd bitand BitOr bitor BitXor bitxor Shl shl Shr shr;
    i64: Add add Sub sub Mul mul Div div Rem rem BitAnd bitand BitOr bitor BitXor bitxor Shl shl Shr shr;
    f32: Add add Sub sub Mul mul Div div Rem rem;
    f64: Add add Sub sub Mul mul Div div Rem rem;
    bool: BitAnd bitand BitOr bitor BitXor bitxor;
}
