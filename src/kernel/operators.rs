//! Rust's operators on scalars of a kernel.

use super::{Expr, Integer, KernelType, Math, Number, Primitive, Scalar};
use crate::ir::{BinaryOp, Builder, UnaryOp};
use half::f16;
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Rem, Shl, Shr, Sub};

/// Types with bitwise operators.
pub trait Bits: Primitive {}

macro_rules! bits {
    ($($type:ty),*) => {
        $(impl Bits for $type {})*
    };
}

bits!(bool, i8, u8, i16, u16, i32, u32, i64, u64);

macro_rules! operators {
    ($($trait:ident $method:ident $op:ident $bound:ident;)*) => {
        $(
            impl<T: $bound> $trait<Expr<T>> for Expr<T> {
                type Output = Self;

                fn $method(self, other: Self) -> Self {
                    self.binary(BinaryOp::$op, other)
                }
            }

            impl<T: $bound> $trait<T> for Expr<T> {
                type Output = Self;

                fn $method(self, other: T) -> Self {
                    self.binary(BinaryOp::$op, other)
                }
            }
        )*
    };
}

operators! {
    Add add Add Number;
    Sub sub Sub Number;
    Mul mul Mul Number;
    Div div Div Number;
    BitAnd bitand And Bits;
    BitOr bitor Or Bits;
    BitXor bitxor Xor Bits;
    Shl shl Shl Integer;
    Shr shr Shr Integer;
}

impl<T: Number> Rem for Expr<T> {
    type Output = Self;

    fn rem(self, other: Self) -> Self {
        let own = T::SCALAR.is_float() && Builder::with(|b| b.target().own_math);
        if !own {
            self.binary(BinaryOp::Rem, other)
        } else if T::SCALAR == Scalar::F64 {
            Math::remainder_f64(self.cast::<f64>(), other.cast::<f64>()).cast::<T>()
        } else {
            Math::remainder(self.cast::<f32>(), other.cast::<f32>()).cast::<T>()
        }
    }
}

impl<T: Number> Rem<T> for Expr<T> {
    type Output = Self;

    fn rem(self, other: T) -> Self {
        self % other.constant()
    }
}

impl<T: Number> Neg for Expr<T> {
    type Output = Self;

    fn neg(self) -> Self {
        self.unary(UnaryOp::Neg)
    }
}

impl<T: Bits> Not for Expr<T> {
    type Output = Self;

    fn not(self) -> Self {
        self.unary(UnaryOp::Not)
    }
}

/// Operators with a constant on the left. Rust allows them for one type at a time only.
macro_rules! constant_first {
    ($operators:tt: $($type:ty),*) => {
        $(constant_first!(@ $type; $operators);)*
    };
    (@ $type:ty; [$($trait:ident $method:ident),*]) => {
        $(
            impl $trait<Expr<$type>> for $type {
                type Output = Expr<$type>;

                fn $method(self, other: Expr<$type>) -> Expr<$type> {
                    $trait::$method(self.constant(), other)
                }
            }
        )*
    };
}

constant_first!([Add add, Sub sub, Mul mul, Div div, Rem rem]: i8, u8, i16, u16, i32, u32, i64, u64, f16, f32, f64);
constant_first!([BitAnd bitand, BitOr bitor, BitXor bitxor, Shl shl, Shr shr]: i8, u8, i16, u16, i32, u32, i64, u64);
