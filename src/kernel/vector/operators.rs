//! Operators of vectors.

use super::Vector;
use crate::kernel::{Expr, Integer, Number};
use half::f16;
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Rem, Shl, Shr, Sub};

/// Operators of vectors, per component. The other side is a vector of anything
/// that the components take, or one number.
macro_rules! vector_operators {
    ($bound:ident: $($trait:ident $method:ident),*) => {
        $(
            impl<A: $trait<B>, B, const N: usize> $trait<Vector<B, N>> for Vector<A, N> {
                type Output = Vector<A::Output, N>;

                fn $method(self, other: Vector<B, N>) -> Self::Output {
                    let mut others = other.0.into_iter();
                    Vector(self.0.map(|a| match others.next() {
                        Some(b) => a.$method(b),
                        None => unreachable!("both vectors have the same length"),
                    }))
                }
            }

            impl<T: $bound, const N: usize> $trait<Expr<T>> for Vector<Expr<T>, N> {
                type Output = Self;

                fn $method(self, other: Expr<T>) -> Self {
                    self.map(|a| a.$method(other))
                }
            }

            impl<T: $bound, const N: usize> $trait<T> for Vector<Expr<T>, N> {
                type Output = Self;

                fn $method(self, other: T) -> Self {
                    self.map(|a| a.$method(other))
                }
            }

            impl<T: $bound, const N: usize> $trait<Vector<Expr<T>, N>> for Expr<T> {
                type Output = Vector<Expr<T>, N>;

                fn $method(self, other: Vector<Expr<T>, N>) -> Self::Output {
                    other.map(|b| self.$method(b))
                }
            }
        )*
    };
}

/// Operators with a constant on the left, or without anything of a kernel.
/// Rust allows them for one type at a time only.
macro_rules! constant_operators {
    ($operators:tt: $($type:ty),*) => {
        $(constant_operators!(@ $type; $operators);)*
    };
    (@ $type:ty; [$($trait:ident $method:ident),*]) => {
        $(
            impl<const N: usize> $trait<$type> for Vector<$type, N> {
                type Output = Self;

                fn $method(self, other: $type) -> Self {
                    self.map(|a| a.$method(other))
                }
            }

            impl<const N: usize> $trait<Vector<Expr<$type>, N>> for $type {
                type Output = Vector<Expr<$type>, N>;

                fn $method(self, other: Vector<Expr<$type>, N>) -> Self::Output {
                    other.map(|b| self.$method(b))
                }
            }
        )*
    };
}

vector_operators!(Number: Add add, Sub sub, Mul mul, Div div);
vector_operators!(Integer: Rem rem, Shl shl, Shr shr, BitAnd bitand, BitOr bitor, BitXor bitxor);
constant_operators!([Add add, Sub sub, Mul mul, Div div]: f32, f64, f16, u32, i32, u64, i64, u16, i16, u8, i8);

impl<T: Neg<Output = T>, const N: usize> Neg for Vector<T, N> {
    type Output = Self;

    fn neg(self) -> Self {
        Self(self.0.map(|v| -v))
    }
}
