//! What Rust has syntax for but cannot overload: comparisons and `as`.

use super::condition::Condition;
use super::{Element, Expr, KernelType, Number, Primitive};
use crate::ir::{Builder, CompareOp, Constant};
use half::f16;

/// The operators that Rust cannot overload (its comparisons always give a `bool`), and
/// ways to compute that it has no syntax for.
#[derive(Debug)]
pub struct Language;

impl Language {
    /// `a == b`
    pub fn eq<A: Comparable<B>, B>(a: A, b: B) -> A::Output {
        a.compare_with(CompareOp::Eq, b)
    }

    /// `a != b`
    pub fn ne<A: Comparable<B>, B>(a: A, b: B) -> A::Output {
        a.compare_with(CompareOp::Ne, b)
    }

    /// `a < b`
    pub fn lt<A: Comparable<B>, B>(a: A, b: B) -> A::Output {
        a.compare_with(CompareOp::Lt, b)
    }

    /// `a <= b`
    pub fn le<A: Comparable<B>, B>(a: A, b: B) -> A::Output {
        a.compare_with(CompareOp::Le, b)
    }

    /// `a > b`
    pub fn gt<A: Comparable<B>, B>(a: A, b: B) -> A::Output {
        a.compare_with(CompareOp::Gt, b)
    }

    /// `a >= b`
    pub fn ge<A: Comparable<B>, B>(a: A, b: B) -> A::Output {
        a.compare_with(CompareOp::Ge, b)
    }

    /// `from as To`
    pub fn cast<To, From: Cast<To>>(from: From) -> From::Output {
        from.cast_to()
    }

    /// Computes `body` without fusing its products and sums, so that it gives
    /// the same result on every target.
    pub fn precise<R>(body: impl FnOnce() -> R) -> R {
        Builder::precisely(body)
    }

    /// Computes `body`, whose loops may add up floats in any order, and multiply or compare them.
    ///
    /// A sum such as `sum += x[i] * y[i]` in a loop has an order: each addition waits for the one
    /// before, and is rounded after it. In here a processor may keep many sums at once and add them
    /// up at the end, as one would write it by hand, which can be eight times as fast. The last bits
    /// of the result then differ from device to device, and which zero a `min` or `max` of `0.0` and
    /// `-0.0` gives. It holds for the variables that `body` assigns to.
    ///
    /// ```
    /// use mibri::prelude::*;
    ///
    /// #[kernel(workgroup = 1)]
    /// fn dot(x: &[f32], y: &[f32], out: &mut [f32], width: u32) {
    ///     let row = Global::id().x;
    ///     let mut sum = 0.0f32;
    ///     Language::any_order(|| {
    ///         for i in 0..width {
    ///             sum += x[row * width + i] * y[i];
    ///         }
    ///     });
    ///     out[row] = sum;
    /// }
    /// ```
    pub fn any_order<R>(body: impl FnOnce() -> R) -> R {
        Builder::in_any_order(body)
    }

    /// Computes `body` without checking that its indices are inside of buffers
    /// and arrays.
    ///
    /// # Safety
    ///
    /// They must be.
    pub unsafe fn unchecked<R>(body: impl FnOnce() -> R) -> R {
        // SAFETY: passed on to the caller.
        unsafe { Builder::unchecked(body) }
    }

    /// Bytes of an element in a buffer.
    pub const fn size_of<T: Element>() -> u32 {
        size_of::<T>() as u32
    }
}

/// Two things `<`, `==` and the like compare: values of the kernel, constants
/// or one of each. Two constants are compared while the kernel is built.
pub trait Comparable<Other> {
    /// `bool` for two constants, or a value of the kernel.
    type Output: Condition;

    /// Compares both.
    fn compare_with(self, op: CompareOp, other: Other) -> Self::Output;
}

impl<T: Primitive> Comparable<Expr<T>> for Expr<T> {
    type Output = Expr<bool>;

    fn compare_with(self, op: CompareOp, other: Expr<T>) -> Expr<bool> {
        self.compare(op, other)
    }
}

impl<T: Primitive> Comparable<T> for Expr<T> {
    type Output = Expr<bool>;

    fn compare_with(self, op: CompareOp, other: T) -> Expr<bool> {
        self.compare(op, other)
    }
}

macro_rules! compare_constants {
    ($($type:ty),*) => {
        $(
            impl Comparable<$type> for $type {
                type Output = bool;

                fn compare_with(self, op: CompareOp, other: $type) -> bool {
                    match op {
                        CompareOp::Eq => self == other,
                        CompareOp::Ne => self != other,
                        CompareOp::Lt => self < other,
                        CompareOp::Le => self <= other,
                        CompareOp::Gt => self > other,
                        CompareOp::Ge => self >= other,
                    }
                }
            }
        )*
    };
}

compare_constants!(bool, i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f16, f32, f64, &str);

macro_rules! compare_constant_first {
    ($($type:ty),*) => {
        $(
            impl Comparable<Expr<$type>> for $type {
                type Output = Expr<bool>;

                fn compare_with(self, op: CompareOp, other: Expr<$type>) -> Expr<bool> {
                    self.constant().compare(op, other)
                }
            }
        )*
    };
}

compare_constant_first!(bool, i8, u8, i16, u16, i32, u32, i64, u64, f16, f32, f64);

/// Conversion with `as`.
pub trait Cast<To> {
    /// What the conversion gives.
    type Output;

    /// Converts as Rust does: floats to integers saturate, and NaN becomes zero.
    fn cast_to(self) -> Self::Output;
}

impl<From: Primitive, To: Number> Cast<To> for Expr<From> {
    type Output = Expr<To>;

    fn cast_to(self) -> Expr<To> {
        Expr::new(Builder::with(|b| b.cast(self.id, To::SCALAR)))
    }
}

macro_rules! cast_constants {
    ($to:tt: $($from:ty),*) => {
        $(cast_constants!(@ $from; $to);)*
    };
    (@ $from:ty; [$($to:ty),*]) => {
        $(
            impl Cast<$to> for $from {
                type Output = $to;

                #[allow(clippy::unnecessary_cast)]
                fn cast_to(self) -> $to {
                    self as $to
                }
            }
        )*
    };
}

cast_constants!([i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f32, f64]:
    i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f32, f64);
cast_constants!([i8, u8, i16, u16, i32, u32, i64, u64, usize, isize]: bool);

/// The same from and to halves, which are no type of the language itself.
macro_rules! cast_halves {
    ($($type:ty),*) => {
        $(
            impl Cast<f16> for $type {
                type Output = f16;

                #[allow(clippy::unnecessary_cast)]
                fn cast_to(self) -> f16 {
                    Constant::nearest_half(self as f64)
                }
            }

            impl Cast<$type> for f16 {
                type Output = $type;

                #[allow(clippy::unnecessary_cast)]
                fn cast_to(self) -> $type {
                    self.to_f64() as $type
                }
            }
        )*
    };
}

cast_halves!(i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f32, f64);

impl Cast<f16> for f16 {
    type Output = f16;

    fn cast_to(self) -> f16 {
        self
    }
}
