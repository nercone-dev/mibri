//! What macros and kernels ask the language for.

use super::{Cast, Comparable, Element, Expr, Float, Integer};
use crate::ir::{Builder, CompareOp, Constant, Scalar};

/// What the macros turn operators and literals into, where Rust's own
/// operators cannot be used: Rust's comparisons always give a `bool`.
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

    /// An integer literal whose type follows from its use.
    pub fn integer<T: Integer>(value: i128) -> Expr<T> {
        if Constant::integer(T::SCALAR, value).as_integer() != Some(value) {
            Builder::with(|b| b.error(format!("{value} is out of the range of {:?}", T::SCALAR)));
        }
        Expr::new(Builder::with(|b| b.constant(Constant::integer(T::SCALAR, value))))
    }

    /// A float literal whose type follows from its use.
    pub fn float<T: Float>(value: f64) -> Expr<T> {
        T::from_f64(value).constant()
    }

    /// The same for a literal that would be rounded twice on its way to `f32`:
    /// `single` is the nearest one.
    pub fn decimal<T: Float>(value: f64, single: f32) -> Expr<T> {
        Self::float(if T::SCALAR == Scalar::F32 { single.into() } else { value })
    }

    /// Computes `body` without fusing its products and sums, so that it gives
    /// the same result on every target.
    pub fn precise<R>(body: impl FnOnce() -> R) -> R {
        Builder::precisely(body)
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
