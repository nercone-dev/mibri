//! What every operation means for one lane.
//!
//! The interpreter goes through rows of lanes with these functions, and the
//! source of precompiled kernels ([`RustWriter`](super::precompiled::RustWriter))
//! calls them, so that both compute the same. None of them panics, whatever
//! lanes hold that nobody looks at.

mod element;

pub use element::{Anywhere, Element, Flag, Half};

/// A number as lanes hold it: `f16` is held as `f32`.
pub trait Number: Copy + Default + PartialEq + PartialOrd {
    /// Integers wrap, as in all of these.
    fn add(a: Self, b: Self) -> Self;
    fn sub(a: Self, b: Self) -> Self;
    fn mul(a: Self, b: Self) -> Self;
    /// An integer divided by zero gives zero.
    fn div(a: Self, b: Self) -> Self;
    fn rem(a: Self, b: Self) -> Self;
    /// A NaN loses.
    fn min(a: Self, b: Self) -> Self;
    fn max(a: Self, b: Self) -> Self;
    fn neg(a: Self) -> Self;
    fn abs(a: Self) -> Self;

    #[inline(always)]
    fn eq(a: Self, b: Self) -> bool {
        a == b
    }

    #[inline(always)]
    fn ne(a: Self, b: Self) -> bool {
        a != b
    }

    #[inline(always)]
    fn lt(a: Self, b: Self) -> bool {
        a < b
    }

    #[inline(always)]
    fn le(a: Self, b: Self) -> bool {
        a <= b
    }

    #[inline(always)]
    fn gt(a: Self, b: Self) -> bool {
        a > b
    }

    #[inline(always)]
    fn ge(a: Self, b: Self) -> bool {
        a >= b
    }
}

pub trait Integer: Number {
    fn and(a: Self, b: Self) -> Self;
    fn or(a: Self, b: Self) -> Self;
    fn xor(a: Self, b: Self) -> Self;
    fn not(a: Self) -> Self;
    /// Only the low bits of `b` count, as many as the type needs.
    fn shl(a: Self, b: Self) -> Self;
    fn shr(a: Self, b: Self) -> Self;
    fn count_ones(a: Self) -> Self;
    fn leading_zeros(a: Self) -> Self;
    fn trailing_zeros(a: Self) -> Self;
    fn reverse_bits(a: Self) -> Self;
}

pub trait Float: Number {
    fn floor(a: Self) -> Self;
    fn ceil(a: Self) -> Self;
    /// Ties to even.
    fn round(a: Self) -> Self;
    fn trunc(a: Self) -> Self;
    fn sqrt(a: Self) -> Self;
    fn rsqrt(a: Self) -> Self;
    /// `a * b + c`, rounded once.
    fn fma(a: Self, b: Self, c: Self) -> Self;
}

/// Converts as Rust's `as` does.
pub trait Convert<To> {
    fn convert(self) -> To;
}

/// The same bits as another type of the same size.
///
/// # Safety
///
/// Both are plain numbers of one size, for which any bits are right.
pub unsafe trait Reinterpret<To> {
    fn reinterpret(self) -> To;
}

macro_rules! casts {
    ($from:ty => $($to:ty),*) => {
        $(
            impl Convert<$to> for $from {
                #[inline(always)]
                fn convert(self) -> $to {
                    self as $to
                }
            }
        )*
    };
}

macro_rules! casts_to_all {
    ($($from:ty),*) => {
        $(casts!($from => i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);)*
    };
}

casts_to_all!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);

macro_rules! same_size {
    ($($from:ty => $($to:ty),*;)*) => {
        $($(
            // SAFETY: they are, or the bytes would not fit.
            unsafe impl Reinterpret<$to> for $from {
                #[inline(always)]
                fn reinterpret(self) -> $to {
                    <$to>::from_ne_bytes(self.to_ne_bytes())
                }
            }
        )*)*
    };
}

same_size! {
    i8 => i8, u8;
    u8 => i8, u8;
    i16 => i16, u16;
    u16 => i16, u16;
    i32 => i32, u32, f32;
    u32 => i32, u32, f32;
    f32 => i32, u32, f32;
    i64 => i64, u64, f64;
    u64 => i64, u64, f64;
    f64 => i64, u64, f64;
}

/// Functions that are a part of the loops which use them.
macro_rules! inline {
    ($($name:ident($($operand:ident),+) => $result:expr;)*) => {
        $(
            #[inline(always)]
            fn $name($($operand: Self),+) -> Self {
                $result
            }
        )*
    };
}

macro_rules! integers {
    ($($type:ty),*) => {
        $(
            #[allow(unused_comparisons)]
            impl Number for $type {
                inline! {
                    add(a, b) => a.wrapping_add(b);
                    sub(a, b) => a.wrapping_sub(b);
                    mul(a, b) => a.wrapping_mul(b);
                    div(a, b) => if b == 0 { 0 } else { a.wrapping_div(b) };
                    rem(a, b) => if b == 0 { 0 } else { a.wrapping_rem(b) };
                    min(a, b) => Ord::min(a, b);
                    max(a, b) => Ord::max(a, b);
                    neg(a) => a.wrapping_neg();
                    abs(a) => if a < 0 { a.wrapping_neg() } else { a };
                }
            }

            impl Integer for $type {
                inline! {
                    and(a, b) => a & b;
                    or(a, b) => a | b;
                    xor(a, b) => a ^ b;
                    not(a) => !a;
                    shl(a, b) => a.wrapping_shl(b as u32);
                    shr(a, b) => a.wrapping_shr(b as u32);
                    count_ones(a) => a.count_ones() as Self;
                    leading_zeros(a) => a.leading_zeros() as Self;
                    trailing_zeros(a) => a.trailing_zeros() as Self;
                    reverse_bits(a) => a.reverse_bits();
                }
            }
        )*
    };
}

integers!(i8, u8, i16, u16, i32, u32, i64, u64);

macro_rules! floats {
    ($($type:ty),*) => {
        $(
            impl Number for $type {
                inline! {
                    add(a, b) => a + b;
                    sub(a, b) => a - b;
                    mul(a, b) => a * b;
                    div(a, b) => a / b;
                    rem(a, b) => a % b;
                    min(a, b) => if a < b || b.is_nan() { a } else { b };
                    max(a, b) => if a > b || b.is_nan() { a } else { b };
                    neg(a) => -a;
                    abs(a) => a.abs();
                }
            }

            impl Float for $type {
                inline! {
                    floor(a) => a.floor();
                    ceil(a) => a.ceil();
                    round(a) => a.round_ties_even();
                    trunc(a) => a.trunc();
                    sqrt(a) => a.sqrt();
                    rsqrt(a) => 1.0 / a.sqrt();
                    fma(a, b, c) => a.mul_add(b, c);
                }
            }
        )*
    };
}

floats!(f32, f64);

/// What only exists for words of 32 bits.
pub struct Word;

impl Word {
    /// The high half of the full product.
    #[inline(always)]
    pub fn mul_high_signed(a: i32, b: i32) -> i32 {
        ((a as i64 * b as i64) >> 32) as i32
    }

    #[inline(always)]
    pub fn mul_high_unsigned(a: u32, b: u32) -> u32 {
        ((a as u64 * b as u64) >> 32) as u32
    }

    /// The dot product of four bytes with a sign.
    #[inline(always)]
    pub fn dot4_signed(a: u32, b: u32) -> i32 {
        let product = |shift: u32| (a >> shift) as i8 as i32 * (b >> shift) as i8 as i32;
        product(0) + product(8) + product(16) + product(24)
    }

    #[inline(always)]
    pub fn dot4_unsigned(a: u32, b: u32) -> u32 {
        let product = |shift: u32| (a >> shift) as u8 as u32 * (b >> shift) as u8 as u32;
        product(0) + product(8) + product(16) + product(24)
    }

    #[inline(always)]
    pub fn exp(a: f32) -> f32 {
        a.exp()
    }

    #[inline(always)]
    pub fn exp2(a: f32) -> f32 {
        a.exp2()
    }

    #[inline(always)]
    pub fn ln(a: f32) -> f32 {
        a.ln()
    }

    #[inline(always)]
    pub fn log2(a: f32) -> f32 {
        a.log2()
    }

    #[inline(always)]
    pub fn sin(a: f32) -> f32 {
        a.sin()
    }

    #[inline(always)]
    pub fn cos(a: f32) -> f32 {
        a.cos()
    }

    #[inline(always)]
    pub fn tanh(a: f32) -> f32 {
        a.tanh()
    }

    #[inline(always)]
    pub fn atan2(a: f32, b: f32) -> f32 {
        a.atan2(b)
    }
}
