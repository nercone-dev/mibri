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
    /// Sums that the compiler may put into another order, and those of products.
    fn add_freely(a: Self, b: Self) -> Self;
    fn sub_freely(a: Self, b: Self) -> Self;
    fn mul_freely(a: Self, b: Self) -> Self;
    fn fma_freely(a: Self, b: Self, c: Self) -> Self;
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

casts_to_all!(i8, u8, i16, u16, i32, u32, i64, u64, f64);
casts!(f32 => i8, i16, i32, i64, u64, f32, f64);

/// Floats as numbers without a sign. Compilers make no vectors of Rust's `as` for x86, which has no
/// such instruction, but of these.
macro_rules! casts_without_sign {
    ($($to:ty: $function:ident),*) => {
        $(
            impl Convert<$to> for f32 {
                #[inline(always)]
                fn convert(self) -> $to {
                    if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
                        Word::$function(self)
                    } else {
                        self as $to
                    }
                }
            }
        )*
    };
}

casts_without_sign!(u8: to_u8, u16: to_u16, u32: to_u32);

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
                    add_freely(a, b) => a.algebraic_add(b);
                    sub_freely(a, b) => a.algebraic_sub(b);
                    mul_freely(a, b) => a.algebraic_mul(b);
                    fma_freely(a, b, c) => a.algebraic_mul(b).algebraic_add(c);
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

    /// Without its fraction, as an integer.
    ///
    /// # Safety
    ///
    /// It has to be one of the type then.
    #[inline(always)]
    pub unsafe fn to_i32_unchecked(a: f32) -> i32 {
        // SAFETY: passed on to the caller.
        unsafe { a.to_int_unchecked() }
    }

    /// The same as `a as u8`.
    #[inline(always)]
    pub fn to_u8(a: f32) -> u8 {
        Self::to_u32_below(a, 255.0) as u8
    }

    /// The same as `a as u16`.
    #[inline(always)]
    pub fn to_u16(a: f32) -> u16 {
        Self::to_u32_below(a, 65535.0) as u16
    }

    /// The number or the nearest one from zero to `most`, which is below 2^31.
    #[inline(always)]
    fn to_u32_below(a: f32, most: f32) -> i32 {
        // (A NaN is not above zero.)
        let a = if a > 0.0 { a } else { 0.0 };
        let a = if a < most { a } else { most };
        // SAFETY: it is from zero to `most`.
        unsafe { Self::to_i32_unchecked(a) }
    }

    /// The same as `a as u32`.
    #[inline(always)]
    pub fn to_u32(a: f32) -> u32 {
        const HALF: f32 = 2147483648.0;
        let a = if a > 0.0 { a } else { 0.0 };
        let is_high = a >= HALF;
        let low = if is_high { a - HALF } else { a };
        // (What is too large is no number of 32 bits even so.)
        let low = if low < HALF { low } else { 0.0 };
        // SAFETY: it is from zero to 2^31, which is left out.
        let low = unsafe { Self::to_i32_unchecked(low) } as u32;
        let number = if is_high { low | 0x8000_0000 } else { low };
        if a >= 2.0 * HALF { u32::MAX } else { number }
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

#[cfg(test)]
mod tests {
    use super::Word;

    /// Rust's `as` says what is right.
    #[test]
    fn floats_become_the_same_integers_as_in_rust() {
        let edges = [0.0f32, 0.5, 1.0, 127.5, 255.0, 255.5, 256.0, 65535.0, 65536.0, 2147483648.0, 4294967296.0];
        let near = edges.into_iter().flat_map(|edge| [edge.next_down(), edge, edge.next_up()]);
        let special = [f32::NAN, f32::INFINITY, f32::MAX, f32::MIN_POSITIVE, 3e9, 1e10];
        // (All exponents, with some digits each.)
        let others = (0..=u32::MAX >> 14).map(|bits| f32::from_bits(bits << 14 | bits & 0x3fff));
        for number in near.chain(special).chain(others).flat_map(|number| [number, -number]) {
            assert_eq!(Word::to_u8(number), number as u8, "{number}");
            assert_eq!(Word::to_u16(number), number as u16, "{number}");
            assert_eq!(Word::to_u32(number), number as u32, "{number}");
        }
    }
}
