//! What every operation means for one lane.
//!
//! The interpreter goes through rows of lanes with these functions, and the
//! source of precompiled kernels ([`RustWriter`](super::precompiled::RustWriter))
//! calls them, so that both compute the same. None of them panics, whatever
//! lanes hold that nobody looks at.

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

macro_rules! integers {
    ($($type:ty),*) => {
        $(
            impl Number for $type {
                #[inline(always)]
                fn add(a: Self, b: Self) -> Self {
                    a.wrapping_add(b)
                }

                #[inline(always)]
                fn sub(a: Self, b: Self) -> Self {
                    a.wrapping_sub(b)
                }

                #[inline(always)]
                fn mul(a: Self, b: Self) -> Self {
                    a.wrapping_mul(b)
                }

                #[inline(always)]
                fn div(a: Self, b: Self) -> Self {
                    if b == 0 { 0 } else { a.wrapping_div(b) }
                }

                #[inline(always)]
                fn rem(a: Self, b: Self) -> Self {
                    if b == 0 { 0 } else { a.wrapping_rem(b) }
                }

                #[inline(always)]
                fn min(a: Self, b: Self) -> Self {
                    Ord::min(a, b)
                }

                #[inline(always)]
                fn max(a: Self, b: Self) -> Self {
                    Ord::max(a, b)
                }

                #[inline(always)]
                fn neg(a: Self) -> Self {
                    a.wrapping_neg()
                }

                #[inline(always)]
                #[allow(unused_comparisons)]
                fn abs(a: Self) -> Self {
                    if a < 0 { a.wrapping_neg() } else { a }
                }
            }

            impl Integer for $type {
                #[inline(always)]
                fn and(a: Self, b: Self) -> Self {
                    a & b
                }

                #[inline(always)]
                fn or(a: Self, b: Self) -> Self {
                    a | b
                }

                #[inline(always)]
                fn xor(a: Self, b: Self) -> Self {
                    a ^ b
                }

                #[inline(always)]
                fn not(a: Self) -> Self {
                    !a
                }

                #[inline(always)]
                fn shl(a: Self, b: Self) -> Self {
                    a.wrapping_shl(b as u32)
                }

                #[inline(always)]
                fn shr(a: Self, b: Self) -> Self {
                    a.wrapping_shr(b as u32)
                }

                #[inline(always)]
                fn count_ones(a: Self) -> Self {
                    a.count_ones() as Self
                }

                #[inline(always)]
                fn leading_zeros(a: Self) -> Self {
                    a.leading_zeros() as Self
                }

                #[inline(always)]
                fn trailing_zeros(a: Self) -> Self {
                    a.trailing_zeros() as Self
                }

                #[inline(always)]
                fn reverse_bits(a: Self) -> Self {
                    a.reverse_bits()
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
                #[inline(always)]
                fn add(a: Self, b: Self) -> Self {
                    a + b
                }

                #[inline(always)]
                fn sub(a: Self, b: Self) -> Self {
                    a - b
                }

                #[inline(always)]
                fn mul(a: Self, b: Self) -> Self {
                    a * b
                }

                #[inline(always)]
                fn div(a: Self, b: Self) -> Self {
                    a / b
                }

                #[inline(always)]
                fn rem(a: Self, b: Self) -> Self {
                    a % b
                }

                #[inline(always)]
                fn min(a: Self, b: Self) -> Self {
                    if a < b || b.is_nan() { a } else { b }
                }

                #[inline(always)]
                fn max(a: Self, b: Self) -> Self {
                    if a > b || b.is_nan() { a } else { b }
                }

                #[inline(always)]
                fn neg(a: Self) -> Self {
                    -a
                }

                #[inline(always)]
                fn abs(a: Self) -> Self {
                    a.abs()
                }
            }

            impl Float for $type {
                #[inline(always)]
                fn floor(a: Self) -> Self {
                    a.floor()
                }

                #[inline(always)]
                fn ceil(a: Self) -> Self {
                    a.ceil()
                }

                #[inline(always)]
                fn round(a: Self) -> Self {
                    a.round_ties_even()
                }

                #[inline(always)]
                fn trunc(a: Self) -> Self {
                    a.trunc()
                }

                #[inline(always)]
                fn sqrt(a: Self) -> Self {
                    a.sqrt()
                }

                #[inline(always)]
                fn rsqrt(a: Self) -> Self {
                    1.0 / a.sqrt()
                }

                #[inline(always)]
                fn fma(a: Self, b: Self, c: Self) -> Self {
                    a.mul_add(b, c)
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

/// How an element is in memory, and how a lane holds it.
pub trait Element: Copy {
    type Held: Copy + Default;

    fn held(self) -> Self::Held;
    fn stored(value: Self::Held) -> Self;
}

macro_rules! plain {
    ($($type:ty),*) => {
        $(
            impl Element for $type {
                type Held = Self;

                #[inline(always)]
                fn held(self) -> Self {
                    self
                }

                #[inline(always)]
                fn stored(value: Self) -> Self {
                    value
                }
            }
        )*
    };
}

plain!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);

/// A `bool`, of which one bit counts: shared memory that nobody wrote to can
/// hold any byte.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Flag(u8);

impl Element for Flag {
    type Held = u8;

    #[inline(always)]
    fn held(self) -> u8 {
        self.0 & 1
    }

    #[inline(always)]
    fn stored(value: u8) -> Self {
        Self(value & 1)
    }
}

/// An element that does not have to lie at a multiple of its size, as what a kernel reaches
/// through a pointer.
#[derive(Clone, Copy)]
#[repr(C, packed)]
pub struct Anywhere<E>(E);

impl<E: Element> Element for Anywhere<E> {
    type Held = E::Held;

    #[inline(always)]
    fn held(self) -> E::Held {
        // (A copy: there are no references to fields that are not aligned.)
        let Self(element) = self;
        element.held()
    }

    #[inline(always)]
    fn stored(value: E::Held) -> Self {
        Self(E::stored(value))
    }
}

/// An `f16`, which is computed with as `f32`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Half(pub u16);

impl Half {
    /// The bits of the largest finite half.
    const MAX: u32 = 0x7bff;

    /// The nearest half, ties to even.
    #[inline(always)]
    pub fn nearest(value: f32) -> Self {
        let bits = value.to_bits();
        let magnitude = bits & 0x7fff_ffff;
        // Subnormal: adding 0.5 leaves the wanted bits at the end of the sum.
        let subnormal = (f32::from_bits(magnitude) + 0.5).to_bits().wrapping_sub(0.5f32.to_bits());
        // Normal: the exponent gets smaller by 112, and the rest is rounded.
        let normal = magnitude.wrapping_add(0xc800_0fff).wrapping_add((magnitude >> 13) & 1) >> 13;
        let finite = if magnitude < 113 << 23 { subnormal } else { normal };
        // The upper bits of a NaN are kept. If they are zero it needs another.
        let payload = (magnitude >> 13) & 0x03ff;
        let payload = if payload == 0 { 0x0200 } else { payload };
        let special = if magnitude > f32::INFINITY.to_bits() { 0x7c00 | payload } else { 0x7c00 };
        let half = if magnitude < 0x4780_0000 { finite } else { special };
        Self((half | (bits >> 16 & 0x8000)) as u16)
    }

    #[inline(always)]
    pub fn single(self) -> f32 {
        let magnitude = self.0 as u32 & 0x7fff;
        // The exponent is 112 too small, also for subnormal halves.
        let scaled = f32::from_bits(magnitude << 13) * f32::from_bits(0x7780_0000);
        let exponent = if magnitude > Self::MAX { f32::INFINITY.to_bits() } else { 0 };
        f32::from_bits(scaled.to_bits() | exponent | (self.0 as u32 & 0x8000) << 16)
    }

    /// A single with no more digits than a half has.
    #[inline(always)]
    pub fn round(value: f32) -> f32 {
        Self::nearest(value).single()
    }

    /// The same for a double, which is rounded only once: the last bit of the
    /// single between them keeps that something was lost.
    #[inline(always)]
    pub fn round_double(value: f64) -> f32 {
        let near = value as f32;
        let (size, whole) = ((near as f64).abs(), value.abs());
        let bits = near.to_bits();
        let bits = if size > whole { bits.wrapping_sub(1) | 1 } else { bits | (size < whole) as u32 };
        Self::round(f32::from_bits(bits))
    }

    /// The half that a `U16` or `I16` has the bits of, as a lane holds it.
    #[inline(always)]
    pub fn from_word(bits: u16) -> f32 {
        Self(bits).single()
    }

    /// The bits of the nearest half.
    #[inline(always)]
    pub fn to_word(value: f32) -> u16 {
        Self::nearest(value).0
    }
}

impl Element for Half {
    type Held = f32;

    #[inline(always)]
    fn held(self) -> f32 {
        self.single()
    }

    #[inline(always)]
    fn stored(value: f32) -> Self {
        Self::nearest(value)
    }
}
