//! Operations of whole rows, with the vector instructions of a processor.
//!
//! The compiler finds vectors in plain loops over lanes, but not in all: it gives
//! up on long chains of operations. So the operations that kernels are mostly
//! made of name their instructions here, where the standard library has them.
//! Everything else is one lane after the other, and left to the compiler.
//!
//! The traits have a plain loop for each operation. `V` stands for the instructions, [`Usual`] or
//! `AVX2`, and the file for them (`neon`, `sse2`, `avx2`) replaces the loops that it has something better
//! for.

use super::lanes::{Lanes, Mask};
use crate::compile::processor::scalar::{Convert, Float, Half, Integer, Number, Word};
#[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
use std::mem::MaybeUninit;

/// The instructions that every processor has that the program is built for.
#[derive(Clone, Copy, Debug)]
pub struct Usual;

/// Those of [`Instructions::AVX2`](crate::compile::processor::Instructions::AVX2).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug)]
pub struct AVX2;

/// What [`Number`] does, for whole rows.
///
/// # Safety
///
/// The processor has the instructions of `V` when any of the functions is called.
#[allow(clippy::missing_safety_doc)]
pub trait NumberRows<V>: Number {
    #[inline(always)]
    unsafe fn add_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Lanes<Self, N> {
        a.zip(b, Number::add)
    }

    #[inline(always)]
    unsafe fn sub_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Lanes<Self, N> {
        a.zip(b, Number::sub)
    }

    #[inline(always)]
    unsafe fn mul_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Lanes<Self, N> {
        a.zip(b, Number::mul)
    }

    #[inline(always)]
    unsafe fn div_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Lanes<Self, N> {
        a.zip(b, Number::div)
    }

    #[inline(always)]
    unsafe fn rem_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Lanes<Self, N> {
        a.zip(b, Number::rem)
    }

    #[inline(always)]
    unsafe fn min_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Lanes<Self, N> {
        a.zip(b, Number::min)
    }

    #[inline(always)]
    unsafe fn max_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Lanes<Self, N> {
        a.zip(b, Number::max)
    }

    #[inline(always)]
    unsafe fn neg_row<const N: usize>(a: Lanes<Self, N>) -> Lanes<Self, N> {
        a.map(Number::neg)
    }

    #[inline(always)]
    unsafe fn abs_row<const N: usize>(a: Lanes<Self, N>) -> Lanes<Self, N> {
        a.map(Number::abs)
    }

    #[inline(always)]
    unsafe fn eq_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Mask<N> {
        a.compare(b, Number::eq)
    }

    #[inline(always)]
    unsafe fn ne_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Mask<N> {
        a.compare(b, Number::ne)
    }

    #[inline(always)]
    unsafe fn lt_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Mask<N> {
        a.compare(b, Number::lt)
    }

    #[inline(always)]
    unsafe fn le_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Mask<N> {
        a.compare(b, Number::le)
    }

    #[inline(always)]
    unsafe fn gt_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Mask<N> {
        a.compare(b, Number::gt)
    }

    #[inline(always)]
    unsafe fn ge_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Mask<N> {
        a.compare(b, Number::ge)
    }
}

/// What [`Integer`] does, for whole rows.
///
/// # Safety
///
/// The processor has the instructions of `V` when any of the functions is called.
#[allow(clippy::missing_safety_doc)]
pub trait IntegerRows<V>: Integer + NumberRows<V> {
    #[inline(always)]
    unsafe fn and_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Lanes<Self, N> {
        a.zip(b, Integer::and)
    }

    #[inline(always)]
    unsafe fn or_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Lanes<Self, N> {
        a.zip(b, Integer::or)
    }

    #[inline(always)]
    unsafe fn xor_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Lanes<Self, N> {
        a.zip(b, Integer::xor)
    }

    #[inline(always)]
    unsafe fn shl_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Lanes<Self, N> {
        a.zip(b, Integer::shl)
    }

    #[inline(always)]
    unsafe fn shr_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>) -> Lanes<Self, N> {
        a.zip(b, Integer::shr)
    }

    #[inline(always)]
    unsafe fn not_row<const N: usize>(a: Lanes<Self, N>) -> Lanes<Self, N> {
        a.map(Integer::not)
    }

    #[inline(always)]
    unsafe fn count_ones_row<const N: usize>(a: Lanes<Self, N>) -> Lanes<Self, N> {
        a.map(Integer::count_ones)
    }

    #[inline(always)]
    unsafe fn leading_zeros_row<const N: usize>(a: Lanes<Self, N>) -> Lanes<Self, N> {
        a.map(Integer::leading_zeros)
    }

    #[inline(always)]
    unsafe fn trailing_zeros_row<const N: usize>(a: Lanes<Self, N>) -> Lanes<Self, N> {
        a.map(Integer::trailing_zeros)
    }

    #[inline(always)]
    unsafe fn reverse_bits_row<const N: usize>(a: Lanes<Self, N>) -> Lanes<Self, N> {
        a.map(Integer::reverse_bits)
    }
}

/// What [`Float`] does, for whole rows.
///
/// # Safety
///
/// The processor has the instructions of `V` when any of the functions is called.
#[allow(clippy::missing_safety_doc)]
pub trait FloatRows<V>: Float + NumberRows<V> {
    #[inline(always)]
    unsafe fn floor_row<const N: usize>(a: Lanes<Self, N>) -> Lanes<Self, N> {
        a.map(Float::floor)
    }

    #[inline(always)]
    unsafe fn ceil_row<const N: usize>(a: Lanes<Self, N>) -> Lanes<Self, N> {
        a.map(Float::ceil)
    }

    #[inline(always)]
    unsafe fn round_row<const N: usize>(a: Lanes<Self, N>) -> Lanes<Self, N> {
        a.map(Float::round)
    }

    #[inline(always)]
    unsafe fn trunc_row<const N: usize>(a: Lanes<Self, N>) -> Lanes<Self, N> {
        a.map(Float::trunc)
    }

    #[inline(always)]
    unsafe fn sqrt_row<const N: usize>(a: Lanes<Self, N>) -> Lanes<Self, N> {
        a.map(Float::sqrt)
    }

    #[inline(always)]
    unsafe fn rsqrt_row<const N: usize>(a: Lanes<Self, N>) -> Lanes<Self, N> {
        a.map(Float::rsqrt)
    }

    #[inline(always)]
    unsafe fn fma_row<const N: usize>(a: Lanes<Self, N>, b: Lanes<Self, N>, c: Lanes<Self, N>) -> Lanes<Self, N> {
        a.zip3(b, c, Float::fma)
    }
}

/// Operations between types, and those of masks.
///
/// # Safety
///
/// The processor has the instructions when any of the functions is called.
#[allow(clippy::missing_safety_doc)]
pub trait Vectors: Sized {
    /// Lane by lane `yes` or `no`.
    #[inline(always)]
    unsafe fn select<T: Copy, const N: usize>(mask: Mask<N>, yes: Lanes<T, N>, no: Lanes<T, N>) -> Lanes<T, N> {
        mask.select(yes, no)
    }

    #[inline(always)]
    unsafe fn and<const N: usize>(a: Mask<N>, b: Mask<N>) -> Mask<N>
    where
        u32: IntegerRows<Self>,
    {
        // SAFETY: passed on to the caller.
        unsafe { <u32 as IntegerRows<Self>>::and_row(a, b) }
    }

    /// The lanes of `a` that are not in `b`.
    #[inline(always)]
    unsafe fn without<const N: usize>(a: Mask<N>, b: Mask<N>) -> Mask<N>
    where
        u32: IntegerRows<Self>,
    {
        // SAFETY: passed on to the caller.
        unsafe { <u32 as IntegerRows<Self>>::and_row(a, <u32 as IntegerRows<Self>>::not_row(b)) }
    }

    #[inline(always)]
    unsafe fn any<const N: usize>(mask: Mask<N>) -> bool {
        mask.any()
    }

    #[inline(always)]
    unsafe fn all<const N: usize>(mask: Mask<N>) -> bool {
        mask.all()
    }

    #[inline(always)]
    unsafe fn i32_to_f32<const N: usize>(a: Lanes<i32, N>) -> Lanes<f32, N> {
        a.map(Convert::convert)
    }

    #[inline(always)]
    unsafe fn u32_to_f32<const N: usize>(a: Lanes<u32, N>) -> Lanes<f32, N> {
        a.map(Convert::convert)
    }

    #[inline(always)]
    unsafe fn f32_to_i32<const N: usize>(a: Lanes<f32, N>) -> Lanes<i32, N> {
        a.map(Convert::convert)
    }

    #[inline(always)]
    unsafe fn f32_to_u32<const N: usize>(a: Lanes<f32, N>) -> Lanes<u32, N> {
        a.map(Convert::convert)
    }

    /// [`Word::to_i32_unchecked`], but lanes whose number is none of the type may get any.
    #[inline(always)]
    unsafe fn f32_to_i32_unchecked<const N: usize>(a: Lanes<f32, N>) -> Lanes<i32, N> {
        // SAFETY: passed on to the caller.
        a.map(|a| unsafe { Word::to_i32_unchecked(a) })
    }

    /// [`Half::from_word`]
    #[inline(always)]
    unsafe fn halves_to_f32<const N: usize>(a: Lanes<u16, N>) -> Lanes<f32, N> {
        a.map(Half::from_word)
    }

    /// [`Half::to_word`]
    #[inline(always)]
    unsafe fn f32_to_halves<const N: usize>(a: Lanes<f32, N>) -> Lanes<u16, N> {
        a.map(Half::to_word)
    }

    /// [`Half::round`]
    #[inline(always)]
    unsafe fn round_to_halves<const N: usize>(a: Lanes<f32, N>) -> Lanes<f32, N> {
        // SAFETY: passed on to the caller.
        unsafe { Self::halves_to_f32(Self::f32_to_halves(a)) }
    }

    #[inline(always)]
    unsafe fn dot4_signed<const N: usize>(a: Lanes<u32, N>, b: Lanes<u32, N>) -> Lanes<i32, N> {
        a.zip(b, Word::dot4_signed)
    }

    #[inline(always)]
    unsafe fn dot4_unsigned<const N: usize>(a: Lanes<u32, N>, b: Lanes<u32, N>) -> Lanes<u32, N> {
        a.zip(b, Word::dot4_unsigned)
    }
}

/// Goes through rows a register at a time. If they do not fill registers, it is `$plain`.
#[allow(unused_macros)]
macro_rules! registers {
    ($lanes:literal: |$($operand:ident: $from:ty),+| -> $to:ty { $body:expr }, $plain:expr) => {{
        if !N.is_multiple_of($lanes) {
            // SAFETY: passed on to the caller.
            #[allow(unused_unsafe)]
            return unsafe { $plain };
        }
        let mut out = MaybeUninit::<Lanes<_, N>>::uninit();
        let mut part = 0;
        while part < N / $lanes {
            // SAFETY: each row holds as many registers of this size, and the caller
            // says that the processor has the instructions.
            #[allow(unused_unsafe)]
            unsafe {
                $(let $operand = std::ptr::from_ref(&$operand).cast::<$from>().add(part).read_unaligned();)+
                let value: $to = $body;
                out.as_mut_ptr().cast::<$to>().add(part).write_unaligned(value);
            }
            part += 1;
        }
        // SAFETY: every part of it was written.
        unsafe { out.assume_init() }
    }};
}

/// Writes functions from one, two or three rows to one. `$plain` is the trait of
/// the function for one lane.
#[allow(unused_macros)]
macro_rules! rows {
    ($plain:ident, $lanes:literal, $register:ty;
        $($name:ident $function:ident |$($operand:ident),+| $body:expr;)*) => {
        $(
            #[inline(always)]
            unsafe fn $name<const N: usize>($($operand: Lanes<Self, N>),+) -> Lanes<Self, N> {
                registers!($lanes: |$($operand: $register),+| -> $register { $body },
                    rows!(@plain $plain $function $($operand),+))
            }
        )*
    };
    (@plain $plain:ident $function:ident $a:ident) => { $a.map($plain::$function) };
    (@plain $plain:ident $function:ident $a:ident, $b:ident) => { $a.zip($b, $plain::$function) };
    (@plain $plain:ident $function:ident $a:ident, $b:ident, $c:ident) => { $a.zip3($b, $c, $plain::$function) };
}

/// Writes comparisons of types with 32 bits.
#[allow(unused_macros)]
macro_rules! comparisons {
    ($lanes:literal, $register:ty, $mask:ty; $($name:ident $function:ident |$a:ident, $b:ident| $body:expr;)*) => {
        $(
            #[inline(always)]
            unsafe fn $name<const N: usize>($a: Lanes<Self, N>, $b: Lanes<Self, N>) -> Mask<N> {
                registers!($lanes: |$a: $register, $b: $register| -> $mask { $body }, $a.compare($b, Number::$function))
            }
        )*
    };
}

macro_rules! plain {
    ($vectors:ty: $($trait:ident for $($type:ty),*;)*) => {
        $($(impl $trait<$vectors> for $type {})*)*
    };
}

plain! { Usual:
    NumberRows for i8, u8, i16, u16, i64, u64;
    IntegerRows for i8, u8, i16, u16, i64, u64;
}

// (These use the macros above, which have to come first.)
cfg_select! {
    target_arch = "x86_64" => {
        mod avx2;
        /// What every x86-64 processor has: SSE2.
        mod sse2;
    }
    all(target_arch = "aarch64", target_endian = "little") => {
        mod neon;
    }
    _ => {
        plain! { Usual:
            NumberRows for i32, u32, f32, f64;
            IntegerRows for i32, u32;
            FloatRows for f32, f64;
        }

        impl Vectors for Usual {}
    }
}
