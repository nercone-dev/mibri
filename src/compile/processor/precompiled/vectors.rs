//! Rows of lanes in the registers of a processor.
//!
//! The compiler finds vectors in plain loops over lanes, but not in all: it gives
//! up on long chains of operations. So the operations that kernels are mostly
//! made of name their instructions here, where the standard library has them.
//! Everything else is one lane after the other, and left to the compiler.

use super::super::scalar::{Convert, Float, Half, Integer, Number, Word};
use super::lanes::{Lanes, Mask};
#[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
use std::mem::MaybeUninit;

/// The instructions that every processor has that the program is built for.
#[derive(Clone, Copy, Debug)]
pub struct Usual;

/// Those of [`Instructions::AVX2`](super::super::Instructions::AVX2).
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

/// Goes through rows a register at a time. If they do not fill registers, `$plain`
/// is used instead.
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

cfg_select! {
    target_arch = "x86_64" => {}
    all(target_arch = "aarch64", target_endian = "little") => {}
    _ => {
        plain! { Usual:
            NumberRows for i32, u32, f32, f64;
            IntegerRows for i32, u32;
            FloatRows for f32, f64;
        }

        impl Vectors for Usual {}
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    impl NumberRows<Usual> for f32 {
        rows! { Number, 4, float32x4_t;
            add_row add |a, b| vaddq_f32(a, b);
            sub_row sub |a, b| vsubq_f32(a, b);
            mul_row mul |a, b| vmulq_f32(a, b);
            div_row div |a, b| vdivq_f32(a, b);
            min_row min |a, b| vbslq_f32(vorrq_u32(vcltq_f32(a, b), vmvnq_u32(vceqq_f32(b, b))), a, b);
            max_row max |a, b| vbslq_f32(vorrq_u32(vcgtq_f32(a, b), vmvnq_u32(vceqq_f32(b, b))), a, b);
            neg_row neg |a| vnegq_f32(a);
            abs_row abs |a| vabsq_f32(a);
        }
        comparisons! { 4, float32x4_t, uint32x4_t;
            eq_row eq |a, b| vceqq_f32(a, b);
            ne_row ne |a, b| vmvnq_u32(vceqq_f32(a, b));
            lt_row lt |a, b| vcltq_f32(a, b);
            le_row le |a, b| vcleq_f32(a, b);
            gt_row gt |a, b| vcgtq_f32(a, b);
            ge_row ge |a, b| vcgeq_f32(a, b);
        }
    }

    impl FloatRows<Usual> for f32 {
        rows! { Float, 4, float32x4_t;
            floor_row floor |a| vrndmq_f32(a);
            ceil_row ceil |a| vrndpq_f32(a);
            round_row round |a| vrndnq_f32(a);
            trunc_row trunc |a| vrndq_f32(a);
            sqrt_row sqrt |a| vsqrtq_f32(a);
            rsqrt_row rsqrt |a| vdivq_f32(vdupq_n_f32(1.0), vsqrtq_f32(a));
            fma_row fma |a, b, c| vfmaq_f32(c, a, b);
        }
    }

    impl NumberRows<Usual> for f64 {
        rows! { Number, 2, float64x2_t;
            add_row add |a, b| vaddq_f64(a, b);
            sub_row sub |a, b| vsubq_f64(a, b);
            mul_row mul |a, b| vmulq_f64(a, b);
            div_row div |a, b| vdivq_f64(a, b);
        }
    }

    impl FloatRows<Usual> for f64 {
        rows! { Float, 2, float64x2_t;
            fma_row fma |a, b, c| vfmaq_f64(c, a, b);
        }
    }

    macro_rules! integers {
        ($type:ty, $register:ty, $add:ident, $sub:ident, $mul:ident, $min:ident, $max:ident, $and:ident, $or:ident,
            $xor:ident, $not:ident, $eq:ident, $lt:ident, $le:ident, $gt:ident, $ge:ident, $shift:ident,
            |$by:ident| $amount:expr) => {
            impl NumberRows<Usual> for $type {
                rows! { Number, 4, $register;
                    add_row add |a, b| $add(a, b);
                    sub_row sub |a, b| $sub(a, b);
                    mul_row mul |a, b| $mul(a, b);
                    min_row min |a, b| $min(a, b);
                    max_row max |a, b| $max(a, b);
                }
                comparisons! { 4, $register, uint32x4_t;
                    eq_row eq |a, b| $eq(a, b);
                    ne_row ne |a, b| vmvnq_u32($eq(a, b));
                    lt_row lt |a, b| $lt(a, b);
                    le_row le |a, b| $le(a, b);
                    gt_row gt |a, b| $gt(a, b);
                    ge_row ge |a, b| $ge(a, b);
                }
            }

            impl IntegerRows<Usual> for $type {
                rows! { Integer, 4, $register;
                    and_row and |a, b| $and(a, b);
                    or_row or |a, b| $or(a, b);
                    xor_row xor |a, b| $xor(a, b);
                    not_row not |a| $not(a);
                    shl_row shl |a, $by| $shift(a, vandq_s32($amount, vdupq_n_s32(31)));
                    // (There are only shifts to the left, by amounts with a sign.)
                    shr_row shr |a, $by| $shift(a, vnegq_s32(vandq_s32($amount, vdupq_n_s32(31))));
                }
            }
        };
    }

    integers!(
        u32,
        uint32x4_t,
        vaddq_u32,
        vsubq_u32,
        vmulq_u32,
        vminq_u32,
        vmaxq_u32,
        vandq_u32,
        vorrq_u32,
        veorq_u32,
        vmvnq_u32,
        vceqq_u32,
        vcltq_u32,
        vcleq_u32,
        vcgtq_u32,
        vcgeq_u32,
        vshlq_u32,
        |by| vreinterpretq_s32_u32(by)
    );
    integers!(
        i32,
        int32x4_t,
        vaddq_s32,
        vsubq_s32,
        vmulq_s32,
        vminq_s32,
        vmaxq_s32,
        vandq_s32,
        vorrq_s32,
        veorq_s32,
        vmvnq_s32,
        vceqq_s32,
        vcltq_s32,
        vcleq_s32,
        vcgtq_s32,
        vcgeq_s32,
        vshlq_s32,
        |by| by
    );

    impl Vectors for Usual {
        #[inline(always)]
        unsafe fn any<const N: usize>(mask: Mask<N>) -> bool {
            if !N.is_multiple_of(4) {
                return mask.any();
            }
            // SAFETY: every processor has these instructions, and the mask has that many parts.
            unsafe {
                let parts = std::ptr::from_ref(&mask).cast::<u32>();
                let mut all = vdupq_n_u32(0);
                for part in 0..N / 4 {
                    all = vorrq_u32(all, vld1q_u32(parts.add(part * 4)));
                }
                vmaxvq_u32(all) != 0
            }
        }

        #[inline(always)]
        unsafe fn select<T: Copy, const N: usize>(mask: Mask<N>, yes: Lanes<T, N>, no: Lanes<T, N>) -> Lanes<T, N> {
            if size_of::<T>() != 4 {
                return mask.select(yes, no);
            }
            registers!(4: |mask: uint32x4_t, yes: uint32x4_t, no: uint32x4_t| -> uint32x4_t { vbslq_u32(mask, yes, no) },
                mask.select(yes, no))
        }

        #[inline(always)]
        unsafe fn i32_to_f32<const N: usize>(a: Lanes<i32, N>) -> Lanes<f32, N> {
            registers!(4: |a: int32x4_t| -> float32x4_t { vcvtq_f32_s32(a) }, a.map(Convert::convert))
        }

        #[inline(always)]
        unsafe fn u32_to_f32<const N: usize>(a: Lanes<u32, N>) -> Lanes<f32, N> {
            registers!(4: |a: uint32x4_t| -> float32x4_t { vcvtq_f32_u32(a) }, a.map(Convert::convert))
        }

        // (These saturate, and give zero for a NaN, as Rust does.)
        #[inline(always)]
        unsafe fn f32_to_i32<const N: usize>(a: Lanes<f32, N>) -> Lanes<i32, N> {
            registers!(4: |a: float32x4_t| -> int32x4_t { vcvtq_s32_f32(a) }, a.map(Convert::convert))
        }

        #[inline(always)]
        unsafe fn f32_to_u32<const N: usize>(a: Lanes<f32, N>) -> Lanes<u32, N> {
            registers!(4: |a: float32x4_t| -> uint32x4_t { vcvtq_u32_f32(a) }, a.map(Convert::convert))
        }

        // The conversions of `Half`, four at a time: the instructions for them have
        // no names in stable Rust.
        #[inline(always)]
        unsafe fn halves_to_f32<const N: usize>(a: Lanes<u16, N>) -> Lanes<f32, N> {
            registers!(4: |a: uint16x4_t| -> float32x4_t {{
                let bits = vmovl_u16(a);
                let magnitude = vandq_u32(bits, vdupq_n_u32(0x7fff));
                let scaled = vmulq_f32(
                    vreinterpretq_f32_u32(vshlq_n_u32::<13>(magnitude)),
                    vreinterpretq_f32_u32(vdupq_n_u32(0x7780_0000)),
                );
                let special = vcgtq_u32(magnitude, vdupq_n_u32(0x7bff));
                let exponent = vandq_u32(special, vdupq_n_u32(0x7f80_0000));
                let sign = vshlq_n_u32::<16>(veorq_u32(bits, magnitude));
                vreinterpretq_f32_u32(vorrq_u32(vorrq_u32(vreinterpretq_u32_f32(scaled), exponent), sign))
            }}, a.map(Half::from_word))
        }

        #[inline(always)]
        unsafe fn f32_to_halves<const N: usize>(a: Lanes<f32, N>) -> Lanes<u16, N> {
            registers!(4: |a: float32x4_t| -> uint16x4_t {{
                let bits = vreinterpretq_u32_f32(a);
                let magnitude = vandq_u32(bits, vdupq_n_u32(0x7fff_ffff));
                let half = vdupq_n_f32(0.5);
                let sum = vaddq_f32(vreinterpretq_f32_u32(magnitude), half);
                let subnormal = vsubq_u32(vreinterpretq_u32_f32(sum), vreinterpretq_u32_f32(half));
                let shifted = vshrq_n_u32::<13>(magnitude);
                let odd = vandq_u32(shifted, vdupq_n_u32(1));
                let normal = vaddq_u32(vaddq_u32(magnitude, vdupq_n_u32(0xc800_0fff)), odd);
                let normal = vshrq_n_u32::<13>(normal);
                let finite = vbslq_u32(vcltq_u32(magnitude, vdupq_n_u32(113 << 23)), subnormal, normal);
                let payload = vandq_u32(shifted, vdupq_n_u32(0x03ff));
                let payload = vbslq_u32(vceqq_u32(payload, vdupq_n_u32(0)), vdupq_n_u32(0x0200), payload);
                let is_nan = vcgtq_u32(magnitude, vdupq_n_u32(0x7f80_0000));
                let special = vorrq_u32(vdupq_n_u32(0x7c00), vandq_u32(is_nan, payload));
                let half = vbslq_u32(vcltq_u32(magnitude, vdupq_n_u32(0x4780_0000)), finite, special);
                let sign = vandq_u32(vshrq_n_u32::<16>(bits), vdupq_n_u32(0x8000));
                vmovn_u32(vorrq_u32(half, sign))
            }}, a.map(Half::to_word))
        }

        #[inline(always)]
        unsafe fn dot4_signed<const N: usize>(a: Lanes<u32, N>, b: Lanes<u32, N>) -> Lanes<i32, N> {
            // (Not every processor has it, but every one of Apple's.)
            #[cfg(target_feature = "dotprod")]
            return registers!(4: |a: int8x16_t, b: int8x16_t| -> int32x4_t { vdotq_s32(vdupq_n_s32(0), a, b) },
                a.zip(b, Word::dot4_signed));
            #[cfg(not(target_feature = "dotprod"))]
            registers!(4: |a: int8x16_t, b: int8x16_t| -> int32x4_t {
                vpaddq_s32(
                    vpaddlq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b))),
                    vpaddlq_s16(vmull_high_s8(a, b)),
                )
            }, a.zip(b, Word::dot4_signed))
        }

        #[inline(always)]
        unsafe fn dot4_unsigned<const N: usize>(a: Lanes<u32, N>, b: Lanes<u32, N>) -> Lanes<u32, N> {
            // (Not every processor has it, but every one of Apple's.)
            #[cfg(target_feature = "dotprod")]
            return registers!(4: |a: uint8x16_t, b: uint8x16_t| -> uint32x4_t { vdotq_u32(vdupq_n_u32(0), a, b) },
                a.zip(b, Word::dot4_unsigned));
            #[cfg(not(target_feature = "dotprod"))]
            registers!(4: |a: uint8x16_t, b: uint8x16_t| -> uint32x4_t {
                vpaddq_u32(
                    vpaddlq_u16(vmull_u8(vget_low_u8(a), vget_low_u8(b))),
                    vpaddlq_u16(vmull_high_u8(a, b)),
                )
            }, a.zip(b, Word::dot4_unsigned))
        }
    }
}

/// What every x86-64 processor has: SSE2.
#[cfg(target_arch = "x86_64")]
mod sse2 {
    use super::*;
    use std::arch::x86_64::*;

    impl NumberRows<Usual> for f32 {
        rows! { Number, 4, __m128;
            add_row add |a, b| _mm_add_ps(a, b);
            sub_row sub |a, b| _mm_sub_ps(a, b);
            mul_row mul |a, b| _mm_mul_ps(a, b);
            div_row div |a, b| _mm_div_ps(a, b);
            neg_row neg |a| _mm_xor_ps(a, _mm_set1_ps(-0.0));
            abs_row abs |a| _mm_andnot_ps(_mm_set1_ps(-0.0), a);
        }
        comparisons! { 4, __m128, __m128;
            eq_row eq |a, b| _mm_cmpeq_ps(a, b);
            ne_row ne |a, b| _mm_cmpneq_ps(a, b);
            lt_row lt |a, b| _mm_cmplt_ps(a, b);
            le_row le |a, b| _mm_cmple_ps(a, b);
            gt_row gt |a, b| _mm_cmpgt_ps(a, b);
            ge_row ge |a, b| _mm_cmpge_ps(a, b);
        }
    }

    impl FloatRows<Usual> for f32 {
        rows! { Float, 4, __m128;
            sqrt_row sqrt |a| _mm_sqrt_ps(a);
            rsqrt_row rsqrt |a| _mm_div_ps(_mm_set1_ps(1.0), _mm_sqrt_ps(a));
        }
    }

    impl NumberRows<Usual> for f64 {
        rows! { Number, 2, __m128d;
            add_row add |a, b| _mm_add_pd(a, b);
            sub_row sub |a, b| _mm_sub_pd(a, b);
            mul_row mul |a, b| _mm_mul_pd(a, b);
            div_row div |a, b| _mm_div_pd(a, b);
        }
    }

    impl FloatRows<Usual> for f64 {}

    macro_rules! integers {
        ($($type:ty),*) => {
            $(
                impl NumberRows<Usual> for $type {
                    rows! { Number, 4, __m128i;
                        add_row add |a, b| _mm_add_epi32(a, b);
                        sub_row sub |a, b| _mm_sub_epi32(a, b);
                    }
                    comparisons! { 4, __m128i, __m128i;
                        eq_row eq |a, b| _mm_cmpeq_epi32(a, b);
                    }
                }

                impl IntegerRows<Usual> for $type {
                    rows! { Integer, 4, __m128i;
                        and_row and |a, b| _mm_and_si128(a, b);
                        or_row or |a, b| _mm_or_si128(a, b);
                        xor_row xor |a, b| _mm_xor_si128(a, b);
                        not_row not |a| _mm_xor_si128(a, _mm_set1_epi32(-1));
                    }
                }
            )*
        };
    }

    integers!(i32, u32);

    impl Vectors for Usual {
        #[inline(always)]
        unsafe fn i32_to_f32<const N: usize>(a: Lanes<i32, N>) -> Lanes<f32, N> {
            registers!(4: |a: __m128i| -> __m128 { _mm_cvtepi32_ps(a) }, a.map(Convert::convert))
        }

        #[inline(always)]
        unsafe fn select<T: Copy, const N: usize>(mask: Mask<N>, yes: Lanes<T, N>, no: Lanes<T, N>) -> Lanes<T, N> {
            if size_of::<T>() != 4 {
                return mask.select(yes, no);
            }
            registers!(4: |mask: __m128i, yes: __m128i, no: __m128i| -> __m128i {
                _mm_or_si128(_mm_and_si128(mask, yes), _mm_andnot_si128(mask, no))
            }, mask.select(yes, no))
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    plain! { AVX2:
        NumberRows for i8, u8, i16, u16, i64, u64;
        IntegerRows for i8, u8, i16, u16, i64, u64;
    }

    impl NumberRows<AVX2> for f32 {
        rows! { Number, 8, __m256;
            add_row add |a, b| _mm256_add_ps(a, b);
            sub_row sub |a, b| _mm256_sub_ps(a, b);
            mul_row mul |a, b| _mm256_mul_ps(a, b);
            div_row div |a, b| _mm256_div_ps(a, b);
            // (The instructions give `b` unless `a` is less, also if one is a NaN.)
            min_row min |a, b| _mm256_blendv_ps(_mm256_min_ps(a, b), a, _mm256_cmp_ps::<_CMP_UNORD_Q>(b, b));
            max_row max |a, b| _mm256_blendv_ps(_mm256_max_ps(a, b), a, _mm256_cmp_ps::<_CMP_UNORD_Q>(b, b));
            neg_row neg |a| _mm256_xor_ps(a, _mm256_set1_ps(-0.0));
            abs_row abs |a| _mm256_andnot_ps(_mm256_set1_ps(-0.0), a);
        }
        comparisons! { 8, __m256, __m256;
            eq_row eq |a, b| _mm256_cmp_ps::<_CMP_EQ_OQ>(a, b);
            ne_row ne |a, b| _mm256_cmp_ps::<_CMP_NEQ_UQ>(a, b);
            lt_row lt |a, b| _mm256_cmp_ps::<_CMP_LT_OQ>(a, b);
            le_row le |a, b| _mm256_cmp_ps::<_CMP_LE_OQ>(a, b);
            gt_row gt |a, b| _mm256_cmp_ps::<_CMP_GT_OQ>(a, b);
            ge_row ge |a, b| _mm256_cmp_ps::<_CMP_GE_OQ>(a, b);
        }
    }

    impl FloatRows<AVX2> for f32 {
        rows! { Float, 8, __m256;
            floor_row floor |a| _mm256_floor_ps(a);
            ceil_row ceil |a| _mm256_ceil_ps(a);
            round_row round |a| _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(a);
            trunc_row trunc |a| _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(a);
            sqrt_row sqrt |a| _mm256_sqrt_ps(a);
            rsqrt_row rsqrt |a| _mm256_div_ps(_mm256_set1_ps(1.0), _mm256_sqrt_ps(a));
            fma_row fma |a, b, c| _mm256_fmadd_ps(a, b, c);
        }
    }

    impl NumberRows<AVX2> for f64 {
        rows! { Number, 4, __m256d;
            add_row add |a, b| _mm256_add_pd(a, b);
            sub_row sub |a, b| _mm256_sub_pd(a, b);
            mul_row mul |a, b| _mm256_mul_pd(a, b);
            div_row div |a, b| _mm256_div_pd(a, b);
        }
    }

    impl FloatRows<AVX2> for f64 {
        rows! { Float, 4, __m256d;
            sqrt_row sqrt |a| _mm256_sqrt_pd(a);
            fma_row fma |a, b, c| _mm256_fmadd_pd(a, b, c);
        }
    }

    macro_rules! integers {
        ($type:ty, $min:ident, $max:ident, $shr:ident) => {
            impl NumberRows<AVX2> for $type {
                rows! { Number, 8, __m256i;
                    add_row add |a, b| _mm256_add_epi32(a, b);
                    sub_row sub |a, b| _mm256_sub_epi32(a, b);
                    mul_row mul |a, b| _mm256_mullo_epi32(a, b);
                    min_row min |a, b| $min(a, b);
                    max_row max |a, b| $max(a, b);
                }
                comparisons! { 8, __m256i, __m256i;
                    eq_row eq |a, b| _mm256_cmpeq_epi32(a, b);
                    ne_row ne |a, b| _mm256_xor_si256(_mm256_cmpeq_epi32(a, b), _mm256_set1_epi32(-1));
                    // What is not less is the larger one of both.
                    lt_row lt |a, b| _mm256_xor_si256(_mm256_cmpeq_epi32($max(a, b), a), _mm256_set1_epi32(-1));
                    le_row le |a, b| _mm256_cmpeq_epi32($max(a, b), b);
                    gt_row gt |a, b| _mm256_xor_si256(_mm256_cmpeq_epi32($max(a, b), b), _mm256_set1_epi32(-1));
                    ge_row ge |a, b| _mm256_cmpeq_epi32($max(a, b), a);
                }
            }

            impl IntegerRows<AVX2> for $type {
                rows! { Integer, 8, __m256i;
                    and_row and |a, b| _mm256_and_si256(a, b);
                    or_row or |a, b| _mm256_or_si256(a, b);
                    xor_row xor |a, b| _mm256_xor_si256(a, b);
                    not_row not |a| _mm256_xor_si256(a, _mm256_set1_epi32(-1));
                    shl_row shl |a, b| _mm256_sllv_epi32(a, _mm256_and_si256(b, _mm256_set1_epi32(31)));
                    shr_row shr |a, b| $shr(a, _mm256_and_si256(b, _mm256_set1_epi32(31)));
                }
            }
        };
    }

    integers!(u32, _mm256_min_epu32, _mm256_max_epu32, _mm256_srlv_epi32);
    integers!(i32, _mm256_min_epi32, _mm256_max_epi32, _mm256_srav_epi32);

    impl Vectors for AVX2 {
        #[inline(always)]
        unsafe fn select<T: Copy, const N: usize>(mask: Mask<N>, yes: Lanes<T, N>, no: Lanes<T, N>) -> Lanes<T, N> {
            if size_of::<T>() != 4 {
                return mask.select(yes, no);
            }
            registers!(8: |mask: __m256, yes: __m256, no: __m256| -> __m256 { _mm256_blendv_ps(no, yes, mask) },
                mask.select(yes, no))
        }

        #[inline(always)]
        unsafe fn i32_to_f32<const N: usize>(a: Lanes<i32, N>) -> Lanes<f32, N> {
            registers!(8: |a: __m256i| -> __m256 { _mm256_cvtepi32_ps(a) }, a.map(Convert::convert))
        }

        #[inline(always)]
        unsafe fn u32_to_f32<const N: usize>(a: Lanes<u32, N>) -> Lanes<f32, N> {
            registers!(8: |a: __m256i| -> __m256 {{
                // Both halves are exact, and only their sum is rounded.
                let low = _mm256_cvtepi32_ps(_mm256_and_si256(a, _mm256_set1_epi32(0xffff)));
                let high = _mm256_cvtepi32_ps(_mm256_srli_epi32::<16>(a));
                _mm256_fmadd_ps(high, _mm256_set1_ps(65536.0), low)
            }}, a.map(Convert::convert))
        }

        #[inline(always)]
        unsafe fn f32_to_i32<const N: usize>(a: Lanes<f32, N>) -> Lanes<i32, N> {
            registers!(8: |a: __m256| -> __m256i {{
                // What is outside becomes the least number: right if it is too small.
                let number = _mm256_cvttps_epi32(a);
                let too_large = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(a, _mm256_set1_ps(2147483648.0)));
                let is_number = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_ORD_Q>(a, a));
                _mm256_and_si256(_mm256_xor_si256(number, too_large), is_number)
            }}, a.map(Convert::convert))
        }

        #[inline(always)]
        unsafe fn halves_to_f32<const N: usize>(a: Lanes<u16, N>) -> Lanes<f32, N> {
            registers!(8: |a: __m128i| -> __m256 { _mm256_cvtph_ps(a) }, a.map(Half::from_word))
        }

        #[inline(always)]
        unsafe fn f32_to_halves<const N: usize>(a: Lanes<f32, N>) -> Lanes<u16, N> {
            registers!(8: |a: __m256| -> __m128i { _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(a) },
                a.map(Half::to_word))
        }

        #[inline(always)]
        unsafe fn dot4_signed<const N: usize>(a: Lanes<u32, N>, b: Lanes<u32, N>) -> Lanes<i32, N> {
            registers!(8: |a: __m256i, b: __m256i| -> __m256i {{
                let low = _mm256_madd_epi16(
                    _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a)),
                    _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b)),
                );
                let high = _mm256_madd_epi16(
                    _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(a)),
                    _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(b)),
                );
                // (The sums come in halves of the registers, in turns.)
                _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_hadd_epi32(low, high))
            }}, a.zip(b, Word::dot4_signed))
        }

        #[inline(always)]
        unsafe fn dot4_unsigned<const N: usize>(a: Lanes<u32, N>, b: Lanes<u32, N>) -> Lanes<u32, N> {
            registers!(8: |a: __m256i, b: __m256i| -> __m256i {{
                let low = _mm256_madd_epi16(
                    _mm256_cvtepu8_epi16(_mm256_castsi256_si128(a)),
                    _mm256_cvtepu8_epi16(_mm256_castsi256_si128(b)),
                );
                let high = _mm256_madd_epi16(
                    _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(a)),
                    _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(b)),
                );
                _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_hadd_epi32(low, high))
            }}, a.zip(b, Word::dot4_unsigned))
        }
    }
}
