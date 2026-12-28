//! Vectors of 128 bits on AArch64.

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
