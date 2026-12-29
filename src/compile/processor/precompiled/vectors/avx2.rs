//! Vectors of 256 bits on x86-64.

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
    unsafe fn f32_to_u32<const N: usize>(a: Lanes<f32, N>) -> Lanes<u32, N> {
        registers!(8: |a: __m256| -> __m256i {{
            // (The instruction gives its second operand in place of a NaN.)
            let a = _mm256_max_ps(a, _mm256_setzero_ps());
            let half = _mm256_set1_ps(2147483648.0);
            // What is too large for a sign becomes 2^31, and the rest is added.
            let low = _mm256_cvttps_epi32(a);
            let high = _mm256_cvttps_epi32(_mm256_sub_ps(a, half));
            let number = _mm256_or_si256(low, _mm256_and_si256(high, _mm256_srai_epi32::<31>(low)));
            let too_large = _mm256_cmp_ps::<_CMP_GE_OQ>(a, _mm256_set1_ps(4294967296.0));
            _mm256_or_si256(number, _mm256_castps_si256(too_large))
        }}, a.map(Convert::convert))
    }

    #[inline(always)]
    unsafe fn f32_to_i32_unchecked<const N: usize>(a: Lanes<f32, N>) -> Lanes<i32, N> {
        // SAFETY: passed on to the caller.
        registers!(8: |a: __m256| -> __m256i { _mm256_cvttps_epi32(a) }, a.map(|a| Word::to_i32_unchecked(a)))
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
