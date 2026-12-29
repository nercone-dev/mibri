//! Vectors of 128 bits on x86-64.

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
    unsafe fn select<T: Copy, const N: usize>(mask: Mask<N>, yes: Lanes<T, N>, no: Lanes<T, N>) -> Lanes<T, N> {
        if size_of::<T>() != 4 {
            return mask.select(yes, no);
        }
        registers!(4: |mask: __m128i, yes: __m128i, no: __m128i| -> __m128i {
            _mm_or_si128(_mm_and_si128(mask, yes), _mm_andnot_si128(mask, no))
        }, mask.select(yes, no))
    }

    #[inline(always)]
    unsafe fn i32_to_f32<const N: usize>(a: Lanes<i32, N>) -> Lanes<f32, N> {
        registers!(4: |a: __m128i| -> __m128 { _mm_cvtepi32_ps(a) }, a.map(Convert::convert))
    }

    #[inline(always)]
    unsafe fn f32_to_i32_unchecked<const N: usize>(a: Lanes<f32, N>) -> Lanes<i32, N> {
        // SAFETY: passed on to the caller.
        registers!(4: |a: __m128| -> __m128i { _mm_cvttps_epi32(a) }, a.map(|a| Word::to_i32_unchecked(a)))
    }
}
