//! Products of tiles.

use super::{Multiply, ProcessorTile};
use crate::ir::TileShape;
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Writes a function that multiplies tiles with one kind of vectors, of `$lanes`
/// numbers. `STEP` and `$vectors` of columns are what the registers can hold
/// the sums of. The instructions are named, and loops count by themselves:
/// whether the compiler finds vectors in plainer code depends on how a program
/// is built.
macro_rules! multiply {
    (
        $(#[$feature:meta])* $name:ident, $register:ty, $lanes:literal, $vectors:literal,
        $zero:expr, $load:expr, $splat:expr, $add_product:expr, $add:expr, $store:expr
    ) => {
        $(#[$feature])*
        unsafe extern "C" fn $name<const ROWS: usize, const COLUMNS: usize, const STEP: usize>(sum: *mut f32, a: *const f32, b: *const f32) -> u64 {
            const WIDTH: usize = $lanes * $vectors;
            const { assert!(ROWS.is_multiple_of(STEP) && COLUMNS.is_multiple_of(WIDTH)) };
            let (mut row, mut column) = (0, 0);
            while column < COLUMNS {
                // SAFETY: the caller gives three whole tiles, and the processor
                // has the instructions.
                unsafe {
                    let mut held: [[$register; $vectors]; STEP] = [[$zero; $vectors]; STEP];
                    let mut k = 0;
                    while k < ProcessorTile::INNER {
                        let right = b.add(k * COLUMNS + column);
                        let mut r = 0;
                        while r < STEP {
                            let left = $splat(*a.add((row + r) * ProcessorTile::INNER + k));
                            let mut v = 0;
                            while v < $vectors {
                                held[r][v] = $add_product(held[r][v], left, $load(right.add(v * $lanes)));
                                v += 1;
                            }
                            r += 1;
                        }
                        k += 1;
                    }
                    let mut n = 0;
                    while n < STEP * $vectors {
                        let (r, v) = (n / $vectors, n % $vectors);
                        let place = sum.add((row + r) * COLUMNS + column + v * $lanes);
                        $store(place, $add($load(place), held[r][v]));
                        n += 1;
                    }
                }
                row += STEP;
                if row == ROWS {
                    row = 0;
                    column += WIDTH;
                }
            }
            0
        }
    };
}

impl ProcessorTile {
    /// The function for products of this shape, one of [`shapes`](Self::shapes).
    pub fn multiply(shape: &TileShape) -> Multiply {
        #[cfg(target_vendor = "apple")]
        if [shape.rows, shape.columns] == Self::WIDE.map(|n| n as u32) {
            return Self::multiply_wide;
        }
        let small = [shape.rows, shape.columns] == Self::SMALL.map(|n| n as u32);
        debug_assert!(small || [shape.rows, shape.columns] == Self::NARROW.map(|n| n as u32));
        macro_rules! product {
            ($name:ident, $step:literal, $short:literal) => {
                if small {
                    Self::$name::<{ Self::SMALL[0] }, { Self::SMALL[1] }, $short>
                } else {
                    Self::$name::<{ Self::NARROW[0] }, { Self::NARROW[1] }, $step>
                }
            };
        }
        cfg_select! {
            any(target_arch = "x86", target_arch = "x86_64") => {
                if !Self::has_vectors() {
                    return product!(multiply_any, 2, 2);
                }
                #[cfg(target_arch = "x86_64")]
                if !small && std::arch::is_x86_feature_detected!("avx512f") {
                    return Self::multiply_avx512::<{Self::NARROW[0]}, {Self::NARROW[1]}, 12>;
                }
                #[cfg(target_arch = "x86_64")]
                { product!(multiply_avx2, 6, 4) }
                // (With 32 bits there are only eight registers.)
                #[cfg(target_arch = "x86")]
                { product!(multiply_avx2, 3, 2) }
            }
            target_arch = "aarch64" => { product!(multiply_neon, 6, 4) }
            _ => { product!(multiply_any, 2, 2) }
        }
    }

    // Few sums at a time: some processors have eight registers.
    #[cfg(not(target_arch = "aarch64"))]
    multiply!(
        multiply_any,
        [f32; 4],
        4,
        2,
        [0.0; 4],
        |from: *const f32| from.cast::<[f32; 4]>().read(),
        |value: f32| [value; 4],
        |sum: [f32; 4], a: [f32; 4], b: [f32; 4]| std::array::from_fn(|i| sum[i] + a[i] * b[i]),
        |a: [f32; 4], b: [f32; 4]| std::array::from_fn(|i| a[i] + b[i]),
        |to: *mut f32, value: [f32; 4]| to.cast::<[f32; 4]>().write(value)
    );

    #[cfg(target_arch = "aarch64")]
    multiply!(
        multiply_neon,
        float32x4_t,
        4,
        4,
        vdupq_n_f32(0.0),
        vld1q_f32,
        vdupq_n_f32,
        vfmaq_f32,
        vaddq_f32,
        vst1q_f32
    );

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    multiply!(
        #[target_feature(enable = "avx2,fma")]
        multiply_avx2,
        __m256,
        8,
        2,
        _mm256_setzero_ps(),
        _mm256_loadu_ps,
        _mm256_set1_ps,
        |sum, a, b| _mm256_fmadd_ps(a, b, sum),
        _mm256_add_ps,
        _mm256_storeu_ps
    );

    #[cfg(target_arch = "x86_64")]
    multiply!(
        #[target_feature(enable = "avx512f")]
        multiply_avx512,
        __m512,
        16,
        2,
        _mm512_setzero_ps(),
        _mm512_loadu_ps,
        _mm512_set1_ps,
        |sum, a, b| _mm512_fmadd_ps(a, b, sum),
        _mm512_add_ps,
        _mm512_storeu_ps
    );

    #[cfg(target_vendor = "apple")]
    unsafe extern "C" fn multiply_wide(sum: *mut f32, a: *const f32, b: *const f32) -> u64 {
        let [rows, columns] = Self::WIDE.map(|n| n as i32);
        let inner = Self::INNER as i32;
        // SAFETY: the caller gives three whole tiles of these sizes.
        unsafe {
            blas::cblas_sgemm(
                blas::ROW_MAJOR,
                blas::NO_TRANSPOSE,
                blas::NO_TRANSPOSE,
                rows,
                columns,
                inner,
                1.0,
                a,
                inner,
                b,
                columns,
                1.0,
                sum,
                columns,
            );
        }
        0
    }
}

/// Apple's library for matrices, a part of the system. It is the only documented
/// way to the matrix units of processors before the M4, and as fast as any on later
/// ones.
#[cfg(target_vendor = "apple")]
mod blas {
    pub const ROW_MAJOR: i32 = 101;
    pub const NO_TRANSPOSE: i32 = 111;

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub fn cblas_sgemm(
            order: i32,
            transpose_a: i32,
            transpose_b: i32,
            rows: i32,
            columns: i32,
            inner: i32,
            alpha: f32,
            a: *const f32,
            line_a: i32,
            b: *const f32,
            line_b: i32,
            beta: f32,
            c: *mut f32,
            line_c: i32,
        );
    }
}
