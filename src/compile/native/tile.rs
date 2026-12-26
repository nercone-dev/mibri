//! Matrix products for processors, in vectors as wide as they have. Cranelift
//! has no instructions for more than 128 bits, but this code comes from the
//! compiler of the library, once for each kind of processor.

use crate::ir::{Scalar, Tile, TileShape};
use half::f16;
use half::slice::HalfFloatSliceExt;
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Writes a function that multiplies tiles with one kind of vectors, of `$lanes`
/// numbers. `$rows` and `$vectors` of columns are what the registers can hold
/// the sums of. The instructions are named, and loops count by themselves:
/// whether the compiler finds vectors in plainer code depends on how a program
/// is built.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! multiply {
    (
        $(#[$feature:meta])* $name:ident, $register:ty, $lanes:literal, $rows:literal x $vectors:literal,
        $zero:expr, $load:expr, $splat:expr, $add_product:expr, $add:expr, $store:expr
    ) => {
        $(#[$feature])*
        unsafe extern "C" fn $name(sum: *mut f32, a: *const f32, b: *const f32) -> u64 {
            const WIDTH: usize = $lanes * $vectors;
            const { assert!(NativeTile::ROWS.is_multiple_of($rows) && NativeTile::COLUMNS.is_multiple_of(WIDTH)) };
            let (mut row, mut column) = (0, 0);
            while column < NativeTile::COLUMNS {
                // SAFETY: the caller gives three whole tiles, and the processor
                // has the instructions.
                unsafe {
                    let mut held: [[$register; $vectors]; $rows] = [[$zero; $vectors]; $rows];
                    let mut k = 0;
                    while k < NativeTile::INNER {
                        let right = b.add(k * NativeTile::COLUMNS + column);
                        let mut r = 0;
                        while r < $rows {
                            let left = $splat(*a.add((row + r) * NativeTile::INNER + k));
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
                    while n < $rows * $vectors {
                        let (r, v) = (n / $vectors, n % $vectors);
                        let place = sum.add((row + r) * NativeTile::COLUMNS + column + v * $lanes);
                        $store(place, $add($load(place), held[r][v]));
                        n += 1;
                    }
                }
                row += $rows;
                if row == NativeTile::ROWS {
                    row = 0;
                    column += WIDTH;
                }
            }
            0
        }
    };
}

/// Tiles of the CPU backend. Each subgroup keeps its own as rows of `f32`.
pub(super) struct NativeTile;

impl NativeTile {
    const ROWS: usize = 12;
    const INNER: usize = 64;
    const COLUMNS: usize = 32;
    /// Rows and columns of the products that Apple's own library computes. Its
    /// matrix units need larger tiles.
    #[cfg(target_vendor = "apple")]
    const WIDE: [usize; 2] = [32, 64];

    /// The products there is code for, the fastest first.
    pub fn shapes() -> Vec<TileShape> {
        if !Self::is_supported() {
            return Vec::new();
        }
        let sizes = [
            #[cfg(target_vendor = "apple")]
            Self::WIDE,
            [Self::ROWS, Self::COLUMNS],
        ];
        let shape = |[rows, columns]: [usize; 2], a| TileShape {
            rows: rows as u32,
            inner: Self::INNER as u32,
            columns: columns as u32,
            a,
            b: a,
            accumulator: Scalar::F32,
        };
        sizes.into_iter().flat_map(|size| [Scalar::F32, Scalar::F16].map(|scalar| shape(size, scalar))).collect()
    }

    /// Bytes a tile takes.
    pub const fn size(tile: &Tile) -> u32 {
        tile.rows() * tile.columns() * size_of::<f32>() as u32
    }

    #[cfg(target_arch = "x86_64")]
    fn is_supported() -> bool {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn is_supported() -> bool {
        cfg!(target_arch = "aarch64")
    }

    /// `extern "C" fn(sum, a, b) -> 0`: `sum += a * b` for three tiles.
    pub fn multiply(shape: &TileShape) -> usize {
        #[cfg(target_vendor = "apple")]
        if [shape.rows, shape.columns] == Self::WIDE.map(|n| n as u32) {
            return Self::multiply_wide as *const () as usize;
        }
        debug_assert_eq!([shape.rows, shape.columns], [Self::ROWS as u32, Self::COLUMNS as u32]);
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                Self::multiply_avx512 as *const () as usize
            } else {
                Self::multiply_avx2 as *const () as usize
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self::multiply_neon as *const () as usize
        }
        // There are no kernels for other processors, but the library is built
        // for them.
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            unreachable!("processors without `shapes`")
        }
    }

    #[cfg(target_arch = "aarch64")]
    multiply!(
        multiply_neon, float32x4_t, 4, 6 x 4,
        vdupq_n_f32(0.0), vld1q_f32, vdupq_n_f32, vfmaq_f32, vaddq_f32, vst1q_f32
    );

    #[cfg(target_arch = "x86_64")]
    multiply!(
        #[target_feature(enable = "avx2,fma")]
        multiply_avx2, __m256, 8, 6 x 2,
        _mm256_setzero_ps(), _mm256_loadu_ps, _mm256_set1_ps,
        |sum, a, b| _mm256_fmadd_ps(a, b, sum), _mm256_add_ps, _mm256_storeu_ps
    );

    #[cfg(target_arch = "x86_64")]
    multiply!(
        #[target_feature(enable = "avx512f")]
        multiply_avx512, __m512, 16, 12 x 2,
        _mm512_setzero_ps(), _mm512_loadu_ps, _mm512_set1_ps,
        |sum, a, b| _mm512_fmadd_ps(a, b, sum), _mm512_add_ps, _mm512_storeu_ps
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

    /// `extern "C" fn(tile, elements) -> 0`: sets the sums to zero.
    pub fn clear() -> usize {
        unsafe extern "C" fn clear(tile: *mut f32, elements: u64) -> u64 {
            // SAFETY: the caller gives a tile of so many sums.
            unsafe { tile.write_bytes(0, elements as usize) };
            0
        }
        clear as *const () as usize
    }

    /// `extern "C" fn(tile, memory, stride) -> 0`: reads the tile from memory, or
    /// writes it there.
    pub fn transfer(tile: &Tile, is_load: bool, transposed: bool) -> usize {
        macro_rules! choose {
            ($($rows:literal x $columns:literal),*) => {
                match (tile.rows(), tile.columns(), tile.scalar(), is_load, transposed) {
                    $(
                        ($rows, $columns, Scalar::F16, true, false) => Self::load::<f16, $rows, $columns, false> as *const (),
                        ($rows, $columns, Scalar::F16, true, true) => Self::load::<f16, $rows, $columns, true> as *const (),
                        ($rows, $columns, Scalar::F16, false, false) => Self::store::<f16, $rows, $columns, false> as *const (),
                        ($rows, $columns, Scalar::F16, false, true) => Self::store::<f16, $rows, $columns, true> as *const (),
                        ($rows, $columns, _, true, false) => Self::load::<f32, $rows, $columns, false> as *const (),
                        ($rows, $columns, _, true, true) => Self::load::<f32, $rows, $columns, true> as *const (),
                        ($rows, $columns, _, false, false) => Self::store::<f32, $rows, $columns, false> as *const (),
                        ($rows, $columns, _, false, true) => Self::store::<f32, $rows, $columns, true> as *const (),
                    )*
                    _ => unreachable!("tiles of other shapes than `shapes` says"),
                }
            };
        }
        // Factors and sums of every shape.
        choose!(12 x 64, 64 x 32, 12 x 32, 32 x 64, 64 x 64) as usize
    }

    unsafe extern "C" fn load<T: Stored, const R: usize, const C: usize, const TRANSPOSED: bool>(
        tile: *mut f32,
        from: *const T,
        stride: u64,
    ) -> u64 {
        // SAFETY: the caller gives a tile of this size, and memory where all of
        // its rows, or columns, can be read. Elements are at multiples of their
        // size.
        unsafe {
            let tile = &mut *tile.cast::<[[f32; C]; R]>();
            if TRANSPOSED {
                for column in 0..C {
                    let mut line = [0.0f32; R];
                    T::widen(std::slice::from_raw_parts(from.add(column * stride as usize), R), &mut line);
                    for (row, value) in tile.iter_mut().zip(line) {
                        row[column] = value;
                    }
                }
            } else {
                for (row, line) in tile.iter_mut().enumerate() {
                    T::widen(std::slice::from_raw_parts(from.add(row * stride as usize), C), line);
                }
            }
        }
        0
    }

    unsafe extern "C" fn store<T: Stored, const R: usize, const C: usize, const TRANSPOSED: bool>(
        tile: *const f32,
        to: *mut T,
        stride: u64,
    ) -> u64 {
        // SAFETY: as in `load`, for writing.
        unsafe {
            let tile = &*tile.cast::<[[f32; C]; R]>();
            if TRANSPOSED {
                #[allow(clippy::needless_range_loop)]
                for column in 0..C {
                    let line: [f32; R] = std::array::from_fn(|row| tile[row][column]);
                    T::narrow(&line, std::slice::from_raw_parts_mut(to.add(column * stride as usize), R));
                }
            } else {
                for (row, line) in tile.iter().enumerate() {
                    T::narrow(line, std::slice::from_raw_parts_mut(to.add(row * stride as usize), C));
                }
            }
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

/// What a tile in memory is made of.
trait Stored: Copy {
    fn widen(from: &[Self], to: &mut [f32]);
    fn narrow(from: &[f32], to: &mut [Self]);
}

impl Stored for f32 {
    fn widen(from: &[Self], to: &mut [f32]) {
        to.copy_from_slice(from);
    }

    fn narrow(from: &[f32], to: &mut [Self]) {
        to.copy_from_slice(from);
    }
}

impl Stored for f16 {
    fn widen(from: &[Self], to: &mut [f32]) {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let whole = Halves::widen_all(from, to);
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let whole = 0;
        from[whole..].convert_to_f32_slice(&mut to[whole..]);
    }

    fn narrow(from: &[f32], to: &mut [Self]) {
        to.convert_from_f32_slice(from);
    }
}

/// Some halves at a time.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct Halves;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl Halves {
    const LANES: usize = 8;

    /// Converts as many as this can at the start, and tells how many.
    fn widen_all(from: &[f16], to: &mut [f32]) -> usize {
        let whole = from.len().min(to.len()) / Self::LANES * Self::LANES;
        let mut i = 0;
        while i < whole {
            // SAFETY: so many elements follow in both.
            unsafe { Self::widen(from.as_ptr().add(i), to.as_mut_ptr().add(i)) };
            i += Self::LANES;
        }
        whole
    }

    /// # Safety
    ///
    /// There are [`LANES`](Self::LANES) elements at both places.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn widen(from: *const f16, to: *mut f32) {
        // SAFETY: the caller vouches for the memory. Every processor of this
        // architecture has the instruction, but Rust has no name for it yet.
        unsafe {
            std::arch::asm!(
                "ldr {halves:q}, [{from}]",
                "fcvtl {low:v}.4s, {halves:v}.4h",
                "fcvtl2 {high:v}.4s, {halves:v}.8h",
                "stp {low:q}, {high:q}, [{to}]",
                from = in(reg) from,
                to = in(reg) to,
                halves = out(vreg) _,
                low = out(vreg) _,
                high = out(vreg) _,
                options(nostack, preserves_flags),
            );
        }
    }

    /// # Safety
    ///
    /// As above, and the processor has the instructions, as for every tile.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,f16c")]
    unsafe fn widen(from: *const f16, to: *mut f32) {
        // SAFETY: the caller vouches for the memory.
        unsafe { _mm256_storeu_ps(to, _mm256_cvtph_ps(_mm_loadu_si128(from.cast()))) }
    }
}
