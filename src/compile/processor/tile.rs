//! Matrix products for processors, in vectors as wide as they have. The
//! interpreter takes a step for each operation, and compiled kernels keep to
//! 256 bits, but this code is chosen for the processor when it runs.

use crate::ir::{Scalar, Tile, TileShape};
use half::f16;
use half::slice::HalfFloatSliceExt;
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// `sum += a * b` for three tiles.
pub(super) type Multiply = unsafe extern "C" fn(sum: *mut f32, a: *const f32, b: *const f32) -> u64;

/// Reads a tile from memory, or writes it there. The stride is in elements.
pub(super) type Transfer = unsafe extern "C" fn(tile: *mut f32, memory: *mut u8, stride: u64) -> u64;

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

/// Tiles of the CPU backend. Each subgroup keeps its own as rows of `f32`.
pub(super) struct ProcessorTile;

impl ProcessorTile {
    const INNER: usize = 64;
    const NARROW: [usize; 2] = [12, 32];
    /// For short batches and products with fewer than 32 columns.
    const SMALL: [usize; 2] = [8, 16];
    /// Rows and columns of the products that Apple's own library computes. Its
    /// matrix units need larger tiles.
    const WIDE: [usize; 2] = [32, 64];

    /// The products there is code for, the fastest first; some only where the
    /// system has Apple's library.
    pub fn shapes(apple: bool) -> Vec<TileShape> {
        let sizes: &[_] = if apple { &[Self::WIDE, Self::NARROW, Self::SMALL] } else { &[Self::NARROW, Self::SMALL] };
        let shape = |[rows, columns]: [usize; 2], a| TileShape {
            rows: rows as u32,
            inner: Self::INNER as u32,
            columns: columns as u32,
            a,
            b: a,
            accumulator: Scalar::F32,
        };
        sizes.iter().flat_map(|size| [Scalar::F32, Scalar::F16].map(|scalar| shape(*size, scalar))).collect()
    }

    /// Bytes a tile takes.
    pub const fn size(tile: &Tile) -> u32 {
        tile.rows() * tile.columns() * size_of::<f32>() as u32
    }

    /// Whether there is code for the vectors of this processor, and not only
    /// what works on every one.
    pub fn has_vectors() -> bool {
        cfg_select! {
            any(target_arch = "x86", target_arch = "x86_64") => {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                    && std::arch::is_x86_feature_detected!("f16c")
            }
            _ => { cfg!(target_arch = "aarch64") }
        }
    }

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

    #[cfg(target_arch = "x86_64")]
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

    // (With 32 bits there are only eight registers.)
    #[cfg(target_arch = "x86")]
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

    /// Sets the sums to zero.
    ///
    /// # Safety
    ///
    /// The tile has so many sums.
    pub unsafe extern "C" fn clear(tile: *mut f32, elements: u64) -> u64 {
        // SAFETY: the caller vouches for the tile.
        unsafe { tile.write_bytes(0, elements as usize) };
        0
    }

    pub fn transfer(tile: &Tile, is_load: bool, transposed: bool) -> Transfer {
        macro_rules! choose {
            ($half:ty: $($rows:literal x $columns:literal),*) => {
                match (tile.rows(), tile.columns(), tile.scalar(), is_load, transposed) {
                    $(
                        ($rows, $columns, Scalar::F16, true, false) => Self::load::<$half, $rows, $columns, false>,
                        ($rows, $columns, Scalar::F16, true, true) => Self::load::<$half, $rows, $columns, true>,
                        ($rows, $columns, Scalar::F16, false, false) => Self::store::<$half, $rows, $columns, false>,
                        ($rows, $columns, Scalar::F16, false, true) => Self::store::<$half, $rows, $columns, true>,
                        ($rows, $columns, _, true, false) => Self::load::<f32, $rows, $columns, false>,
                        ($rows, $columns, _, true, true) => Self::load::<f32, $rows, $columns, true>,
                        ($rows, $columns, _, false, false) => Self::store::<f32, $rows, $columns, false>,
                        ($rows, $columns, _, false, true) => Self::store::<f32, $rows, $columns, true>,
                    )*
                    _ => unreachable!("tiles of other shapes than `shapes` says"),
                }
            };
        }
        // Factors and sums of every shape.
        if Self::has_vectors() {
            choose!(f16: 12 x 64, 64 x 32, 12 x 32, 32 x 64, 64 x 64, 8 x 64, 64 x 16, 8 x 16)
        } else {
            choose!(PlainHalf: 12 x 64, 64 x 32, 12 x 32, 32 x 64, 64 x 64, 8 x 64, 64 x 16, 8 x 16)
        }
    }

    /// # Safety
    ///
    /// `N` elements lie at `from`, which may be any address.
    #[inline(always)]
    unsafe fn widen_line<T: Stored, const N: usize>(from: *const T, to: &mut [f32; N]) {
        let from = from.cast::<[T; N]>();
        // SAFETY: the caller vouches for the elements, and a reference is only made if it is
        // aligned.
        unsafe { if from.is_aligned() { T::widen(&*from, to) } else { T::widen(&from.read_unaligned(), to) } }
    }

    /// # Safety
    ///
    /// `N` elements can be written to `to`, which may be any address.
    #[inline(always)]
    unsafe fn narrow_line<T: Stored, const N: usize>(from: &[f32; N], to: *mut T) {
        let to = to.cast::<[T; N]>();
        if to.is_aligned() {
            // SAFETY: the caller vouches for the elements, and any bits are right for them.
            T::narrow(from, unsafe { &mut *to });
        } else {
            let mut line = [T::default(); N];
            T::narrow(from, &mut line);
            // SAFETY: as above.
            unsafe { to.write_unaligned(line) };
        }
    }

    unsafe extern "C" fn load<T: Stored, const R: usize, const C: usize, const TRANSPOSED: bool>(
        tile: *mut f32,
        from: *mut u8,
        stride: u64,
    ) -> u64 {
        let from = from.cast::<T>();
        // SAFETY: the caller gives a tile of this size, and memory where all of
        // its rows, or columns, can be read.
        unsafe {
            let tile = &mut *tile.cast::<[[f32; C]; R]>();
            if TRANSPOSED {
                for column in 0..C {
                    let mut line = [0.0f32; R];
                    Self::widen_line(from.wrapping_add(column * stride as usize), &mut line);
                    for (row, value) in tile.iter_mut().zip(line) {
                        row[column] = value;
                    }
                }
            } else {
                for (row, line) in tile.iter_mut().enumerate() {
                    Self::widen_line(from.wrapping_add(row * stride as usize), line);
                }
            }
        }
        0
    }

    unsafe extern "C" fn store<T: Stored, const R: usize, const C: usize, const TRANSPOSED: bool>(
        tile: *mut f32,
        to: *mut u8,
        stride: u64,
    ) -> u64 {
        let to = to.cast::<T>();
        // SAFETY: as in `load`, for writing.
        unsafe {
            let tile = &*tile.cast::<[[f32; C]; R]>();
            if TRANSPOSED {
                #[allow(clippy::needless_range_loop)]
                for column in 0..C {
                    let line: [f32; R] = std::array::from_fn(|row| tile[row][column]);
                    Self::narrow_line(&line, to.wrapping_add(column * stride as usize));
                }
            } else {
                for (row, line) in tile.iter().enumerate() {
                    Self::narrow_line(line, to.wrapping_add(row * stride as usize));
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
trait Stored: Copy + Default {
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

/// On processors with vectors of their own ([`ProcessorTile::has_vectors`]).
impl Stored for f16 {
    fn widen(from: &[Self], to: &mut [f32]) {
        let whole = Halves::widen_all(from, to);
        from[whole..].convert_to_f32_slice(&mut to[whole..]);
    }

    fn narrow(from: &[f32], to: &mut [Self]) {
        to.convert_from_f32_slice(from);
    }
}

/// A half on all other processors.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
struct PlainHalf(f16);

impl Stored for PlainHalf {
    fn widen(from: &[Self], to: &mut [f32]) {
        from.iter().zip(to).for_each(|(from, to)| *to = from.0.to_f32());
    }

    fn narrow(from: &[f32], to: &mut [Self]) {
        from.iter().zip(to).for_each(|(from, to)| to.0 = f16::from_f32(*from));
    }
}

/// Some halves at a time.
struct Halves;

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little"))))]
impl Halves {
    fn widen_all(_from: &[f16], _to: &mut [f32]) -> usize {
        0
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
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
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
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
    /// As above, and the processor has the instructions.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx,f16c")]
    unsafe fn widen(from: *const f16, to: *mut f32) {
        // SAFETY: the caller vouches for the memory.
        unsafe { _mm256_storeu_ps(to, _mm256_cvtph_ps(_mm_loadu_si128(from.cast()))) }
    }
}
