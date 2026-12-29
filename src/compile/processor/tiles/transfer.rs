//! Tiles on their way from and to memory, where they may consist of halves.

use super::{ProcessorTile, Transfer};
use crate::ir::{Scalar, Tile};
use half::f16;
use half::slice::HalfFloatSliceExt;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

impl ProcessorTile {
    /// The function that loads or stores a tile.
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
