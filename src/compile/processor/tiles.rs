//! Matrix products for processors, in vectors as wide as they have. The
//! interpreter takes a step for each operation, and compiled kernels keep to
//! 256 bits, but this code is chosen for the processor when it runs.

mod multiply;
mod transfer;

use crate::ir::{Scalar, Tile, TileShape};

/// `sum += a * b` for three tiles.
pub(super) type Multiply = unsafe extern "C" fn(sum: *mut f32, a: *const f32, b: *const f32) -> u64;

/// Reads a tile from memory, or writes it there. The stride is in elements.
pub(super) type Transfer = unsafe extern "C" fn(tile: *mut f32, memory: *mut u8, stride: u64) -> u64;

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
}
