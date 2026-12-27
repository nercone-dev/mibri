//! What kernels are built for.

use super::super::*;
use crate::device::BackendKind;

/// How kernels reach textures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureModel {
    /// The target samples textures itself.
    Hardware,
    /// Textures are plain memory, which kernels decode and filter.
    Memory,
}

/// How a target makes an `f16` of an `f64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HalfCast {
    /// With one instruction.
    Direct,
    /// The same, but numbers that are too large for an `f32` become NaN (Mesa).
    Limited,
    /// By way of an `f32`.
    Stepwise,
}

/// What a kernel is being built for. A kernel may look at it to choose between
/// algorithms; the portable parts of the kernel language already do.
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    pub backend: BackendKind,
    /// Out-of-bounds loads give zero and stores do nothing. Without it they
    /// are undefined behaviour.
    pub checked: bool,
    pub subgroup_size: u32,
    pub textures: TextureModel,
    /// Whether `exp`, `sin` and the like, and the remainder of floats, are computed by
    /// Mibri's own functions instead of the target's.
    pub own_math: bool,
    /// Whether a fused multiply-add is one instruction, so that products and
    /// sums are fused where the kernel does not ask for precision.
    pub fma: bool,
    /// Whether that is sure to round only once.
    pub exact_fma: bool,
    /// The types whose values the lanes of a subgroup can put together at
    /// once. Others are made of shuffles.
    pub reductions: &'static [Scalar],
    /// Whether 32-bit float atomic addition exists; otherwise it is a loop of
    /// compare-exchanges.
    pub float_atomics: bool,
    /// Whether atomic operations on 32-bit floats exist in shared memory, too. Otherwise they
    /// work on the bits there.
    pub shared_float_atomics: bool,
    /// The types smaller than a word that take a whole one in shared memory.
    pub shared_words: &'static [Scalar],
    /// How an `f64` becomes an `f16`.
    pub halves: HalfCast,
    /// Whether one invocation that goes through a long piece of memory is as good
    /// as many that share it.
    pub long_loops: bool,
    /// Matrix tile products the target has instructions for.
    pub tiles: Vec<TileShape>,
    /// What the address of a tile in a buffer and the bytes from row to row (or
    /// column to column) must be multiples of.
    pub tile_alignment: u32,
    /// Most workgroups along each axis that the device starts at once. Larger
    /// dispatches are split. All of them if it is `u32::MAX`, and then
    /// `max_invocations` has to be `None`.
    pub max_groups: [u32; 3],
    /// Most invocations along an axis that the device starts at once, if it
    /// matters how large the workgroups are.
    pub max_invocations: Option<u32>,
    /// Most blocks inside of each other.
    pub deepest: u32,
}

impl Target {
    /// Most blocks inside of each other on any target. Whatever goes through a kernel does
    /// so recursively, and a thread has only so much stack. Metal's own compiler ends at 256.
    pub const DEEPEST: u32 = 200;

    /// The types of 32 bits, which most GPUs have [`reductions`](Self::reductions)
    /// for.
    pub const WORDS: &[Scalar] = &[Scalar::I32, Scalar::U32, Scalar::F32];

    /// The same and smaller ones.
    pub const UP_TO_WORDS: &[Scalar] =
        &[Scalar::I8, Scalar::U8, Scalar::I16, Scalar::U16, Scalar::I32, Scalar::U32, Scalar::F16, Scalar::F32];

    /// Most workgroups of a size that the device starts at once.
    pub fn groups_at_once(&self, workgroup: [u32; 3]) -> [u32; 3] {
        std::array::from_fn(|axis| {
            let most = self.max_invocations.map_or(u32::MAX, |most| most / workgroup[axis].max(1));
            self.max_groups[axis].min(most).max(1)
        })
    }
}

/// A matrix product `accumulator (rows x columns) += a (rows x inner) * b
/// (inner x columns)` a target computes with one instruction or a few.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileShape {
    pub rows: u32,
    pub inner: u32,
    pub columns: u32,
    pub a: Scalar,
    pub b: Scalar,
    pub accumulator: Scalar,
}
