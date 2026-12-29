//! Textures as plain memory, for devices without texture hardware.
//!
//! Kernels get a texture as the address of its descriptor, some `u32` that say where the texels
//! are and what they are like. A sampler is a few `u32` as well. This file has the layout of
//! texels and descriptors. `encoding` makes colours of the bits of a texel and the other way
//! round, `srgb` has the curve of sRGB, and `sampling` does what a sampler says.

mod encoding;
mod sampling;
mod srgb;

use super::{TextureDescriptor, TextureFormat};
use crate::backend::Allocation;
use crate::buffer::MemoryLocation;
use crate::commands::Commands;
use crate::error::Result;
use crate::kernel::{Expr, Float4, PointerValue, Variable, View, float4};
use mibri_macros::function;
use std::sync::{Arc, LazyLock};

/// Reads and writes textures that are plain memory.
///
/// Within a level, texels are packed row after row and layer after layer. All functions with
/// a `handle` take the address of a descriptor.
pub struct Texels;

/// The words of a descriptor.
impl Texels {
    // The address of the texels takes two words from 0 on.
    const WIDTH: u32 = 2;
    const HEIGHT: u32 = 3;
    /// Or the number of layers.
    const DEPTH: u32 = 4;
    const LEVELS: u32 = 5;
    /// A [`TextureFormat`].
    const FORMAT: u32 = 6;
    /// Bytes of a texel.
    const TEXEL_SIZE: u32 = 7;
    /// The byte offset of each level.
    const OFFSETS: u32 = 8;
    const MAX_LEVELS: u32 = 16;
    /// The linear value of each of the 256 codes of sRGB.
    const LINEAR: u32 = Self::OFFSETS + Self::MAX_LEVELS;
    const WORDS: u32 = Self::LINEAR + 256;
}

impl Texels {
    /// The bytes that all levels take.
    pub fn total_size(texture: &TextureDescriptor) -> u64 {
        Self::level_offset(texture, texture.levels)
    }

    /// Where a level starts, which is behind all before it.
    pub fn level_offset(texture: &TextureDescriptor, level: u32) -> u64 {
        // (Kernels read texels as whole words.)
        (0..level).map(|level| texture.level_size(level).next_multiple_of(16)).sum()
    }

    /// The descriptor of a texture whose texels are at `address`.
    pub fn descriptor(texture: &TextureDescriptor, address: u64) -> Vec<u32> {
        static LINEAR: LazyLock<[u32; 256]> =
            LazyLock::new(|| std::array::from_fn(|code| Texels::exact_linear(code as f32 / 255.0).to_bits()));
        let mut words = vec![
            address as u32,
            (address >> 32) as u32,
            texture.width,
            texture.height,
            texture.depth,
            texture.levels,
            texture.format as u32,
            texture.format.size(),
        ];
        words.extend((0..texture.levels).map(|level| Self::level_offset(texture, level) as u32));
        words.resize(Self::LINEAR as usize, 0);
        words.extend(*LINEAR);
        words
    }

    /// Memory that gets the words of a descriptor when `commands` run.
    pub fn upload(commands: &mut Commands, words: &[u32]) -> Result<Arc<dyn Allocation>> {
        let bytes: &[u8] = bytemuck::cast_slice(words);
        let memory = commands.device().allocate(bytes.len() as u64, MemoryLocation::Device)?;
        commands.upload_bytes(memory.clone(), 0, bytes)?;
        Ok(memory)
    }

    fn words(handle: Expr<u64>, length: u32) -> View<u32> {
        // SAFETY: handles are made by `Texture` and `Sampler`, which the
        // invocation keeps alive, with at least this many words.
        unsafe { PointerValue::from_address(handle).view(length) }
    }

    /// Where the texels are.
    fn address(descriptor: View<u32>) -> Expr<u64> {
        let (low, high) = (descriptor.at(0).get(), descriptor.at(1).get());
        low.cast::<u64>() | high.cast::<u64>() << 32
    }

    /// Width, height, depth and levels.
    pub fn size(handle: Expr<u64>) -> [Expr<u32>; 4] {
        let descriptor = Self::words(handle, Self::WORDS);
        [Self::WIDTH, Self::HEIGHT, Self::DEPTH, Self::LEVELS].map(|word| descriptor.at(word).get())
    }

    /// The size of a level along the axis that this word of the descriptor is about.
    #[function]
    fn extent(descriptor: &[u32], #[constant] axis: u32, level: u32) -> u32 {
        (descriptor[axis] >> level).max(1)
    }

    /// The bytes before a texel.
    #[function]
    fn offset(descriptor: &[u32], x: u32, y: u32, z: u32, level: u32) -> u32 {
        let width = Texels::extent(descriptor, Texels::WIDTH, level);
        let height = Texels::extent(descriptor, Texels::HEIGHT, level);
        descriptor[Texels::OFFSETS + level.min(Texels::MAX_LEVELS - 1)]
            + ((z * height + y) * width + x) * descriptor[Texels::TEXEL_SIZE]
    }

    /// One texel; zero outside.
    #[function]
    pub fn load(handle: u64, #[constant] volume: bool, x: u32, y: u32, z: u32, level: u32) -> Float4 {
        let descriptor = Texels::words(handle, Texels::WORDS);
        let shift = level.min(31);
        let depth = if volume { Texels::extent(descriptor, Texels::DEPTH, shift) } else { descriptor[Texels::DEPTH] };
        let inside = level < descriptor[Texels::LEVELS]
            && x < Texels::extent(descriptor, Texels::WIDTH, shift)
            && y < Texels::extent(descriptor, Texels::HEIGHT, shift)
            && z < depth;
        let mut texel = float4(0.0, 0.0, 0.0, 0.0);
        if inside {
            texel = Texels::decode_any(descriptor, Texels::offset(descriptor, x, y, z, level));
        }
        texel
    }

    /// Writes a texel of the first level, which must exist.
    #[function]
    pub fn store(handle: u64, x: u32, y: u32, color: Float4) {
        let descriptor = Texels::words(handle, Texels::WORDS);
        let address = Texels::address(descriptor) + Texels::offset(descriptor, x, y, 0, 0) as u64;
        let format = descriptor[Texels::FORMAT];
        #[unroll]
        for candidate in TextureFormat::ALL {
            if candidate.is_storage() {
                if format == candidate as u32 {
                    Texels::encode(candidate, address, color);
                }
            }
        }
    }
}
