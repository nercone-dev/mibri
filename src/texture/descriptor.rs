//! What a texture is, and which part of it is meant.

use super::TextureFormat;
use crate::error::{Error, Result};

/// What a texture is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TextureKind {
    /// One layer.
    D2,
    /// `depth` layers.
    D2Array,
    /// Texels along three axes.
    D3,
    /// Six layers: +x, -x, +y, -y, +z, -z.
    Cube,
}

/// What a texture is for, beyond being sampled and copied.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureUsage {
    /// Render passes draw to it.
    pub target: bool,
    /// Kernels write to it.
    pub storage: bool,
}

/// What a texture is like.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureDescriptor {
    /// What it is made of.
    pub kind: TextureKind,
    /// How a texel is stored.
    pub format: TextureFormat,
    /// Texels along x in the first level.
    pub width: u32,
    /// Texels along y in the first level.
    pub height: u32,
    /// Depth of a 3D texture, layers of an array, 6 for a cube, otherwise 1.
    pub depth: u32,
    /// Mip levels, each half the size of the one before.
    pub levels: u32,
    /// Samples per pixel of a render target: 1 or 4. A target with 4 can only
    /// be drawn to and resolved.
    pub samples: u32,
    /// What it is for, beyond being sampled and copied.
    pub usage: TextureUsage,
}

impl TextureDescriptor {
    /// A 2D texture with one level and one sample per pixel.
    pub const fn new(format: TextureFormat, width: u32, height: u32) -> Self {
        Self {
            kind: TextureKind::D2,
            format,
            width,
            height,
            depth: 1,
            levels: 1,
            samples: 1,
            usage: TextureUsage { target: false, storage: false },
        }
    }

    /// The same with `layers` layers.
    pub const fn array(self, layers: u32) -> Self {
        Self { kind: TextureKind::D2Array, depth: layers, ..self }
    }

    /// The same with a third axis.
    pub const fn volume(self, depth: u32) -> Self {
        Self { kind: TextureKind::D3, depth, ..self }
    }

    /// The same as a cube, whose width and height have to be equal.
    pub const fn cube(self) -> Self {
        Self { kind: TextureKind::Cube, depth: 6, ..self }
    }

    /// The same with so many mip levels.
    pub const fn levels(self, levels: u32) -> Self {
        Self { levels, ..self }
    }

    /// The same with so many samples per pixel, 1 or 4.
    pub const fn samples(self, samples: u32) -> Self {
        Self { samples, ..self }
    }

    /// Lets render passes draw to the texture.
    pub const fn target(self) -> Self {
        Self { usage: TextureUsage { target: true, ..self.usage }, ..self }
    }

    /// Lets kernels write to the texture.
    pub const fn storage(self) -> Self {
        Self { usage: TextureUsage { storage: true, ..self.usage }, ..self }
    }

    /// The number of levels down to a single texel.
    pub fn all_levels(self) -> Self {
        let depth = if self.kind == TextureKind::D3 { self.depth } else { 1 };
        self.levels(self.width.max(self.height).max(depth).max(1).ilog2() + 1)
    }

    /// Width, height and depth (or layers) of a level.
    pub fn extent(&self, level: u32) -> [u32; 3] {
        let halved = |size: u32| (size >> level.min(31)).max(1);
        let depth = if self.kind == TextureKind::D3 { halved(self.depth) } else { self.depth };
        [halved(self.width), halved(self.height), depth]
    }

    /// Bytes of a level, packed.
    pub fn level_size(&self, level: u32) -> u64 {
        let [width, height, depth] = self.extent(level);
        width as u64 * height as u64 * depth as u64 * self.format.size() as u64 * self.samples as u64
    }

    /// All of a level.
    pub fn level(&self, level: u32) -> TextureRegion {
        TextureRegion { level, origin: [0; 3], size: self.extent(level) }
    }

    /// Whether a region can be copied.
    pub(crate) fn check_region(&self, region: &TextureRegion) -> Result<()> {
        let TextureRegion { level, origin, size } = *region;
        if level >= self.levels {
            return Err(Error::Invalid(format!("the texture has no level {level}")));
        }
        if self.samples > 1 {
            return Err(Error::Invalid("a multisampled texture cannot be copied; resolve it".to_owned()));
        }
        let extent = self.extent(level);
        let fits = |axis: usize| size[axis] > 0 && origin[axis] as u64 + size[axis] as u64 <= extent[axis] as u64;
        if !(0..3).all(fits) {
            return Err(Error::Invalid(format!("no region of {size:?} texels from {origin:?} on in {extent:?}")));
        }
        Ok(())
    }

    /// Bytes of a region, packed.
    pub fn region_size(&self, region: &TextureRegion) -> u64 {
        let texels = region.size.iter().fold(1u64, |product, size| product.saturating_mul(*size as u64));
        texels.saturating_mul(self.format.size() as u64 * self.samples as u64)
    }

    pub(super) fn check(&self) -> Result<()> {
        let fail = |message: &str| Err(Error::Invalid(format!("texture: {message}")));
        if self.width == 0 || self.height == 0 || self.depth == 0 || self.levels == 0 {
            return fail("every size must be at least 1");
        }
        if self.width > 16384 || self.height > 16384 || self.depth > 2048 {
            return fail("larger than 16384 x 16384 x 2048");
        }
        if self.kind == TextureKind::D3 && self.width.max(self.height) > 2048 {
            return fail("a 3D texture larger than 2048 along an axis");
        }
        if self.kind == TextureKind::D3 && self.format.is_depth() {
            return fail("a 3D texture cannot hold depth");
        }
        if self.levels > self.all_levels().levels {
            return fail("more levels than halvings");
        }
        if self.kind == TextureKind::Cube && (self.depth != 6 || self.width != self.height) {
            return fail("a cube has six square layers");
        }
        if self.kind == TextureKind::D2 && self.depth != 1 {
            return fail("a 2D texture has depth 1");
        }
        if ![1, 4].contains(&self.samples) {
            return fail("1 or 4 samples per pixel");
        }
        if self.samples > 1 && (!self.usage.target || self.usage.storage || self.levels > 1) {
            return fail("a multisampled texture is a render target with one level");
        }
        if self.samples > 1 && self.kind != TextureKind::D2 {
            return fail("only a 2D texture can be multisampled");
        }
        if self.usage.target && self.kind == TextureKind::D3 {
            return fail("a 3D texture cannot be a render target");
        }
        if self.usage.storage && (!self.format.is_storage() || self.kind != TextureKind::D2) {
            return fail("storage textures are 2D, with the formats of `TextureFormat::is_storage`");
        }
        Ok(())
    }
}

/// A box of texels in a level of a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureRegion {
    /// The mip level.
    pub level: u32,
    /// The first texel: x, y, and z or the layer.
    pub origin: [u32; 3],
    /// Width, height, and depth or the number of layers.
    pub size: [u32; 3],
}

impl TextureRegion {
    /// A rectangle in the first layer of the first level.
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self { level: 0, origin: [x, y, 0], size: [width, height, 1] }
    }

    /// The same in another level.
    pub const fn level(self, level: u32) -> Self {
        Self { level, ..self }
    }

    /// The same in `count` layers, or planes of a 3D texture, from `first` on.
    pub const fn layers(self, first: u32, count: u32) -> Self {
        let ([x, y, _], [width, height, _]) = (self.origin, self.size);
        Self { origin: [x, y, first], size: [width, height, count], ..self }
    }
}
