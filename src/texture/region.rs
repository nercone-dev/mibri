//! Parts of textures.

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

/// Which texels are copied: a whole level, given by its number, or a [`TextureRegion`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TextureArea {
    /// All of a mip level.
    Level(u32),
    /// A part of one.
    Region(TextureRegion),
}

impl From<u32> for TextureArea {
    fn from(level: u32) -> Self {
        Self::Level(level)
    }
}

impl From<TextureRegion> for TextureArea {
    fn from(region: TextureRegion) -> Self {
        Self::Region(region)
    }
}
