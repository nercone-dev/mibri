//! Access to textures.

use super::*;

/// Texture access. Handles are `U64` values taken from the argument block or
/// from memory. Integer coordinates and layers are `U32`, others `F32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureOp {
    Sample {
        texture: ValueID,
        sampler: ValueID,
        shape: TextureShape,
        at: [ValueID; 3],
        layer: ValueID,
        level: LevelOfDetail,
    },
    /// One texel, which must exist.
    Load { texture: ValueID, shape: TextureShape, at: [ValueID; 3], level: ValueID },
    /// Width, height, depth or layers, and levels, as `U32`.
    Size { texture: ValueID, shape: TextureShape },
    /// One texel of a storage texture, which must exist.
    LoadStorage { texture: ValueID, at: [ValueID; 2] },
    /// Width and height of a storage texture, as `U32`.
    StorageSize { texture: ValueID },
}

impl TextureOp {
    pub fn operands(&mut self, f: &mut dyn FnMut(&mut ValueID)) {
        match self {
            Self::Sample { texture, sampler, at, layer, level, .. } => {
                f(texture);
                f(sampler);
                at.iter_mut().for_each(&mut *f);
                f(layer);
                if let LevelOfDetail::Level(level) = level {
                    f(level);
                }
            }
            Self::Load { texture, at, level, .. } => {
                f(texture);
                at.iter_mut().for_each(&mut *f);
                f(level);
            }
            Self::Size { texture, .. } | Self::StorageSize { texture } => f(texture),
            Self::LoadStorage { texture, at } => {
                f(texture);
                at.iter_mut().for_each(&mut *f);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureShape {
    D2,
    D2Array,
    D3,
    Cube,
}

impl TextureShape {
    /// Coordinates a sample takes, without the array layer.
    pub const fn coordinates(self) -> usize {
        match self {
            Self::D2 | Self::D2Array => 2,
            Self::D3 | Self::Cube => 3,
        }
    }

    pub const fn is_array(self) -> bool {
        matches!(self, Self::D2Array)
    }
}

/// How the mip level of a sample is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LevelOfDetail {
    /// From the derivatives of the coordinates; fragment shaders only.
    Automatic,
    Level(ValueID),
}
