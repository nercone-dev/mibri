//! How texels are stored.

/// How a texel is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
#[non_exhaustive]
pub enum TextureFormat {
    /// One channel, a byte from 0 to 1.
    R8Unorm,
    /// Two channels, each a byte from 0 to 1.
    RG8Unorm,
    /// Four channels, each a byte from 0 to 1.
    RGBA8Unorm,
    /// Kernels see linear values.
    RGBA8UnormSRGB,
    /// As `RGBA8Unorm`, with blue first in memory. Kernels see the usual order.
    BGRA8Unorm,
    /// As `RGBA8UnormSRGB`, with blue first in memory. Kernels see the usual order.
    BGRA8UnormSRGB,
    /// One channel of 16 bits.
    R16Float,
    /// Two channels of 16 bits.
    RG16Float,
    /// Four channels of 16 bits.
    RGBA16Float,
    /// One channel of 32 bits.
    R32Float,
    /// Two channels of 32 bits.
    RG32Float,
    /// Four channels of 32 bits.
    RGBA32Float,
    /// Depth from 0 to 1.
    Depth32Float,
}

impl TextureFormat {
    /// All of them.
    pub const ALL: [Self; 13] = [
        Self::R8Unorm,
        Self::RG8Unorm,
        Self::RGBA8Unorm,
        Self::RGBA8UnormSRGB,
        Self::BGRA8Unorm,
        Self::BGRA8UnormSRGB,
        Self::R16Float,
        Self::RG16Float,
        Self::RGBA16Float,
        Self::R32Float,
        Self::RG32Float,
        Self::RGBA32Float,
        Self::Depth32Float,
    ];

    /// Bytes per texel.
    pub const fn size(self) -> u32 {
        match self {
            Self::R8Unorm => 1,
            Self::RG8Unorm | Self::R16Float => 2,
            Self::RGBA8Unorm
            | Self::RGBA8UnormSRGB
            | Self::BGRA8Unorm
            | Self::BGRA8UnormSRGB
            | Self::RG16Float
            | Self::R32Float
            | Self::Depth32Float => 4,
            Self::RGBA16Float | Self::RG32Float => 8,
            Self::RGBA32Float => 16,
        }
    }

    /// Whether texels are depths, not colours.
    pub const fn is_depth(self) -> bool {
        matches!(self, Self::Depth32Float)
    }

    /// Whether channels only hold numbers from 0 to 1.
    pub const fn is_unorm(self) -> bool {
        matches!(
            self,
            Self::R8Unorm
                | Self::RG8Unorm
                | Self::RGBA8Unorm
                | Self::RGBA8UnormSRGB
                | Self::BGRA8Unorm
                | Self::BGRA8UnormSRGB
        )
    }

    /// Whether channels are 32-bit floats, which some devices cannot filter.
    pub const fn is_float32(self) -> bool {
        matches!(self, Self::R32Float | Self::RG32Float | Self::RGBA32Float | Self::Depth32Float)
    }

    /// Whether texels are stored with the curve of sRGB.
    pub const fn is_srgb(self) -> bool {
        matches!(self, Self::RGBA8UnormSRGB | Self::BGRA8UnormSRGB)
    }

    /// Whether kernels can write single texels ([`TextureUsage::storage`](super::TextureUsage::storage)).
    pub const fn is_storage(self) -> bool {
        matches!(self, Self::RGBA8Unorm | Self::R16Float | Self::RGBA16Float | Self::R32Float | Self::RGBA32Float)
    }
}
