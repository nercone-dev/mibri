//! How textures are sampled.

use super::SamplerStorage;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::kernel::Handle;
use std::cmp::Ordering;
use std::fmt;

/// How textures are filtered. Clones are the same sampler.
#[derive(Clone)]
pub struct Sampler {
    pub(crate) device: Device,
    pub(crate) storage: SamplerStorage,
}

impl fmt::Debug for Sampler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sampler").finish_non_exhaustive()
    }
}

impl Sampler {
    pub(crate) fn new(device: &Device, descriptor: SamplerDescriptor) -> Result<Self> {
        let (lowest, highest) = descriptor.levels;
        // Also false for numbers that are none.
        if !matches!(lowest.partial_cmp(&highest), Some(Ordering::Less | Ordering::Equal)) {
            return Err(Error::Invalid(format!("sampler: no mip levels lie from {lowest} to {highest}")));
        }
        let storage = SamplerStorage::new(device, &descriptor)?;
        Ok(Self { device: device.clone(), storage })
    }

    /// The device that the sampler belongs to.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// What stands for the sampler in buffers.
    pub fn handle(&self) -> Handle<crate::kernel::Sampler> {
        Handle::new(match &self.storage {
            SamplerStorage::Object(object) => object.handle(),
            SamplerStorage::Memory(memory) => memory.address(),
        })
    }
}

/// How a sampler filters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerDescriptor {
    /// Where a texel takes less than a pixel.
    pub minify: Filter,
    /// Where a texel takes more than a pixel.
    pub magnify: Filter,
    /// Between mip levels.
    pub mipmap: Filter,
    /// What lies beyond the edges, for each axis.
    pub address: [AddressMode; 3],
    /// The lowest and highest mip level used, in this order.
    pub levels: (f32, f32),
}

impl SamplerDescriptor {
    /// Smooth, and clamped at the edges.
    pub const LINEAR: Self = Self {
        minify: Filter::Linear,
        magnify: Filter::Linear,
        mipmap: Filter::Linear,
        address: [AddressMode::Clamp; 3],
        levels: (0.0, 1000.0),
    };

    /// The texel that is nearest, and clamped at the edges.
    pub const NEAREST: Self =
        Self { minify: Filter::Nearest, magnify: Filter::Nearest, mipmap: Filter::Nearest, ..Self::LINEAR };

    /// The same with another way beyond the edges.
    pub const fn address(self, mode: AddressMode) -> Self {
        Self { address: [mode; 3], ..self }
    }
}

/// How a value is made of the texels around a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Filter {
    /// The texel that is nearest.
    Nearest,
    /// A mean of the texels around, by their distance.
    Linear,
}

/// What lies beyond the edge of a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
#[non_exhaustive]
pub enum AddressMode {
    /// The texel at the edge.
    Clamp,
    /// The texture again.
    Repeat,
    /// The texture again, turned around every other time.
    Mirror,
}
