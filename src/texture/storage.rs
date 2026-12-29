//! Where textures and samplers live: in objects of the driver, or in memory that kernels read as
//! [`Texels`] describe it.

use super::{SamplerDescriptor, Texels, TextureDescriptor};
use crate::backend::{Allocation, Resource, SamplerObject, TextureObject};
use crate::buffer::MemoryLocation;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::ir::TextureModel;
use std::sync::Arc;

/// Where a texture lives.
#[derive(Clone, Debug)]
pub enum TextureStorage {
    /// The driver made it.
    Object(Arc<dyn TextureObject>),
    /// Texels and descriptor, for backends whose kernels read them as memory.
    Memory {
        /// The texels, packed.
        texels: Arc<dyn Allocation>,
        /// Their format and sizes, as kernels read them.
        descriptor: Arc<dyn Allocation>,
    },
}

impl TextureStorage {
    pub(super) fn new(device: &Device, texture: &TextureDescriptor) -> Result<Self> {
        let backend = device.backend();
        if backend.target().textures == TextureModel::Hardware {
            return Ok(Self::Object(device.with_room(|| backend.texture(texture))?));
        }
        let size = Texels::total_size(texture);
        if size > u32::MAX as u64 {
            return Err(Error::Invalid("texture: more than 4 GiB".to_owned()));
        }
        let texels = device.allocate(size, MemoryLocation::Device)?;
        let mut commands = device.commands();
        let descriptor = Texels::upload(&mut commands, &Texels::descriptor(texture, texels.address()))?;
        commands.fill_bytes(texels.clone(), 0, size, 0);
        commands.submit_upload()?;
        Ok(Self::Memory { texels, descriptor })
    }
}

/// Where a sampler lives.
#[derive(Clone, Debug)]
pub enum SamplerStorage {
    /// The driver made it.
    Object(Arc<dyn SamplerObject>),
    /// What it does, as kernels read it.
    Memory(Arc<dyn Allocation>),
}

impl SamplerStorage {
    pub(super) fn new(device: &Device, sampler: &SamplerDescriptor) -> Result<Self> {
        let backend = device.backend();
        if backend.target().textures == TextureModel::Hardware {
            return Ok(Self::Object(device.with_room(|| backend.sampler(sampler))?));
        }
        let mut commands = device.commands();
        let descriptor = Texels::upload(&mut commands, &Texels::sampler_descriptor(sampler))?;
        commands.submit_upload()?;
        Ok(Self::Memory(descriptor))
    }
}

/// A texture as commands hold it: it keeps the memory alive, not the device.
#[derive(Clone, Debug)]
pub struct TextureMemory {
    /// What it is like.
    pub descriptor: TextureDescriptor,
    /// Where it is.
    pub storage: TextureStorage,
}

impl TextureMemory {
    /// Whether both are the same texture.
    pub fn is(&self, other: &Self) -> bool {
        match (&self.storage, &other.storage) {
            (TextureStorage::Object(a), TextureStorage::Object(b)) => Arc::ptr_eq(a, b),
            (TextureStorage::Memory { texels: a, .. }, TextureStorage::Memory { texels: b, .. }) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Whether a resource is this texture, or its texels.
    pub(crate) fn is_in(&self, resource: &Resource) -> bool {
        match (resource, &self.storage) {
            (Resource::Texture(texture), _) => texture.is(self),
            (Resource::Memory { memory, .. }, TextureStorage::Memory { texels, .. }) => Arc::ptr_eq(memory, texels),
            _ => false,
        }
    }
}
