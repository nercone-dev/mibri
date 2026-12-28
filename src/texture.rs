//! Textures, samplers and how they are stored.

mod descriptor;
mod format;
mod sampler;
mod texels;

pub use descriptor::{TextureDescriptor, TextureKind, TextureRegion, TextureUsage};
pub use format::TextureFormat;
pub use sampler::{AddressMode, Filter, Sampler, SamplerDescriptor, SamplerStorage};
pub(crate) use texels::Texels;

use crate::backend::host::HostMemory;
use crate::backend::{Allocation, Resource, TextureObject};
use crate::buffer::Buffer;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::ir::{HandleKind, TextureShape};
use crate::kernel::{Handle, TextureParameter};
use std::fmt;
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

/// A texture as commands hold it: it keeps the memory alive, not the device.
#[derive(Clone, Debug)]
pub struct TextureMemory {
    /// What it is like.
    pub descriptor: TextureDescriptor,
    /// Where it is.
    pub storage: TextureStorage,
}

impl TextureMemory {
    /// Whether a resource is this texture, or its texels.
    pub(crate) fn is_in(&self, resource: &Resource) -> bool {
        match (resource, &self.storage) {
            (Resource::Texture(texture), _) => texture.is(self),
            (Resource::Memory { memory, .. }, TextureStorage::Memory { texels, .. }) => Arc::ptr_eq(memory, texels),
            _ => false,
        }
    }

    /// Whether both are the same texture.
    pub fn is(&self, other: &Self) -> bool {
        match (&self.storage, &other.storage) {
            (TextureStorage::Object(a), TextureStorage::Object(b)) => Arc::ptr_eq(a, b),
            (TextureStorage::Memory { texels: a, .. }, TextureStorage::Memory { texels: b, .. }) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// An image on a device. Clones are the same texture.
#[derive(Clone)]
pub struct Texture {
    pub(crate) device: Device,
    pub(crate) memory: TextureMemory,
}

impl fmt::Debug for Texture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Texture").field("descriptor", &self.memory.descriptor).finish_non_exhaustive()
    }
}

impl Texture {
    pub(crate) fn new(device: &Device, descriptor: TextureDescriptor) -> Result<Self> {
        descriptor.check()?;
        let backend = device.backend();
        let storage = if backend.target().textures == crate::ir::TextureModel::Hardware {
            TextureStorage::Object(device.with_room(|| backend.texture(&descriptor))?)
        } else {
            let (size, _) = Texels::layout(&descriptor);
            if size > u32::MAX as u64 {
                return Err(Error::Invalid("texture: more than 4 GiB".to_owned()));
            }
            let texels = device.allocate(size, crate::MemoryLocation::Device)?;
            let words = Texels::descriptor(&descriptor, texels.address());
            let bytes: &[u8] = bytemuck::cast_slice(&words);
            let memory = device.allocate(bytes.len() as u64, crate::MemoryLocation::Device)?;
            let mut commands = device.commands();
            commands.upload_bytes(memory.clone(), 0, bytes)?;
            commands.fill_bytes(texels.clone(), 0, size, 0);
            commands.submit_upload()?;
            TextureStorage::Memory { texels, descriptor: memory }
        };
        Ok(Self { device: device.clone(), memory: TextureMemory { descriptor, storage } })
    }

    /// What the texture is like.
    pub fn descriptor(&self) -> &TextureDescriptor {
        &self.memory.descriptor
    }

    /// The device that the texture belongs to.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// What stands for the texture in buffers, as a parameter of the type `T`
    /// would for one kernel. Multisampled textures and the frames of a surface
    /// have none.
    pub fn handle<T: TextureParameter>(&self) -> Result<Handle<T>> {
        let fail = |message: String| Err(Error::Invalid(message));
        let descriptor = self.descriptor();
        let shape = match descriptor.kind {
            TextureKind::D2 => TextureShape::D2,
            TextureKind::D2Array => TextureShape::D2Array,
            TextureKind::D3 => TextureShape::D3,
            TextureKind::Cube => TextureShape::Cube,
        };
        let is_storage = T::KIND == HandleKind::Storage;
        if is_storage && !descriptor.usage.storage {
            return fail("a texture written by a kernel needs `TextureDescriptor::storage`".to_owned());
        }
        if !is_storage && T::KIND != HandleKind::Texture(shape) {
            return fail(format!("a {:?} texture given for a parameter of another kind", descriptor.kind));
        }
        let handle = match &self.memory.storage {
            _ if descriptor.samples > 1 => None,
            TextureStorage::Object(object) => object.handle(is_storage),
            TextureStorage::Memory { descriptor, .. } => Some(descriptor.address()),
        };
        match handle {
            Some(bits) => Ok(Handle::new(bits)),
            None => fail("kernels cannot read a multisampled texture or the frame of a surface".to_owned()),
        }
    }

    /// Replaces a level, rows from the top, layer after layer, packed.
    pub fn write(&self, level: u32, texels: &[u8]) -> Result<()> {
        self.write_region(self.descriptor().level(level), texels)
    }

    /// Replaces a part of a level, packed in the same way.
    pub fn write_region(&self, region: TextureRegion, texels: &[u8]) -> Result<()> {
        let mut commands = self.device.commands();
        commands.write_texture_region(self, region, texels)?;
        commands.submit_upload()
    }

    /// The texels of a level, as `write` takes them, after everything
    /// submitted to the device's own queue so far.
    pub fn read(&self, level: u32) -> Result<Vec<u8>> {
        self.read_region(self.descriptor().level(level))
    }

    /// The texels of a part of a level, packed in the same way.
    pub fn read_region(&self, region: TextureRegion) -> Result<Vec<u8>> {
        self.read_with(region, |packed| {
            let mut texels: Vec<u8> = Vec::new();
            let bytes = packed.len() as u64;
            texels.try_reserve_exact(packed.len()).map_err(|_| Error::OutOfMemory { bytes })?;
            HostMemory::expect(texels.as_mut_ptr(), packed.len());
            // SAFETY: the vector has room for that many bytes.
            unsafe {
                HostMemory::copy(packed.as_ptr(), texels.as_mut_ptr(), packed.len());
                texels.set_len(packed.len());
            }
            Ok(texels)
        })
    }

    /// Calls `take` with the texels of a part of a level, where the device put them: whoever
    /// only passes them on needs no copy.
    pub(crate) fn read_with<R>(&self, region: TextureRegion, take: impl FnOnce(&[u8]) -> Result<R>) -> Result<R> {
        self.descriptor().check_region(&region)?;
        let bytes = self.descriptor().region_size(&region);
        let size = usize::try_from(bytes).map_err(|_| Error::OutOfMemory { bytes })?;
        let memory = self.device.results(bytes)?;
        // What work that failed long ago should have left there is no matter.
        self.device.activity().written(&memory, 0, bytes);
        let buffer = Buffer::<u8>::from_memory(&self.device, memory, size);
        let mut commands = self.device.commands();
        commands.copy_region_to_buffer(self, region, &buffer)?;
        let copied = commands.submit()?.wait();
        // Of what was lost in the texture, the copy is lost, too.
        if let Err(lost) = self.device.activity().check(&buffer.memory, 0, bytes) {
            if copied.is_ok() {
                self.device.activity().told(&self.memory, region.level);
            }
            return Err(lost);
        }
        copied?;
        let mapped = buffer.mapped().ok_or_else(|| Error::Invalid("host memory is not mapped".to_owned()))?;
        // SAFETY: that many bytes were written there. The copy is done, and nobody else knows
        // its memory while `buffer` has it, so that later work need not be waited for.
        take(unsafe { std::slice::from_raw_parts(mapped.as_ptr(), size) })
    }
}
