//! Textures and samplers.

mod descriptor;
mod format;
mod region;
mod sampler;
mod storage;
mod texels;

pub use descriptor::{TextureDescriptor, TextureKind, TextureUsage};
pub use format::TextureFormat;
pub use region::{TextureArea, TextureRegion};
pub use sampler::{AddressMode, Filter, Sampler, SamplerDescriptor};
pub use storage::{SamplerStorage, TextureMemory, TextureStorage};
pub(crate) use texels::Texels;

use crate::buffer::Buffer;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::ir::{HandleKind, TextureShape};
use crate::kernel::{Handle, TextureParameter};
use crate::system::HostMemory;
use std::fmt;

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
        let storage = TextureStorage::new(device, &descriptor)?;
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

    /// Replaces texels: those of a mip level, given by its number, or of a [`TextureRegion`].
    /// They are packed: rows from the top, layer after layer.
    pub fn write(&self, area: impl Into<TextureArea>, texels: &[u8]) -> Result<()> {
        let mut commands = self.device.commands();
        commands.write_texture(self, area, texels)?;
        commands.submit_upload()
    }

    /// The texels of a level or region, packed as [`write`](Self::write) takes them, after
    /// everything submitted to the device's own queue so far.
    pub fn read(&self, area: impl Into<TextureArea>) -> Result<Vec<u8>> {
        self.read_with(area, |packed| {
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

    /// Calls `take` with the texels, where the device put them: whoever only passes them on
    /// needs no copy.
    pub(crate) fn read_with<R>(
        &self,
        area: impl Into<TextureArea>,
        take: impl FnOnce(&[u8]) -> Result<R>,
    ) -> Result<R> {
        let region = self.descriptor().region(area)?;
        let bytes = self.descriptor().region_size(&region);
        let size = usize::try_from(bytes).map_err(|_| Error::OutOfMemory { bytes })?;
        let memory = self.device.results(bytes)?;
        // What work that failed long ago should have left there is no matter.
        self.device.activity().written(&memory, 0, bytes);
        let buffer = Buffer::<u8>::from_memory(&self.device, memory, size);
        let mut commands = self.device.commands();
        commands.copy_texture_to_buffer(self, region, &buffer)?;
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
