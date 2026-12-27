use crate::backend::host::HostMemory;
use crate::backend::{Allocation, Resource, SamplerObject, TextureObject};
use crate::buffer::Buffer;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::ir::{HandleKind, TextureShape};
use crate::kernel::{Handle, TextureParameter};
use crate::texels::Texels;
use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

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

    /// Whether kernels can write single texels ([`TextureUsage::storage`]).
    pub const fn is_storage(self) -> bool {
        matches!(self, Self::RGBA8Unorm | Self::R16Float | Self::RGBA16Float | Self::R32Float | Self::RGBA32Float)
    }
}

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

    fn check(&self) -> Result<()> {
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

/// How textures are filtered. Clones are the same sampler.
#[derive(Clone)]
pub struct Sampler {
    pub(crate) device: Device,
    pub(crate) storage: SamplerStorage,
}

/// Where a sampler lives.
#[derive(Clone, Debug)]
pub enum SamplerStorage {
    /// The driver made it.
    Object(Arc<dyn SamplerObject>),
    /// What it does, as kernels read it.
    Memory(Arc<dyn Allocation>),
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
        let backend = device.backend();
        let storage = if backend.target().textures == crate::ir::TextureModel::Hardware {
            SamplerStorage::Object(device.with_room(|| backend.sampler(&descriptor))?)
        } else {
            let words = Texels::sampler_descriptor(&descriptor);
            let bytes: &[u8] = bytemuck::cast_slice(&words);
            let memory = device.allocate(bytes.len() as u64, crate::MemoryLocation::Device)?;
            let mut commands = device.commands();
            commands.upload_bytes(memory.clone(), 0, bytes)?;
            commands.submit_upload()?;
            SamplerStorage::Memory(memory)
        };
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
