//! Copies, staging, and transfers between packed buffers and texture regions.

use super::Commands;
use crate::backend::host::HostMemory;
use crate::backend::{Allocation, Command, Writes};
use crate::buffer::Buffer;
use crate::error::{Error, Result};
use crate::kernel::{Element, Global, Integer, UInt2, Vector};
use crate::texels::Texels;
use crate::texture::{Texture, TextureDescriptor, TextureFormat, TextureRegion, TextureStorage};
use mibri_macros::kernel;
use std::sync::Arc;

/// Where rows of texels are in memory. All but `row` and `image` are bytes.
struct Rows {
    offset: u64,
    /// From the first texel to the end of the last.
    span: u64,
    /// Texels from one row to the next.
    row: u32,
    /// Texels from one layer to the next.
    image: u32,
}

impl Rows {
    /// A region of a texture that lives in memory: packed from an offset on, and
    /// in the texture.
    fn of(texture: &TextureDescriptor, region: &TextureRegion, offset: u64) -> (Self, Self) {
        let texel = texture.format.size() as u64;
        let [width, height, depth] = region.size;
        let rows = |offset: u64, row: u32, image: u32| {
            let last = (depth as u64 - 1) * image as u64 + (height as u64 - 1) * row as u64;
            Self { offset, span: (last + width as u64) * texel, row, image }
        };
        // Textures in memory have less than 2^32 bytes, so nothing overflows.
        let [row, lines, _] = texture.extent(region.level);
        let [x, y, z] = region.origin.map(u64::from);
        let first = (z * lines as u64 + y) * row as u64 + x;
        let inside = Texels::layout(texture).1[region.level as usize] + first * texel;
        (rows(offset, width, width * height), rows(inside, row, row * lines))
    }
}

impl Commands {
    /// Copies all of `from` to the start of `to`.
    pub fn copy<T: Element>(&mut self, from: &Buffer<T>, to: &Buffer<T>) -> Result<&mut Self> {
        self.check_device(&from.device)?;
        self.check_device(&to.device)?;
        if from.length > to.length {
            return Err(Error::Invalid(format!("copying {} elements to a buffer of {}", from.length, to.length)));
        }
        if from.overlaps(&to.slice(..from.length)) {
            return Err(Error::Invalid("the source and destination of a copy overlap".to_owned()));
        }
        self.copy_bytes((from.memory.clone(), from.offset), (to.memory.clone(), to.offset), from.size());
        Ok(self)
    }

    fn copy_bytes(&mut self, from: (Arc<dyn Allocation>, u64), to: (Arc<dyn Allocation>, u64), size: u64) {
        self.push(Command::Copy { from, to, size });
    }

    /// Copies `data`, as it is now, to the start of the buffer.
    pub fn write<T: Element>(&mut self, buffer: &Buffer<T>, data: &[T]) -> Result<&mut Self> {
        self.check_device(&buffer.device)?;
        if data.len() > buffer.length {
            return Err(Error::Invalid(format!("writing {} elements to a buffer of {}", data.len(), buffer.length)));
        }
        self.upload_bytes(buffer.memory.clone(), buffer.offset, bytemuck::cast_slice(data))?;
        Ok(self)
    }

    /// Puts bytes into memory the device can copy from.
    fn stage(&mut self, bytes: &[u8]) -> Result<(Arc<dyn Allocation>, u64)> {
        let size = bytes.len() as u64;
        let (memory, offset) = self.staging.take(size, |size| self.device.staging(size))?;
        let Some(mapped) = memory.mapped() else {
            return Err(Error::Invalid("host memory is not mapped".to_owned()));
        };
        // SAFETY: `size` bytes from `offset` on lie in the allocation, and no
        // one else uses them: the pool gives memory to one list at a time.
        unsafe {
            HostMemory::copy(bytes.as_ptr(), mapped.add(offset as usize).as_ptr(), bytes.len());
        }
        Ok((memory, offset))
    }

    pub(crate) fn upload_bytes(&mut self, to: Arc<dyn Allocation>, offset: u64, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let from = self.stage(bytes)?;
        self.copy_bytes(from, (to, offset), bytes.len() as u64);
        Ok(())
    }

    /// Sets every byte to zero. The size must be a multiple of four bytes.
    pub fn clear<T: Element>(&mut self, buffer: &Buffer<T>) -> Result<&mut Self> {
        self.fill(buffer, 0)
    }

    /// Sets every four bytes to `value`.
    pub fn fill<T: Element>(&mut self, buffer: &Buffer<T>, value: u32) -> Result<&mut Self> {
        self.check_device(&buffer.device)?;
        if !buffer.offset.is_multiple_of(4) || !buffer.size().is_multiple_of(4) {
            return Err(Error::Invalid("only whole groups of four bytes can be filled".to_owned()));
        }
        self.fill_bytes(buffer.memory.clone(), buffer.offset, buffer.size(), value);
        Ok(self)
    }

    pub(crate) fn fill_bytes(&mut self, memory: Arc<dyn Allocation>, offset: u64, size: u64, value: u32) {
        self.push(Command::Fill { memory, offset, size, value });
    }

    fn check_region(texture: &TextureDescriptor, region: &TextureRegion, size: u64) -> Result<()> {
        texture.check_region(region)?;
        let expected = texture.region_size(region);
        if size != expected {
            return Err(Error::Invalid(format!("{region:?} takes {expected} bytes, not {size}")));
        }
        Ok(())
    }

    /// Replaces a level of a texture: rows from the top, layer after layer,
    /// packed.
    pub fn write_texture(&mut self, texture: &Texture, level: u32, texels: &[u8]) -> Result<&mut Self> {
        self.write_texture_region(texture, texture.descriptor().level(level), texels)
    }

    /// Replaces a part of a level, packed in the same way.
    pub fn write_texture_region(
        &mut self,
        texture: &Texture,
        region: TextureRegion,
        texels: &[u8],
    ) -> Result<&mut Self> {
        self.check_device(&texture.device)?;
        Self::check_region(texture.descriptor(), &region, texels.len() as u64)?;
        let is_depth = |texel: &[u8; 4]| (0.0..=1.0).contains(&f32::from_ne_bytes(*texel));
        if texture.descriptor().format.is_depth() && !texels.as_chunks::<4>().0.iter().all(is_depth) {
            return Err(Error::Invalid("a depth lies from 0 to 1".to_owned()));
        }
        let from = self.stage(texels)?;
        self.texture_from(from, texture, region)?;
        Ok(self)
    }

    /// Fills a whole level of a texture with packed texels.
    pub fn copy_buffer_to_texture(&mut self, from: &Buffer<u8>, texture: &Texture, level: u32) -> Result<&mut Self> {
        self.copy_buffer_to_region(from, texture, texture.descriptor().level(level))
    }

    /// Copies packed texels to a part of a level. Depths must lie from 0 to 1: others are
    /// undefined.
    pub fn copy_buffer_to_region(
        &mut self,
        from: &Buffer<u8>,
        texture: &Texture,
        region: TextureRegion,
    ) -> Result<&mut Self> {
        self.check_device(&texture.device)?;
        self.check_device(&from.device)?;
        Self::check_region(texture.descriptor(), &region, from.size())?;
        Self::check_offset(from.offset, texture.descriptor().format)?;
        self.texture_from((from.memory.clone(), from.offset), texture, region)?;
        Ok(self)
    }

    fn check_offset(offset: u64, format: TextureFormat) -> Result<()> {
        if offset.is_multiple_of(format.size().max(4) as u64) {
            return Ok(());
        }
        Err(Error::Invalid("texels in a buffer start at a multiple of their size and of 4".to_owned()))
    }

    fn texture_from(
        &mut self,
        from: (Arc<dyn Allocation>, u64),
        texture: &Texture,
        region: TextureRegion,
    ) -> Result<()> {
        if let TextureStorage::Memory { texels, .. } = &texture.memory.storage {
            let (packed, inside) = Rows::of(texture.descriptor(), &region, from.1);
            return self.copy_rows((from.0, packed), (texels.clone(), inside), texture.descriptor(), region);
        }
        self.push(Command::CopyToTexture { from, texture: texture.memory.clone(), region });
        Ok(())
    }

    /// Copies a whole level of a texture to a buffer, as packed texels.
    pub fn copy_texture_to_buffer(&mut self, texture: &Texture, level: u32, to: &Buffer<u8>) -> Result<&mut Self> {
        self.copy_region_to_buffer(texture, texture.descriptor().level(level), to)
    }

    /// Copies a part of a level to a buffer, packed.
    pub fn copy_region_to_buffer(
        &mut self,
        texture: &Texture,
        region: TextureRegion,
        to: &Buffer<u8>,
    ) -> Result<&mut Self> {
        self.check_device(&texture.device)?;
        self.check_device(&to.device)?;
        Self::check_region(texture.descriptor(), &region, to.size())?;
        Self::check_offset(to.offset, texture.descriptor().format)?;
        let to = (to.memory.clone(), to.offset);
        if let TextureStorage::Memory { texels, .. } = &texture.memory.storage {
            let (packed, inside) = Rows::of(texture.descriptor(), &region, to.1);
            self.copy_rows((texels.clone(), inside), (to.0, packed), texture.descriptor(), region)?;
            return Ok(self);
        }
        self.push(Command::CopyFromTexture { texture: texture.memory.clone(), region, to });
        Ok(self)
    }

    /// Copies texels between two places in memory.
    fn copy_rows(
        &mut self,
        from: (Arc<dyn Allocation>, Rows),
        to: (Arc<dyn Allocation>, Rows),
        texture: &TextureDescriptor,
        region: TextureRegion,
    ) -> Result<()> {
        let size = texture.region_size(&region);
        if from.1.span == size && to.1.span == size {
            self.copy_bytes((from.0, from.1.offset), (to.0, to.1.offset), size);
            return Ok(());
        }
        match texture.format.size() {
            1 => self.copy_elements::<u8>(from, to, region.size, 1),
            2 => self.copy_elements::<u16>(from, to, region.size, 1),
            size => self.copy_elements::<u32>(from, to, region.size, size / 4),
        }
    }

    /// Copies rows of texels that are `parts` elements each.
    fn copy_elements<T: Integer>(
        &mut self,
        from: (Arc<dyn Allocation>, Rows),
        to: (Arc<dyn Allocation>, Rows),
        [width, height, depth]: [u32; 3],
        parts: u32,
    ) -> Result<()> {
        let view = |(memory, rows): (Arc<dyn Allocation>, Rows)| {
            let (start, end) = (rows.offset as usize / size_of::<T>(), (rows.offset + rows.span) as usize);
            let buffer = Buffer::<T>::from_memory(&self.device, memory, end / size_of::<T>()).slice(start..);
            (buffer, Vector([rows.row, rows.image].map(|texels| texels * parts)))
        };
        let texels = width as u64 * height as u64 * depth as u64;
        let is_packed = to.1.span == texels * (parts as u64 * size_of::<T>() as u64);
        let writes = if is_packed { Writes::Copy } else { Writes::CopyWithGaps };
        let ((from, from_rows), (to, to_rows)) = (view(from), view(to));
        self.start(Self::rows(&from, from_rows, &to, to_rows), [width * parts, height, depth], writes)?;
        Ok(())
    }

    /// `x` of the rows is how far they are from each other, `y` the same of
    /// layers.
    #[kernel]
    fn rows<T: Integer>(from: &[T], from_rows: UInt2, to: &mut [T], to_rows: UInt2) {
        let id = Global::id();
        to[id.z * to_rows.y + id.y * to_rows.x + id.x] = from[id.z * from_rows.y + id.y * from_rows.x + id.x];
    }
}
