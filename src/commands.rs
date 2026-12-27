mod hazards;
mod losses;
mod queue;

pub use queue::Fence;
pub(crate) use queue::{Activity, Queue, Turn};

use crate::backend::host::HostMemory;
use crate::backend::{Allocation, Command, GroupCount, Resource, Writes};
use crate::buffer::Buffer;
use crate::device::{Device, Lock, QueueKind};
use crate::error::{Error, Result};
use crate::ir::Access;
use crate::kernel::{Element, Global, Integer, UInt2, UInt3, Vector};
use crate::program::Invocation;
use crate::render::{Load, Pass, Targets};
use crate::texels::Texels;
use crate::texture::{Texture, TextureDescriptor, TextureFormat, TextureRegion, TextureStorage};
use hazards::{Hazards, Place, Usage};
use mibri_macros::kernel;
use std::sync::Arc;

/// How many invocations of a kernel run.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Dispatch {
    /// So many, per axis. A kernel whose invocations work together (it has a
    /// barrier, shared memory or subgroup operations) needs multiples of its
    /// workgroup size.
    Invocations([u32; 3]),
    /// So many workgroups, per axis.
    Groups([u32; 3]),
    /// As many workgroups as the first three elements say when the kernel
    /// starts. Unlike other dispatches they are not divided: more along an axis
    /// than the device starts at once, 65535 with some, are left out.
    Indirect(Buffer<u32>),
}

impl From<u32> for Dispatch {
    fn from(x: u32) -> Self {
        Self::Invocations([x, 1, 1])
    }
}

impl From<[u32; 1]> for Dispatch {
    fn from([x]: [u32; 1]) -> Self {
        Self::Invocations([x, 1, 1])
    }
}

impl From<[u32; 2]> for Dispatch {
    fn from([x, y]: [u32; 2]) -> Self {
        Self::Invocations([x, y, 1])
    }
}

impl From<[u32; 3]> for Dispatch {
    fn from(size: [u32; 3]) -> Self {
        Self::Invocations(size)
    }
}

impl Command {
    /// Calls `visit` for everything the command touches.
    fn places<'a>(&'a self, visit: &mut dyn FnMut(Place<'a>, Usage)) {
        let mut resources = |list: &'a [(Resource, Access)], written: Usage| {
            for (resource, access) in list {
                if let Some(place) = Place::of(resource) {
                    visit(place, if *access == Access::ReadWrite { written } else { Usage::Read });
                }
            }
        };
        let replaced = |is_all: bool| if is_all { Usage::Replace } else { Usage::Change };
        match self {
            Self::Dispatch { resources: list, writes, .. } => {
                resources(list, replaced(*writes != Writes::CopyWithGaps));
            }
            Self::Render(pass) => {
                resources(&pass.resources, Usage::Change);
                for color in &pass.colors {
                    let is_all = matches!(color.load, Load::Clear(_)) && color.texture.descriptor.depth == 1;
                    visit(Place::texture(&color.texture, color.level..color.level + 1), replaced(is_all));
                    if let Some(resolve) = &color.resolve {
                        visit(Place::texture(resolve, 0..1), replaced(resolve.descriptor.depth == 1));
                    }
                }
                if let Some((texture, load)) = &pass.depth {
                    let is_all = matches!(load, Load::Clear(_)) && texture.descriptor.depth == 1;
                    visit(Place::texture(texture, 0..1), replaced(is_all));
                }
            }
            Self::Copy { from, to, size } => {
                visit(Place::memory(&from.0, from.1, from.1 + size), Usage::Read);
                visit(Place::memory(&to.0, to.1, to.1 + size), Usage::Replace);
            }
            Self::Fill { memory, offset, size, .. } => {
                visit(Place::memory(memory, *offset, offset + size), Usage::Replace);
            }
            Self::CopyToTexture { from, texture, region } => {
                let is_all = *region == texture.descriptor.level(region.level);
                let size = texture.descriptor.region_size(region);
                visit(Place::memory(&from.0, from.1, from.1 + size), Usage::Read);
                visit(Place::texture(texture, region.level..region.level + 1), replaced(is_all));
            }
            Self::CopyFromTexture { texture, region, to } => {
                let size = texture.descriptor.region_size(region);
                visit(Place::texture(texture, region.level..region.level + 1), Usage::Read);
                visit(Place::memory(&to.0, to.1, to.1 + size), Usage::Replace);
            }
            Self::Barrier => {}
        }
    }

    /// Whether what it writes is just what it reads.
    fn is_copy(&self) -> bool {
        match self {
            Self::Copy { .. } | Self::CopyToTexture { .. } | Self::CopyFromTexture { .. } => true,
            Self::Dispatch { writes, .. } => *writes != Writes::Results,
            _ => false,
        }
    }
}

/// Memory that small pieces are taken from, one after the other.
#[derive(Default)]
struct Room(Option<(Arc<dyn Allocation>, u64)>);

impl Room {
    /// `size` bytes and their offset, a multiple of 256. `make` gives new memory
    /// when there is too little left, of the size it is asked for: twice as
    /// much each time, so that a list with little to take gets little.
    fn take(
        &mut self,
        size: u64,
        make: impl FnOnce(u64) -> Result<Arc<dyn Allocation>>,
    ) -> Result<(Arc<dyn Allocation>, u64)> {
        const LARGE: u64 = 1 << 20;
        let (memory, offset) = match self.0.take() {
            Some((memory, used)) if memory.size() - used >= size => (memory, used),
            Some((memory, _)) => (make(size.max(LARGE.min(memory.size().saturating_mul(2))))?, 0),
            None => (make(size)?, 0),
        };
        let used = (offset + size).next_multiple_of(256).min(memory.size());
        self.0 = Some((memory.clone(), used));
        Ok((memory, offset))
    }
}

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

/// A list of work for a queue. Commands take effect as if they ran one after
/// the other; those that do not touch the same memory may run at the same
/// time.
pub struct Commands {
    device: Device,
    queue: Arc<Queue>,
    list: Vec<Command>,
    hazards: Hazards,
    waits: Vec<Fence>,
    staging: Room,
    /// For the sizes of indirect dispatches.
    counts: Room,
}

impl std::fmt::Debug for Commands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Commands")
            .field("device", &self.device)
            .field("length", &self.list.len())
            .finish_non_exhaustive()
    }
}

impl Commands {
    /// Most parts a dispatch is divided into. All invocations that an axis can
    /// have need half as many, on devices that start 2^16 workgroups at once.
    pub(crate) const MOST_PARTS: u64 = 1 << 17;

    pub(crate) fn new(device: &Device, queue: Arc<Queue>) -> Self {
        Self {
            device: device.clone(),
            queue,
            list: Vec::new(),
            hazards: Hazards::default(),
            waits: Vec::new(),
            staging: Room::default(),
            counts: Room::default(),
        }
    }

    /// The device that the commands are for.
    pub fn device(&self) -> &Device {
        &self.device
    }

    pub(crate) fn push(&mut self, command: Command) {
        if self.hazards.add(&command) {
            self.list.push(Command::Barrier);
        }
        self.list.push(command);
    }

    /// Records several commands that belong together. If one fails, none of
    /// them stays in the list.
    pub(crate) fn together<R>(&mut self, record: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        let length = self.list.len();
        let result = record(self);
        if result.is_err() {
            self.list.truncate(length);
            // Barriers may be gone, too, that later commands rely on.
            self.hazards.touched.clear();
            if length > 0 {
                self.list.push(Command::Barrier);
            }
        }
        result
    }

    /// Starts this list only after the work of another queue is done.
    ///
    /// The fence can be one of another device. If neither driver can wait for the other,
    /// as with two different backends, [`submit`](Self::submit) waits.
    pub fn wait_for(&mut self, fence: &Fence) -> &mut Self {
        if !Arc::ptr_eq(&fence.queue, self.queue.object()) {
            self.waits.push(fence.clone());
        }
        self
    }

    /// Runs a kernel.
    pub fn dispatch(&mut self, invocation: Invocation, size: impl Into<Dispatch>) -> Result<&mut Self> {
        if self.queue.kind == QueueKind::Copy {
            // Some devices could do it, others only fail when it is submitted.
            return Err(Error::Invalid(format!("{}: a copy queue runs no kernels", invocation.name)));
        }
        self.start(invocation, size, Writes::Results)
    }

    /// The same on any queue. Copies are made of kernels only where every queue
    /// runs them.
    fn start(&mut self, mut invocation: Invocation, size: impl Into<Dispatch>, writes: Writes) -> Result<&mut Self> {
        let compiled = self.device.compiled(&invocation)?;
        let workgroup = invocation.key.workgroup;
        let mut resources = std::mem::take(&mut invocation.resources);
        let too_many = || Error::Invalid(format!("{}: more than 2^32 invocations along an axis", invocation.name));
        let (groups, invocations) = match size.into() {
            Dispatch::Invocations(size) => {
                if size.contains(&0) {
                    return Ok(self);
                }
                if compiled.collective && size.iter().zip(workgroup).any(|(size, group)| size % group != 0) {
                    return Err(Error::Invalid(format!(
                        "{}: its invocations work together, so {size:?} of them must be whole workgroups of {workgroup:?}",
                        invocation.name,
                    )));
                }
                let groups = std::array::from_fn(|i| size[i].div_ceil(workgroup[i]));
                // The last workgroup's invocations have numbers too.
                if groups.iter().zip(workgroup).any(|(groups, size)| *groups as u64 * size as u64 > 1 << 32) {
                    return Err(too_many());
                }
                (GroupCount::Direct(groups), Some(size))
            }
            Dispatch::Groups(groups) => {
                if groups.contains(&0) {
                    return Ok(self);
                }
                let mut size = [0; 3];
                for axis in 0..3 {
                    size[axis] = groups[axis].checked_mul(workgroup[axis]).ok_or_else(too_many)?;
                }
                (GroupCount::Direct(groups), Some(size))
            }
            Dispatch::Indirect(buffer) => {
                self.check_device(&buffer.device)?;
                if buffer.len() < 3 {
                    return Err(Error::Invalid("an indirect dispatch reads three numbers".to_owned()));
                }
                let buffer = self.limited(buffer, workgroup)?;
                let range = Some((buffer.offset, buffer.offset + 12));
                resources.push((Resource::Memory { memory: buffer.memory.clone(), range }, Access::Read));
                (GroupCount::Indirect(buffer.memory, buffer.offset), None)
            }
        };
        let program = compiled.program;
        let resources: Arc<[(Resource, Access)]> = resources.into();
        let part = |arguments: Vec<u8>, groups: GroupCount| Command::Dispatch {
            program: program.clone(),
            arguments,
            workgroup,
            groups,
            resources: resources.clone(),
            writes,
        };
        let most = self.device.backend().target().groups_at_once(workgroup);
        let parts = match &groups {
            GroupCount::Direct(groups) => {
                (0..3).fold(1u64, |parts, axis| parts.saturating_mul(groups[axis].div_ceil(most[axis]) as u64))
            }
            GroupCount::Indirect(..) => 1,
        };
        if parts > Self::MOST_PARTS {
            return Err(Error::Invalid(format!("{}: a dispatch of {parts} parts is too large", invocation.name)));
        }
        let groups = match groups {
            GroupCount::Direct(groups) if parts > 1 => groups,
            whole => {
                let arguments = std::mem::take(invocation.arguments(invocations, [0; 3]));
                self.push(part(arguments, whole));
                return Ok(self);
            }
        };
        // The parts belong to one dispatch, so nothing is between them.
        let mut is_first = true;
        let starts = |axis: usize| (0..groups[axis]).step_by(most[axis] as usize);
        for z in starts(2) {
            for y in starts(1) {
                for x in starts(0) {
                    let first = [x, y, z];
                    let count = std::array::from_fn(|axis| (groups[axis] - first[axis]).min(most[axis]));
                    let arguments = invocation.arguments(invocations, first).clone();
                    let part = part(arguments, GroupCount::Direct(count));
                    if std::mem::take(&mut is_first) {
                        self.push(part);
                    } else {
                        self.list.push(part);
                    }
                }
            }
        }
        Ok(self)
    }

    /// The three numbers of an indirect dispatch, held to what the device
    /// starts at once. Nobody else would check them.
    fn limited(&mut self, counts: Buffer<u32>, workgroup: [u32; 3]) -> Result<Buffer<u32>> {
        let most = self.device.backend().target().groups_at_once(workgroup);
        if most == [u32::MAX; 3] {
            return Ok(counts);
        }
        const MANY: u64 = 1 << 14;
        let (memory, offset) = self.counts.take(12, |size| self.device.scratch(size.max(MANY)))?;
        let start = offset as usize / size_of::<u32>();
        let limited = Buffer::from_memory(&self.device, memory, start + 3).slice(start..);
        self.dispatch(Self::limit(Vector(most), &counts, &limited), 1)?;
        Ok(limited)
    }

    #[kernel(workgroup = 1)]
    fn limit(most: UInt3, counts: &[u32], limited: &mut [u32]) {
        limited[0] = counts[0].min(most.x);
        limited[1] = counts[1].min(most.y);
        limited[2] = counts[2].min(most.z);
    }

    pub(crate) fn check_device(&self, device: &Device) -> Result<()> {
        if device.is(&self.device) { Ok(()) } else { Err(Error::Invalid("a resource of another device".to_owned())) }
    }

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

    /// Draws to textures: `draw` gets the pass and gives it what to draw.
    pub fn render(
        &mut self,
        targets: &Targets<'_>,
        draw: impl FnOnce(&mut Pass<'_>) -> Result<()>,
    ) -> Result<&mut Self> {
        if self.queue.kind != QueueKind::General {
            return Err(Error::Invalid("render passes need a general queue".to_owned()));
        }
        for texture in targets.textures() {
            self.check_device(&texture.device)?;
        }
        let device = self.device.clone();
        let mut pass = Pass::new(&device, targets)?;
        draw(&mut pass)?;
        self.together(|commands| pass.finish(commands))?;
        Ok(self)
    }

    /// Whether nothing was recorded.
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// Hands the work to the queue, which starts it at once.
    ///
    /// It sees everything that was written with [`Buffer::write`],
    /// [`Texture::write`] or while creating a resource, on any queue.
    pub fn submit(mut self) -> Result<Fence> {
        if !Arc::ptr_eq(&self.queue, self.device.own_queue()) {
            let mut last = Lock::get(self.device.last_upload());
            // Once it is over, nobody has to ask again. If it failed, those who
            // read what it should have written get to know.
            if let Some(upload) = last.take()
                && !upload.is_done().unwrap_or(true)
            {
                self.waits.push(upload.clone());
                *last = Some(upload);
            }
        }
        // While nobody has a turn: others can submit until then. (If the work failed,
        // those who read what it wrote get to know.)
        let queue = self.queue.object();
        self.waits.iter().filter(|fence| !queue.can_follow(&*fence.queue)).for_each(|fence| drop(fence.wait()));
        self.queue.turn().submit(self.list, &self.waits)
    }

    /// Submits something that other queues have to see without being told.
    pub(crate) fn submit_upload(self) -> Result<()> {
        let (device, queue) = (self.device.clone(), self.queue.clone());
        // The turn keeps the order of uploads. The lock is only held to note this
        // one: other queues need it to submit anything.
        let turn = queue.turn();
        let fence = self.submit_in(&turn)?;
        *Lock::get(device.last_upload()) = Some(fence);
        Ok(())
    }

    /// Submits to the queue that the turn is for, which has to be the list's.
    pub(crate) fn submit_in(self, turn: &Turn<'_>) -> Result<Fence> {
        debug_assert!(std::ptr::eq(&*self.queue, turn.queue), "a turn of another queue");
        turn.submit(self.list, &self.waits)
    }
}
