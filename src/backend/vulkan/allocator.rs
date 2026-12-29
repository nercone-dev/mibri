//! Memory of the device. Drivers allow only some thousands of allocations, so it is taken in large blocks that are divided.

mod space;

use ash::vk;
use space::Space;
use std::ptr::NonNull;

/// The memory of a device.
pub struct Allocator {
    kinds: Vec<Kind>,
    sizes: Sizes,
    /// Whether buffers and images can be neighbours.
    mixes: bool,
    /// Bytes that the driver gave.
    capacity: u64,
    /// Allocations of the driver, and how many it allows. Beyond that it need
    /// not say anything, so they are counted.
    count: u32,
    most: u32,
}

// SAFETY: as for its parts.
unsafe impl Send for Allocator {}

impl Allocator {
    /// # Safety
    ///
    /// The instance is alive, and the device one of its devices.
    pub unsafe fn new(instance: &ash::Instance, device: vk::PhysicalDevice, sizes: Sizes) -> Self {
        // SAFETY: the caller vouches for both.
        let (memory, limits) = unsafe {
            (
                instance.get_physical_device_memory_properties(device),
                instance.get_physical_device_properties(device).limits,
            )
        };
        let heaps = memory.memory_heaps_as_slice();
        let kinds = memory.memory_types_as_slice().iter().map(|kind| Kind {
            properties: kind.property_flags,
            heap_size: heaps[kind.heap_index as usize].size,
            blocks: Vec::new(),
        });
        Self {
            kinds: kinds.collect(),
            sizes,
            mixes: limits.buffer_image_granularity <= 1,
            capacity: 0,
            count: 0,
            most: limits.max_memory_allocation_count,
        }
    }

    /// Counts an allocation that is about to be made, also one that somebody
    /// else makes.
    pub fn enter(&mut self) -> Result<(), Failure> {
        if self.count >= self.most {
            return Err(Failure::OutOfMemory);
        }
        self.count += 1;
        Ok(())
    }

    /// Takes back [`enter`](Self::enter): the allocation is gone.
    pub fn leave(&mut self) {
        self.count = self.count.saturating_sub(1);
    }

    /// Bytes that are taken from the driver.
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Memory for a buffer or an image.
    ///
    /// # Safety
    ///
    /// The device is the one this allocates from, and made the resident, which
    /// has these requirements.
    pub unsafe fn allocate(
        &mut self,
        device: &ash::Device,
        requirements: vk::MemoryRequirements,
        purpose: Purpose,
        resident: Resident,
    ) -> Result<Part, Failure> {
        // In a block, something large would leave most of the rest to nobody.
        let is_own = requirements.size > self.sizes.most / 2;
        // SAFETY: passed on to the caller.
        unsafe {
            match self.allocate_for(purpose, device, requirements, resident, is_own) {
                // There may be room for this, but not for a whole new block.
                // Nor may others go without what is kept for later.
                Err(Failure::OutOfMemory) if self.trim(device) || !is_own => {
                    self.allocate_for(purpose, device, requirements, resident, true)
                }
                result => result,
            }
        }
    }

    /// Memory of the best kind for a purpose; if `is_own`, an allocation for the resident alone.
    ///
    /// # Safety
    ///
    /// As for [`allocate`](Self::allocate).
    unsafe fn allocate_for(
        &mut self,
        purpose: Purpose,
        device: &ash::Device,
        requirements: vk::MemoryRequirements,
        resident: Resident,
        is_own: bool,
    ) -> Result<Part, Failure> {
        let mut result = Err(Failure::NoSuchMemory);
        let mut tried = None;
        for properties in purpose.properties() {
            let suits = |(index, kind): &(usize, &Kind)| {
                requirements.memory_type_bits & (1 << index) != 0 && kind.properties.contains(*properties)
            };
            let Some((kind, _)) = self.kinds.iter().enumerate().find(suits) else { continue };
            if tried.replace(kind) == Some(kind) {
                continue;
            }
            // SAFETY: passed on to the caller.
            result = unsafe { self.allocate_from(kind, device, requirements, resident, is_own) };
            // Downloads that find no room in cached memory do not try another,
            // which the host would read many times slower.
            if result.is_ok() || purpose == Purpose::Download {
                break;
            }
        }
        result
    }

    /// # Safety
    ///
    /// As for [`allocate`](Self::allocate).
    unsafe fn allocate_from(
        &mut self,
        index: usize,
        device: &ash::Device,
        requirements: vk::MemoryRequirements,
        resident: Resident,
        is_own: bool,
    ) -> Result<Part, Failure> {
        let kind = &self.kinds[index];
        let (size, properties) = (requirements.size, kind.properties);
        if size > kind.heap_size {
            return Err(Failure::OutOfMemory);
        }
        let most = if kind.is_mapped() { self.sizes.most_of_host } else { self.sizes.most };
        let is_linear = self.mixes || matches!(resident, Resident::Buffer(_));
        let made = kind.blocks.iter().filter(|block| block.is_linear == is_linear).count();
        let next = (self.sizes.first << made.min(7)).min(most).min(kind.heap_size);
        if is_own || size > next {
            let resident = is_own.then_some(resident);
            // SAFETY: passed on to the caller.
            let (memory, mapped) = unsafe { self.allocate_block(index, device, size, resident) }?;
            return Ok(Part { memory, offset: 0, mapped, properties, size, kind: index, is_own: true });
        }
        let part = |block: &mut Block| {
            let offset = block.space.take(size, requirements.alignment)?;
            // SAFETY: the offset lies in the block, all of which is mapped.
            let mapped = block.mapped.map(|start| unsafe { start.add(offset as usize) });
            Some(Part { memory: block.memory, offset, mapped, properties, size, kind: index, is_own: false })
        };
        // The newest blocks are the largest.
        let mut blocks = self.kinds[index].blocks.iter_mut().rev().filter(|block| block.is_linear == is_linear);
        if let Some(part) = blocks.find_map(part) {
            return Ok(part);
        }
        // SAFETY: passed on to the caller.
        let (memory, mapped) = unsafe { self.allocate_block(index, device, next, None) }?;
        let mut block = Block { memory, mapped, space: Space::new(next), is_linear };
        let part = part(&mut block);
        self.kinds[index].blocks.push(block);
        // (Every alignment has room at the start of a block.)
        part.ok_or(Failure::OutOfMemory)
    }

    /// An allocation of the driver, which is mapped if it can be.
    ///
    /// # Safety
    ///
    /// As for [`allocate`](Self::allocate).
    unsafe fn allocate_block(
        &mut self,
        index: usize,
        device: &ash::Device,
        size: u64,
        resident: Option<Resident>,
    ) -> Result<(vk::DeviceMemory, Option<NonNull<u8>>), Failure> {
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut own = match resident {
            Some(Resident::Buffer(buffer)) => vk::MemoryDedicatedAllocateInfo::default().buffer(buffer),
            Some(Resident::Image(image)) => vk::MemoryDedicatedAllocateInfo::default().image(image),
            None => vk::MemoryDedicatedAllocateInfo::default(),
        };
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(index as u32)
            .push_next(&mut flags);
        if resident.is_some() {
            info = info.push_next(&mut own);
        }
        let failed = |error| match error {
            // (With 32 bits the addresses of the host can run out first.)
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
            | vk::Result::ERROR_OUT_OF_HOST_MEMORY
            | vk::Result::ERROR_MEMORY_MAP_FAILED
            | vk::Result::ERROR_TOO_MANY_OBJECTS => Failure::OutOfMemory,
            error => Failure::Driver(error),
        };
        self.enter()?;
        // SAFETY: the structures live until after the call, and the caller
        // vouches for the rest.
        let memory = unsafe { device.allocate_memory(&info, None) }.map_err(|error| {
            self.leave();
            failed(error)
        })?;
        let mut mapped = None;
        if self.kinds[index].is_mapped() {
            // SAFETY: the memory is new, and is mapped once until it is freed.
            let start = unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) };
            match start {
                Ok(start) => mapped = NonNull::new(start.cast()),
                Err(error) => {
                    // SAFETY: nobody uses it yet.
                    unsafe { device.free_memory(memory, None) };
                    self.leave();
                    return Err(failed(error));
                }
            }
        }
        self.capacity += size;
        Ok((memory, mapped))
    }

    /// Gives an allocation back to the driver.
    ///
    /// # Safety
    ///
    /// As for [`free`](Self::free), for all that is in it.
    unsafe fn free_block(&mut self, device: &ash::Device, memory: vk::DeviceMemory, size: u64) {
        // SAFETY: passed on to the caller. (What is mapped ends with it.)
        unsafe { device.free_memory(memory, None) };
        self.capacity -= size;
        self.leave();
    }

    /// Takes memory back. Of the blocks that nothing is in, one of each kind is
    /// kept for what comes: a program that makes and drops a buffer again and
    /// again must not ask the driver for a block each time. Others go back.
    ///
    /// # Safety
    ///
    /// The part is from this allocator and the device the same. Nothing uses the
    /// memory any more.
    pub unsafe fn free(&mut self, device: &ash::Device, part: Part) {
        if part.is_own {
            // SAFETY: passed on to the caller.
            return unsafe { self.free_block(device, part.memory, part.size) };
        }
        let blocks = &mut self.kinds[part.kind].blocks;
        let Some(block) = blocks.iter_mut().find(|block| block.memory == part.memory) else { return };
        block.space.give(part.offset, part.size);
        if !block.space.is_empty() {
            return;
        }
        let is_linear = block.is_linear;
        let is_spare = |block: &Block| block.space.is_empty() && block.is_linear == is_linear;
        if blocks.iter().filter(|block| is_spare(block)).count() < 2 {
            return;
        }
        // (The larger one can hold what the other can.)
        let smallest = (0..blocks.len()).filter(|i| is_spare(&blocks[*i])).min_by_key(|i| blocks[*i].space.size);
        if let Some(smallest) = smallest {
            let block = blocks.remove(smallest);
            // SAFETY: nothing is in it.
            unsafe { self.free_block(device, block.memory, block.space.size) };
        }
    }

    /// Gives all blocks back that nothing is in, and says whether there were
    /// any.
    ///
    /// # Safety
    ///
    /// The device is the same.
    pub unsafe fn trim(&mut self, device: &ash::Device) -> bool {
        let mut gone = Vec::new();
        for kind in &mut self.kinds {
            gone.extend(kind.blocks.extract_if(.., |block| block.space.is_empty()));
        }
        for block in &gone {
            // SAFETY: nothing is in it.
            unsafe { self.free_block(device, block.memory, block.space.size) };
        }
        !gone.is_empty()
    }

    /// Gives all blocks back.
    ///
    /// # Safety
    ///
    /// The device is the same, and nothing uses memory of this allocator.
    pub unsafe fn close(self, device: &ash::Device) {
        for block in self.kinds.into_iter().flat_map(|kind| kind.blocks) {
            // SAFETY: passed on to the caller.
            unsafe { device.free_memory(block.memory, None) };
        }
    }
}

/// What memory is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    /// Only the device uses it.
    Device,
    /// The same, where the host has the memory of the device in common with it.
    Shared,
    /// The host writes and the device reads.
    Upload,
    /// The device writes and the host reads, or the host both.
    Download,
}

impl Purpose {
    /// The properties of memory for it, the best first.
    fn properties(self) -> &'static [vk::MemoryPropertyFlags] {
        const DEVICE: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        const HOST: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
            vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw() | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
        );
        const BOTH: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(HOST.as_raw() | DEVICE.as_raw());
        const CACHED: vk::MemoryPropertyFlags =
            vk::MemoryPropertyFlags::from_raw(HOST.as_raw() | vk::MemoryPropertyFlags::HOST_CACHED.as_raw());
        match self {
            Self::Device => &[DEVICE],
            Self::Shared => &[BOTH, DEVICE],
            Self::Upload => &[BOTH, HOST],
            Self::Download => &[CACHED, HOST],
        }
    }
}

/// What gets the memory.
#[derive(Clone, Copy)]
pub enum Resident {
    Buffer(vk::Buffer),
    Image(vk::Image),
}

/// How large blocks are, in bytes.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    /// The first one of each kind of memory. Each after it is twice as large.
    first: u64,
    /// The largest one.
    most: u64,
    /// The same for memory that the host reaches, which is used for less.
    most_of_host: u64,
}

impl Sizes {
    /// With blocks up to about this large.
    pub fn up_to(most: u64) -> Self {
        const STEP: u64 = 4 << 20;
        // What is larger than the next block gets an allocation of its own, of which drivers allow
        // some thousands: of this size, they are enough for any card.
        const FIRST: u64 = 16 << 20;
        let most = most.clamp(STEP, 256 << 20).next_multiple_of(STEP);
        let first = FIRST.min(most);
        Self { first, most, most_of_host: (most / 4).next_multiple_of(STEP).max(first) }
    }
}

/// Why there is no memory.
#[derive(Clone, Copy, Debug)]
pub enum Failure {
    OutOfMemory,
    NoSuchMemory,
    Driver(vk::Result),
}

/// Memory for one buffer or image.
#[derive(Debug)]
pub struct Part {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    /// Where the host finds it, if it does.
    pub mapped: Option<NonNull<u8>>,
    pub properties: vk::MemoryPropertyFlags,
    size: u64,
    /// The number of its kind of memory.
    kind: usize,
    /// Whether it has an allocation of its own.
    is_own: bool,
}

// SAFETY: memory can be used from any thread, also where it is mapped; who may
// touch it when is up to the frontend.
unsafe impl Send for Part {}
// SAFETY: as above.
unsafe impl Sync for Part {}

/// An allocation of the driver that is divided.
struct Block {
    memory: vk::DeviceMemory,
    mapped: Option<NonNull<u8>>,
    space: Space,
    /// Whether buffers are in it, where they must keep away from images.
    is_linear: bool,
}

struct Kind {
    properties: vk::MemoryPropertyFlags,
    heap_size: u64,
    blocks: Vec<Block>,
}

impl Kind {
    fn is_mapped(&self) -> bool {
        self.properties.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
    }
}
