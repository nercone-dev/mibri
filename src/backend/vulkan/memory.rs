use super::api::{self, Constant, StructureType};
use super::context::Context;
use crate::error::{Error, Result};
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Where memory lies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Place {
    /// On the device, where kernels are fastest. The host cannot reach it.
    Device,
    /// Where the host reads and writes it: for copies, and for arguments.
    Host,
}

/// A piece of memory of the driver with one buffer over all of it, which is
/// divided among those who ask.
#[derive(Debug)]
pub struct Block {
    memory: api::DeviceMemory,
    pub buffer: api::Buffer,
    /// The address of the first byte for kernels.
    pub address: u64,
    /// The first byte for the host, if it can reach the block.
    pointer: *mut u8,
    size: u64,
    /// The ranges that nobody uses, in rising order: where each starts and ends.
    free: Vec<(u64, u64)>,
    /// Whether the block was made for one allocation alone.
    single: bool,
}

impl Block {
    /// Takes `size` bytes out of the first free range that has them.
    fn take(&mut self, size: u64) -> Option<u64> {
        let range = self.free.iter_mut().find(|(start, end)| *end - *start >= size)?;
        let offset = range.0;
        range.0 += size;
        self.free.retain(|(start, end)| start != end);
        Some(offset)
    }

    /// Gives `size` bytes at `offset` back, and joins them with their neighbours.
    fn give(&mut self, offset: u64, size: u64) {
        let at = self.free.partition_point(|(start, _)| *start < offset);
        self.free.insert(at, (offset, offset + size));
        if at + 1 < self.free.len() && self.free[at].1 == self.free[at + 1].0 {
            self.free[at].1 = self.free.remove(at + 1).1;
        }
        if at > 0 && self.free[at - 1].1 == self.free[at].0 {
            self.free[at - 1].1 = self.free.remove(at).1;
        }
    }

    fn is_unused(&self) -> bool {
        self.free == [(0, self.size)]
    }
}

/// Divides the memory of one place of a device.
///
/// Drivers allow only some thousands of allocations, so small ones share blocks.
#[derive(Debug)]
pub struct Allocator {
    context: Arc<Context>,
    place: Place,
    /// A block that was freed leaves `None`, so that the numbers of the others
    /// stay.
    blocks: Mutex<Vec<Option<Block>>>,
}

// SAFETY: the pointers of the blocks lead to memory that the allocator owns, and
// every use of a block is under the lock.
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

impl Allocator {
    /// What every allocation starts at a multiple of, and is a multiple of: enough
    /// for every scalar, and for the commands that fill and copy.
    pub const ALIGN: u64 = 64;

    /// The size of a block that allocations share.
    pub const BLOCK: u64 = 16 << 20;

    /// Allocations above this get a block of their own.
    pub const SHARED: u64 = Self::BLOCK / 4;

    pub fn new(context: Arc<Context>, place: Place) -> Self {
        Self { context, place, blocks: Mutex::new(Vec::new()) }
    }

    fn blocks(&self) -> MutexGuard<'_, Vec<Option<Block>>> {
        self.blocks.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// At least `bytes` bytes. What is in them is not defined.
    pub fn allocate(self: &Arc<Self>, bytes: u64) -> Result<Allocation> {
        let too_large = || Error::OutOfMemory(format!("the device has no {bytes} bytes"));
        let size = bytes.max(1).checked_next_multiple_of(Self::ALIGN).ok_or_else(too_large)?;
        let mut blocks = self.blocks();
        let shared = size <= Self::SHARED;
        if shared {
            let fitting = blocks.iter_mut().enumerate().filter_map(|(number, block)| Some((number, block.as_mut()?)));
            let found = fitting
                .filter(|(_, block)| !block.single)
                .find_map(|(number, block)| Some((number, block.take(size)?)));
            if let Some((number, offset)) = found {
                return Ok(self.allocation(&blocks, number, offset, size));
            }
        }
        if blocks.iter().flatten().count() as u64 >= self.context.description.allocations as u64 {
            return Err(Error::OutOfMemory("the driver allows no more allocations".to_owned()));
        }
        // A device that is nearly full has room for this, but not for a block.
        let block = match shared {
            true => self.block(Self::BLOCK, false).or_else(|_| self.block(size, false)),
            false => self.block(size, true),
        };
        let mut block = block?;
        let offset = block.take(size).ok_or_else(too_large)?;
        let number = blocks.iter().position(Option::is_none).unwrap_or(blocks.len());
        if number == blocks.len() {
            blocks.push(None);
        }
        blocks[number] = Some(block);
        Ok(self.allocation(&blocks, number, offset, size))
    }

    fn allocation(self: &Arc<Self>, blocks: &[Option<Block>], number: usize, offset: u64, size: u64) -> Allocation {
        let block = blocks[number].as_ref().expect("the block was just used");
        // SAFETY: the range lies inside of the block, which the host reaches from
        // `pointer` on if that is not null.
        let pointer = if block.pointer.is_null() { null_mut() } else { unsafe { block.pointer.add(offset as usize) } };
        Allocation {
            allocator: self.clone(),
            block: number,
            buffer: block.buffer,
            offset,
            size,
            address: block.address + offset,
            pointer,
        }
    }

    /// The types of memory that suit the place, the best first.
    fn types(&self, allowed: u32) -> Vec<u32> {
        let memories = &self.context.description.memories;
        let (local, visible) = (Constant::MEMORY_PROPERTY_DEVICE_LOCAL, Constant::MEMORY_PROPERTY_HOST_VISIBLE);
        let coherent = visible | Constant::MEMORY_PROPERTY_HOST_COHERENT;
        // What the host reads should be memory that its caches work for.
        let wanted: &[api::Flags] = match self.place {
            Place::Device => &[local, 0],
            Place::Host => &[coherent | Constant::MEMORY_PROPERTY_HOST_CACHED, coherent],
        };
        let mut types = Vec::new();
        for flags in wanted {
            for number in 0..memories.memory_type_count.min(32) {
                let has = memories.memory_types[number as usize].property_flags & flags == *flags;
                if has && allowed & 1 << number != 0 && !types.contains(&number) {
                    types.push(number);
                }
            }
        }
        types
    }

    /// A new block of `size` bytes.
    fn block(&self, size: u64, single: bool) -> Result<Block> {
        let (device, functions) = (self.context.device, &self.context.functions);
        let info = api::BufferCreateInfo {
            structure: StructureType::BUFFER_CREATE_INFO,
            next: null(),
            flags: 0,
            size,
            usage: Constant::BUFFER_USAGE_STORAGE_BUFFER
                | Constant::BUFFER_USAGE_SHADER_DEVICE_ADDRESS
                | Constant::BUFFER_USAGE_TRANSFER_SRC
                | Constant::BUFFER_USAGE_TRANSFER_DST,
            sharing_mode: Constant::SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            queue_family_indices: null(),
        };
        let mut block =
            Block { memory: 0, buffer: 0, address: 0, pointer: null_mut(), size, free: vec![(0, size)], single };
        // SAFETY: the structure lives until the call returns.
        unsafe { (functions.create_buffer)(device, &info, null(), &mut block.buffer) }.check("vkCreateBuffer")?;
        let filled = self.back(&mut block);
        if filled.is_err() {
            self.destroy(&block);
        }
        filled.map(|()| block)
    }

    /// Gives the buffer of a new block its memory, and finds its addresses.
    fn back(&self, block: &mut Block) -> Result<()> {
        let (device, functions) = (self.context.device, &self.context.functions);
        let mut requirements = api::MemoryRequirements::default();
        // SAFETY: the buffer is one of the device.
        unsafe { (functions.get_buffer_memory_requirements)(device, block.buffer, &mut requirements) };
        let flags = api::MemoryAllocateFlagsInfo {
            structure: StructureType::MEMORY_ALLOCATE_FLAGS_INFO,
            next: null(),
            flags: Constant::MEMORY_ALLOCATE_DEVICE_ADDRESS,
            device_mask: 0,
        };
        let mut failure = Error::OutOfMemory("the device has no memory that suits".to_owned());
        for memory_type in self.types(requirements.memory_type_bits) {
            let info = api::MemoryAllocateInfo {
                structure: StructureType::MEMORY_ALLOCATE_INFO,
                next: (&raw const flags).cast(),
                allocation_size: requirements.size,
                memory_type_index: memory_type,
            };
            // SAFETY: the structures live until the call returns.
            match unsafe { (functions.allocate_memory)(device, &info, null(), &mut block.memory) }
                .check("vkAllocateMemory")
            {
                Ok(()) => break,
                Err(error) => failure = error,
            }
        }
        if block.memory == 0 {
            return Err(failure);
        }
        // SAFETY: the memory is new, of a type that the buffer takes, and as
        // large as the buffer needs.
        unsafe { (functions.bind_buffer_memory)(device, block.buffer, block.memory, 0) }.check("vkBindBufferMemory")?;
        let info = api::BufferDeviceAddressInfo {
            structure: StructureType::BUFFER_DEVICE_ADDRESS_INFO,
            next: null(),
            buffer: block.buffer,
        };
        // SAFETY: the buffer was made for addresses, and has its memory.
        block.address = unsafe { (functions.get_buffer_device_address)(device, &info) };
        if self.place == Place::Host {
            let mut pointer = null_mut();
            // SAFETY: the memory is of a type that the host can map, and is mapped
            // once, as a whole, until it is freed.
            unsafe { (functions.map_memory)(device, block.memory, 0, requirements.size, 0, &mut pointer) }
                .check("vkMapMemory")?;
            block.pointer = pointer.cast();
        }
        Ok(())
    }

    fn destroy(&self, block: &Block) {
        // SAFETY: nothing uses the block any more: whatever work did holds an
        // allocation of it. (Handles that are zero name nothing, which is allowed.)
        unsafe {
            (self.context.functions.destroy_buffer)(self.context.device, block.buffer, null());
            (self.context.functions.free_memory)(self.context.device, block.memory, null());
        }
    }

    /// Takes a range back. A block that nobody uses any more is freed. One of
    /// those that are shared is kept: who allocates and frees in turns would wait
    /// for the driver each time.
    fn release(&self, number: usize, offset: u64, size: u64) {
        let mut blocks = self.blocks();
        let Some(block) = blocks[number].as_mut() else { return };
        block.give(offset, size);
        let unused = blocks.iter().flatten().filter(|block| !block.single && block.is_unused()).count();
        let block = blocks[number].as_ref().filter(|block| block.is_unused() && (block.single || unused > 1));
        if let Some(block) = block {
            self.destroy(block);
            blocks[number] = None;
        }
    }
}

impl Drop for Allocator {
    fn drop(&mut self) {
        // (Every allocation holds the allocator, so all of them are gone.)
        for block in self.blocks().iter().flatten() {
            self.destroy(block);
        }
    }
}

/// A range of a block, which goes back to the allocator when this is dropped.
#[derive(Debug)]
pub struct Allocation {
    allocator: Arc<Allocator>,
    /// The number of the block.
    block: usize,
    /// The buffer of the block, and where the range starts in it.
    pub buffer: api::Buffer,
    pub offset: u64,
    pub size: u64,
    /// The address of the first byte for kernels.
    pub address: u64,
    /// The first byte for the host, or null where the host cannot reach.
    pub pointer: *mut u8,
}

// SAFETY: the pointer leads to memory that the allocation alone owns until it is
// dropped; who reads and writes through it says how that is in order.
unsafe impl Send for Allocation {}
// SAFETY: as above.
unsafe impl Sync for Allocation {}

impl Drop for Allocation {
    fn drop(&mut self) {
        self.allocator.release(self.block, self.offset, self.size);
    }
}
