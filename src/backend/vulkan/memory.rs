//! Buffers, and memory of the host that the device may use.

use super::allocator::{Part, Purpose, Resident};
use super::context::Context;
use crate::backend::Allocation;
use crate::buffer::MemoryLocation;
use crate::error::{Error, Result};
use ash::vk;
use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;

pub(super) struct VulkanAllocation {
    context: Arc<Context>,
    pub(super) buffer: vk::Buffer,
    memory: Memory,
    address: u64,
    mapped: Option<NonNull<u8>>,
    location: MemoryLocation,
    size: u64,
}

/// Where the memory of a buffer comes from.
enum Memory {
    /// It has none yet.
    None,
    Own(Part),
    /// Memory of the host, which belongs to someone else.
    Host(vk::DeviceMemory),
}

// SAFETY: buffers and memory can be used from any thread; Mibri synchronizes
// access to what is mapped.
unsafe impl Send for VulkanAllocation {}
// SAFETY: as above.
unsafe impl Sync for VulkanAllocation {}

impl VulkanAllocation {
    /// What the size of a buffer is a multiple of.
    pub(super) const WORDS: u64 = 16;
    pub(super) const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
        vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
            | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
            | vk::BufferUsageFlags::TRANSFER_DST.as_raw()
            | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw()
            | vk::BufferUsageFlags::INDEX_BUFFER.as_raw()
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
    );

    pub(super) fn new(context: &Arc<Context>, size: u64, location: MemoryLocation) -> Result<Self> {
        let purpose = match location {
            // (Drivers may list memory that only the device reaches first, also where there is just one.)
            MemoryLocation::Device if context.abilities.info.unified_memory => Purpose::Shared,
            MemoryLocation::Device => Purpose::Device,
            // (Memory of the host if there is none left.)
            MemoryLocation::DeviceWrite => Purpose::Upload,
            MemoryLocation::HostWrite | MemoryLocation::HostRead => Purpose::Download,
        };
        // Kernels read small elements as part of whole words.
        let bytes = size.max(1).next_multiple_of(Self::WORDS);
        let info = Self::info(context, bytes);
        // SAFETY: the structure lives until after the call.
        let buffer = unsafe { context.device.create_buffer(&info, None) }.map_err(Context::error)?;
        let mut allocation = Self::without_memory(context, buffer, size, location);
        // SAFETY: the buffer is alive.
        let mut requirements = unsafe { context.device.get_buffer_memory_requirements(buffer) };
        // Kernels are told that addresses are multiples of this, which not every driver
        // asks for by itself.
        requirements.alignment = requirements.alignment.max(Self::WORDS);
        let part = context.allocate(requirements, purpose, Resident::Buffer(buffer))?;
        // Memory of a discrete GPU may be mapped, but reading it is slow.
        let coherent = part.properties.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        if coherent && (location != MemoryLocation::Device || context.abilities.info.unified_memory) {
            allocation.mapped = part.mapped;
        }
        let (memory, offset) = (part.memory, part.offset);
        allocation.memory = Memory::Own(part);
        // SAFETY: the memory was allocated for this buffer.
        unsafe { allocation.bind(memory, offset) }?;
        Ok(allocation)
    }

    /// Makes a buffer of memory of the host.
    ///
    /// # Safety
    ///
    /// The memory must stay valid until the allocation is dropped.
    pub(super) unsafe fn import(context: &Arc<Context>, pointer: NonNull<u8>, size: u64) -> Result<Self> {
        let alignment = context.abilities.import_alignment;
        if alignment == 0 {
            return Err(Error::Unavailable("Vulkan cannot import memory of the host on this device".to_owned()));
        }
        if size > context.abilities.info.max_allocation {
            return Err(Error::OutOfMemory { bytes: size });
        }
        if !(pointer.as_ptr() as u64).is_multiple_of(alignment) || !size.is_multiple_of(alignment) || size == 0 {
            return Err(Error::Invalid(format!(
                "imported memory must start and end at a multiple of {alignment} bytes"
            )));
        }
        let kind = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        // SAFETY: the structures live until after each call, and the caller
        // keeps the memory.
        unsafe {
            let importable = Self::importable_types(context, pointer, kind)?;
            let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
            let info = Self::info(context, size).push_next(&mut external);
            let buffer = context.device.create_buffer(&info, None).map_err(Context::error)?;
            let mut allocation = Self::without_memory(context, buffer, size, MemoryLocation::HostRead);
            allocation.mapped = Some(pointer);
            let requirements = context.device.get_buffer_memory_requirements(buffer);
            if requirements.size > size {
                return Err(Error::Unavailable(format!("the device needs {} bytes for {size}", requirements.size)));
            }
            let ty = Self::coherent_type(context, requirements.memory_type_bits & importable)
                .ok_or_else(|| Error::Unavailable("the device cannot reach this memory".to_owned()))?;
            let mut import =
                vk::ImportMemoryHostPointerInfoEXT::default().handle_type(kind).host_pointer(pointer.as_ptr().cast());
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(size)
                .memory_type_index(ty)
                .push_next(&mut import)
                .push_next(&mut flags);
            let memory = context.import(&info)?;
            allocation.memory = Memory::Host(memory);
            allocation.bind(memory, 0)?;
            Ok(allocation)
        }
    }

    /// The types of memory that this memory of the host can be imported as, a bit for each.
    ///
    /// # Safety
    ///
    /// The memory is valid, and the device has the extension for this kind of handle.
    unsafe fn importable_types(
        context: &Context,
        pointer: NonNull<u8>,
        kind: vk::ExternalMemoryHandleTypeFlags,
    ) -> Result<u32> {
        let device = &context.device;
        let functions = ash::ext::external_memory_host::Device::new(&context.instance.instance, device);
        let query = functions.fp().get_memory_host_pointer_properties_ext;
        let mut properties = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: the structure lives until after the call, and the caller vouches for the rest.
        let result = unsafe { query(device.handle(), kind, pointer.as_ptr().cast(), &mut properties) };
        result.result().map_err(Context::error)?;
        Ok(properties.memory_type_bits)
    }

    /// The first of these types of memory that the host and the device see alike.
    fn coherent_type(context: &Context, types: u32) -> Option<u32> {
        // SAFETY: the device is one of the instance.
        let known = unsafe { context.instance.instance.get_physical_device_memory_properties(context.physical) };
        let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        (0..known.memory_type_count)
            .find(|i| types & (1 << i) != 0 && known.memory_types[*i as usize].property_flags.contains(coherent))
    }

    fn info(context: &Context, size: u64) -> vk::BufferCreateInfo<'_> {
        let (sharing, families) = context.families.sharing();
        vk::BufferCreateInfo::default()
            .size(size)
            .usage(Self::USAGE)
            .sharing_mode(sharing)
            .queue_family_indices(families)
    }

    /// Takes a new buffer, which is destroyed with this.
    fn without_memory(context: &Arc<Context>, buffer: vk::Buffer, size: u64, location: MemoryLocation) -> Self {
        Self { context: context.clone(), buffer, memory: Memory::None, address: 0, mapped: None, location, size }
    }

    /// Gives the buffer its memory, and with it an address.
    ///
    /// # Safety
    ///
    /// The memory suits the buffer, which has none yet.
    unsafe fn bind(&mut self, memory: vk::DeviceMemory, offset: u64) -> Result<()> {
        let device = &self.context.device;
        let info = vk::BufferDeviceAddressInfo::default().buffer(self.buffer);
        // SAFETY: the structure lives until after the call, and the caller vouches for the rest.
        unsafe {
            device.bind_buffer_memory(self.buffer, memory, offset).map_err(Context::error)?;
            self.address = device.get_buffer_device_address(&info);
        }
        Ok(())
    }
}

impl Drop for VulkanAllocation {
    fn drop(&mut self) {
        // SAFETY: running work keeps its memory, so nothing uses it.
        unsafe {
            self.context.device.destroy_buffer(self.buffer, None);
            match std::mem::replace(&mut self.memory, Memory::None) {
                Memory::None => {}
                Memory::Own(part) => self.context.free(part),
                Memory::Host(memory) => self.context.release(memory),
            }
        }
    }
}

impl Allocation for VulkanAllocation {
    fn address(&self) -> u64 {
        self.address
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn mapped(&self) -> Option<NonNull<u8>> {
        self.mapped
    }

    fn location(&self) -> MemoryLocation {
        self.location
    }

    fn is_slow_to_read(&self) -> bool {
        let cached = vk::MemoryPropertyFlags::HOST_CACHED;
        match &self.memory {
            // (Where there is no such memory, that for results is as slow, and nothing gained.)
            Memory::Own(part) => self.location != MemoryLocation::HostRead && !part.properties.contains(cached),
            // (It is the host's own.)
            Memory::None | Memory::Host(_) => false,
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
