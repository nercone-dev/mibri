//! Buffers, and memory of the host that the device may use.

use super::allocator::{Part, Purpose};
use super::context::{Context, Resident};
use crate::backend::Allocation;
use crate::buffer::MemoryLocation;
use crate::error::{Error, Result};
use ash::vk;
use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;

/// Where the memory of a buffer comes from.
enum Memory {
    Own(Option<Part>),
    /// Memory of the host, which belongs to someone else.
    Host(vk::DeviceMemory),
}

pub(super) struct VulkanAllocation {
    context: Arc<Context>,
    pub(super) buffer: vk::Buffer,
    memory: Memory,
    address: u64,
    mapped: Option<NonNull<u8>>,
    location: MemoryLocation,
    size: u64,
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

    fn info(context: &Context, size: u64) -> vk::BufferCreateInfo<'_> {
        let info = vk::BufferCreateInfo::default().size(size).usage(Self::USAGE);
        if context.sharing.len() > 1 {
            info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&context.sharing)
        } else {
            info
        }
    }

    pub(super) fn new(context: &Arc<Context>, size: u64, location: MemoryLocation) -> Result<Self> {
        let purpose = match location {
            MemoryLocation::Device => Purpose::Device,
            // (Memory of the host if there is none left.)
            MemoryLocation::DeviceWrite => Purpose::Upload,
            MemoryLocation::HostWrite | MemoryLocation::HostRead => Purpose::Download,
        };
        // Kernels read small elements as part of whole words.
        let bytes = size.max(1).next_multiple_of(Self::WORDS);
        let device = &context.device;
        // SAFETY: the structures live until after each call; what was made is
        // destroyed when `allocation` is dropped.
        unsafe {
            let buffer = device.create_buffer(&Self::info(context, bytes), None).map_err(Context::error)?;
            let mut allocation = Self {
                context: context.clone(),
                buffer,
                memory: Memory::Own(None),
                address: 0,
                mapped: None,
                location,
                size,
            };
            let mut requirements = device.get_buffer_memory_requirements(buffer);
            // Kernels are told that addresses are multiples of this, which not every driver
            // asks for by itself.
            requirements.alignment = requirements.alignment.max(Self::WORDS);
            let memory = context.allocate(requirements, purpose, Resident::Buffer(buffer))?;
            // Memory of a discrete GPU may be mapped, but reading it is slow.
            let coherent = memory.properties.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
            if coherent && (location != MemoryLocation::Device || context.abilities.info.unified_memory) {
                allocation.mapped = memory.mapped;
            }
            let bound = device.bind_buffer_memory(buffer, memory.memory, memory.offset);
            allocation.memory = Memory::Own(Some(memory));
            bound.map_err(Context::error)?;
            let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            allocation.address = device.get_buffer_device_address(&info);
            Ok(allocation)
        }
    }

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
        let (device, functions) = (&context.device, &context.instance.instance);
        let host = ash::ext::external_memory_host::Device::new(functions, device);
        let kind = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        // SAFETY: the structures live until after each call, and the caller
        // keeps the memory.
        unsafe {
            let mut properties = vk::MemoryHostPointerPropertiesEXT::default();
            (host.fp().get_memory_host_pointer_properties_ext)(
                device.handle(),
                kind,
                pointer.as_ptr().cast(),
                &mut properties,
            )
            .result()
            .map_err(Context::error)?;
            let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
            let info = Self::info(context, size).push_next(&mut external);
            let buffer = device.create_buffer(&info, None).map_err(Context::error)?;
            let mut allocation = Self {
                context: context.clone(),
                buffer,
                memory: Memory::Own(None),
                address: 0,
                mapped: Some(pointer),
                location: MemoryLocation::HostRead,
                size,
            };
            let requirements = device.get_buffer_memory_requirements(buffer);
            if requirements.size > size {
                return Err(Error::Unavailable(format!("the device needs {} bytes for {size}", requirements.size)));
            }
            let types = requirements.memory_type_bits & properties.memory_type_bits;
            let known = functions.get_physical_device_memory_properties(context.physical);
            let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let ty = (0..known.memory_type_count)
                .find(|i| types & (1 << i) != 0 && known.memory_types[*i as usize].property_flags.contains(coherent))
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
            device.bind_buffer_memory(buffer, memory, 0).map_err(Context::error)?;
            let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            allocation.address = device.get_buffer_device_address(&info);
            Ok(allocation)
        }
    }
}

impl Drop for VulkanAllocation {
    fn drop(&mut self) {
        // SAFETY: running work keeps its memory, so nothing uses it.
        unsafe {
            self.context.device.destroy_buffer(self.buffer, None);
            match &mut self.memory {
                Memory::Own(memory) => {
                    if let Some(memory) = memory.take() {
                        self.context.free(memory);
                    }
                }
                Memory::Host(memory) => self.context.release(*memory),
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
            Memory::Own(Some(part)) => self.location != MemoryLocation::HostRead && !part.properties.contains(cached),
            // (It is the host's own.)
            Memory::Own(None) | Memory::Host(_) => false,
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
