//! Vulkan 1.3, or 1.2 with some extensions, on GPUs of every vendor.

mod allocator;
mod context;
mod queue;
#[cfg(feature = "surface")]
mod surface;

use super::{Allocation, Backend, Program, QueueObject, SamplerObject, TextureObject};
use crate::buffer::MemoryLocation;
use crate::compile::spirv::SPIRVWriter;
use crate::device::{BackendKind, DeviceInfo, DeviceOptions, Lock, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use crate::memory::MemoryStatus;
use crate::precompile::Profile;
use crate::render::{Blend, BlendFactor, Cull, DepthCompare, PipelineState, Topology};
use crate::texture::{AddressMode, Filter, SamplerDescriptor, TextureDescriptor, TextureFormat, TextureKind};
use allocator::{Part, Purpose};
use ash::vk;
use context::{Abilities, Context, Instance, Resident};
use queue::{FrameUse, VulkanQueue};
use std::any::Any;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Where the memory of a buffer comes from.
enum Memory {
    Own(Option<Part>),
    /// Memory of the host, which belongs to someone else.
    Host(vk::DeviceMemory),
}

pub struct VulkanAllocation {
    context: Arc<Context>,
    buffer: vk::Buffer,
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
    const WORDS: u64 = 16;
    const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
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

    fn new(context: &Arc<Context>, size: u64, location: MemoryLocation) -> Result<Self> {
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
    unsafe fn import(context: &Arc<Context>, pointer: NonNull<u8>, size: u64) -> Result<Self> {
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

pub struct VulkanTexture {
    context: Arc<Context>,
    image: vk::Image,
    /// `None` for the images of a window, which belong to it.
    memory: Option<Part>,
    owned: bool,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    /// The layout between uses.
    home: vk::ImageLayout,
    /// What gives the image its first layout, unless it is a window's.
    begun: Option<(Arc<VulkanQueue>, u64)>,
    views: Vec<vk::ImageView>,
    /// Views of single levels and layers, made when they are drawn to.
    targets: Mutex<HashMap<(u32, u32), vk::ImageView>>,
    sampled: Vec<u32>,
    storage: Option<u32>,
    /// Whether the image went back to its window.
    gone: AtomicBool,
    /// Work that uses the image, if it is a window's.
    uses: Mutex<Vec<FrameUse>>,
}

impl VulkanTexture {
    /// Takes an image; it is destroyed with the texture if it is `owned`.
    fn new(
        context: &Arc<Context>,
        image: vk::Image,
        owned: bool,
        format: TextureFormat,
        home: vk::ImageLayout,
    ) -> Self {
        Self {
            context: context.clone(),
            image,
            memory: None,
            owned,
            format: VulkanBackend::format(format),
            aspect: if format.is_depth() { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR },
            home,
            begun: None,
            views: Vec::new(),
            targets: Mutex::default(),
            sampled: Vec::new(),
            storage: None,
            gone: AtomicBool::new(false),
            uses: Mutex::default(),
        }
    }

    /// An error if this was the frame of a window, which has its image back.
    fn check(&self) -> Result<()> {
        if self.gone.load(Ordering::Acquire) {
            return Err(Error::Invalid("a frame of a surface was used after it was shown or replaced".to_owned()));
        }
        Ok(())
    }

    /// The submission that has to be over before anyone uses the texture.
    fn begun(&self) -> u64 {
        self.begun.as_ref().map_or(0, |(_, submission)| *submission)
    }

    /// Gives the image its first layout and zeros, before anyone uses it: its memory may hold
    /// what another one left.
    fn begin(&mut self, beginner: &Arc<VulkanQueue>) -> Result<()> {
        self.begun = Some((beginner.clone(), beginner.begin(self)?));
        Ok(())
    }

    fn view(&self, ty: vk::ImageViewType, range: vk::ImageSubresourceRange) -> Result<vk::ImageView> {
        let info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(ty)
            .format(self.format)
            .subresource_range(range);
        // SAFETY: the image is alive, and the frontend checked the range.
        unsafe { self.context.device.create_image_view(&info, None) }.map_err(Context::error)
    }

    fn range(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            aspect_mask: self.aspect,
            base_mip_level: 0,
            level_count: vk::REMAINING_MIP_LEVELS,
            base_array_layer: 0,
            layer_count: vk::REMAINING_ARRAY_LAYERS,
        }
    }

    /// The view of a level and layer to draw to.
    fn target(&self, level: u32, layer: u32) -> Result<vk::ImageView> {
        let mut targets = Lock::get(&self.targets);
        if let Some(view) = targets.get(&(level, layer)) {
            return Ok(*view);
        }
        let range = vk::ImageSubresourceRange {
            base_mip_level: level,
            level_count: 1,
            base_array_layer: layer,
            layer_count: 1,
            ..self.range()
        };
        let view = self.view(vk::ImageViewType::TYPE_2D, range)?;
        targets.insert((level, layer), view);
        Ok(view)
    }
}

/// What is left to destroy of a texture that nobody has any more.
struct TextureRemains {
    context: Arc<Context>,
    /// `None` for the images of a window, which belong to it.
    image: Option<vk::Image>,
    memory: Option<Part>,
    views: Vec<vk::ImageView>,
    sampled: Vec<u32>,
    storage: Option<u32>,
}

impl Drop for TextureRemains {
    fn drop(&mut self) {
        for slot in &self.sampled {
            self.context.unbind(SPIRVWriter::TEXTURES, *slot);
        }
        if let Some(slot) = self.storage {
            self.context.unbind(SPIRVWriter::STORAGE, slot);
        }
        // SAFETY: running work keeps its textures, and what gave this one its
        // first layout is done, so nothing uses it.
        unsafe {
            for view in &self.views {
                self.context.device.destroy_image_view(*view, None);
            }
            if let Some(image) = self.image {
                self.context.device.destroy_image(image, None);
            }
        }
        if let Some(memory) = self.memory.take() {
            self.context.free(memory);
        }
    }
}

impl Drop for VulkanTexture {
    fn drop(&mut self) {
        let mut views = std::mem::take(&mut self.views);
        views.extend(std::mem::take(&mut *Lock::get(&self.targets)).into_values());
        let remains = TextureRemains {
            context: self.context.clone(),
            image: self.owned.then_some(self.image),
            memory: self.memory.take(),
            views,
            sampled: std::mem::take(&mut self.sampled),
            storage: self.storage.take(),
        };
        // Its first layout was given long ago, unless nobody used it.
        // (The images of windows have it from work that uses them.)
        if let Some((beginner, submission)) = self.begun.take() {
            beginner.leave(submission, remains);
        }
    }
}

impl TextureObject for VulkanTexture {
    /// For sampling, the number of the texture, and above it that of its view
    /// for loading texels.
    fn handle(&self, storage: bool) -> Option<u64> {
        if storage {
            return self.storage.map(u64::from);
        }
        let (first, last) = (*self.sampled.first()?, *self.sampled.last()?);
        Some(first as u64 | (last as u64) << 32)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct VulkanSampler {
    context: Arc<Context>,
    sampler: vk::Sampler,
    slot: Option<u32>,
}

impl Drop for VulkanSampler {
    fn drop(&mut self) {
        if let Some(slot) = self.slot {
            self.context.unbind(SPIRVWriter::SAMPLERS, slot);
        }
        // SAFETY: running work keeps its samplers.
        unsafe { self.context.device.destroy_sampler(self.sampler, None) };
    }
}

impl SamplerObject for VulkanSampler {
    fn handle(&self) -> u64 {
        self.slot.unwrap_or(0) as u64
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct VulkanProgram {
    context: Arc<Context>,
    pipeline: vk::Pipeline,
}

impl Drop for VulkanProgram {
    fn drop(&mut self) {
        // SAFETY: running work keeps its programs.
        unsafe { self.context.device.destroy_pipeline(self.pipeline, None) };
    }
}

impl Program for VulkanProgram {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A module that lives until its pipeline is made.
struct Module<'a> {
    context: &'a Context,
    module: vk::ShaderModule,
}

impl<'a> Module<'a> {
    fn new(context: &'a Context, kernel: &Kernel) -> Result<Self> {
        let source = context.supply.code(kernel)?;
        let code: Vec<u32> = source.bytes().as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
        let info = vk::ShaderModuleCreateInfo::default().code(&code);
        // SAFETY: the writer gives valid modules, which use only what was
        // enabled.
        let module = unsafe { context.device.create_shader_module(&info, None) };
        let module = module.map_err(|error| VulkanBackend::refused(&kernel.name, error))?;
        Ok(Self { context, module })
    }
}

impl Drop for Module<'_> {
    fn drop(&mut self) {
        // SAFETY: modules are not needed once the pipeline exists.
        unsafe { self.context.device.destroy_shader_module(self.module, None) };
    }
}

pub struct VulkanBackend {
    context: Arc<Context>,
    /// Gives textures their first layout.
    beginner: Arc<VulkanQueue>,
}

impl VulkanBackend {
    pub fn list() -> Vec<DeviceInfo> {
        let Ok(instance) = Instance::new(false) else { return Vec::new() };
        let devices = instance.devices().into_iter().enumerate();
        devices.filter_map(|(i, device)| Some(Abilities::of(&instance, device, i, true)?.info)).collect()
    }

    pub fn open(index: usize, options: &DeviceOptions, checked: bool) -> Result<Arc<dyn Backend>> {
        let instance = Instance::new(options.validation)?;
        let missing = || Error::Unavailable(format!("there is no Vulkan device {index}"));
        let device = instance.devices().get(index).copied().ok_or_else(missing)?;
        let abilities = Abilities::of(&instance, device, index, checked).ok_or_else(missing)?;
        let context = Context::new(instance, device, abilities, options)?;
        let beginner = Arc::new(VulkanQueue::new(context.clone(), QueueKind::General, None)?);
        Ok(Arc::new(Self { context, beginner }))
    }

    fn refused(name: &str, error: vk::Result) -> Error {
        match Context::error(error) {
            Error::Driver { backend, message } => Error::Compile { backend, kernel: name.to_owned(), message },
            // No fault of the kernel.
            error => error,
        }
    }

    fn format(format: TextureFormat) -> vk::Format {
        match format {
            TextureFormat::R8Unorm => vk::Format::R8_UNORM,
            TextureFormat::RG8Unorm => vk::Format::R8G8_UNORM,
            TextureFormat::RGBA8Unorm => vk::Format::R8G8B8A8_UNORM,
            TextureFormat::RGBA8UnormSRGB => vk::Format::R8G8B8A8_SRGB,
            TextureFormat::BGRA8Unorm => vk::Format::B8G8R8A8_UNORM,
            TextureFormat::BGRA8UnormSRGB => vk::Format::B8G8R8A8_SRGB,
            TextureFormat::R16Float => vk::Format::R16_SFLOAT,
            TextureFormat::RG16Float => vk::Format::R16G16_SFLOAT,
            TextureFormat::RGBA16Float => vk::Format::R16G16B16A16_SFLOAT,
            TextureFormat::R32Float => vk::Format::R32_SFLOAT,
            TextureFormat::RG32Float => vk::Format::R32G32_SFLOAT,
            TextureFormat::RGBA32Float => vk::Format::R32G32B32A32_SFLOAT,
            TextureFormat::Depth32Float => vk::Format::D32_SFLOAT,
        }
    }

    fn blend(blend: Blend) -> vk::PipelineColorBlendAttachmentState {
        let state = vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA);
        let factor = |factor| match factor {
            BlendFactor::Zero => vk::BlendFactor::ZERO,
            BlendFactor::One => vk::BlendFactor::ONE,
            BlendFactor::SourceColor => vk::BlendFactor::SRC_COLOR,
            BlendFactor::OneMinusSourceColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
            BlendFactor::SourceAlpha => vk::BlendFactor::SRC_ALPHA,
            BlendFactor::OneMinusSourceAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            BlendFactor::TargetColor => vk::BlendFactor::DST_COLOR,
            BlendFactor::OneMinusTargetColor => vk::BlendFactor::ONE_MINUS_DST_COLOR,
            BlendFactor::TargetAlpha => vk::BlendFactor::DST_ALPHA,
            BlendFactor::OneMinusTargetAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        };
        let Some((source, target)) = blend.factors() else { return state };
        let (source, target) = (factor(source), factor(target));
        state
            .blend_enable(true)
            .src_color_blend_factor(source)
            .src_alpha_blend_factor(source)
            .dst_color_blend_factor(target)
            .dst_alpha_blend_factor(target)
            .color_blend_op(vk::BlendOp::ADD)
            .alpha_blend_op(vk::BlendOp::ADD)
    }
}

impl Backend for VulkanBackend {
    fn info(&self) -> &DeviceInfo {
        &self.context.abilities.info
    }

    fn target(&self) -> &Target {
        &self.context.abilities.target
    }

    fn profile(&self) -> Option<Profile> {
        let Abilities { info, target, .. } = &self.context.abilities;
        let format = self.context.supply.format().clone();
        Some(Profile { info: info.clone(), target: target.clone(), format })
    }

    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>> {
        if size.checked_next_multiple_of(VulkanAllocation::WORDS).is_none_or(|size| size > self.info().max_allocation) {
            return Err(Error::OutOfMemory { bytes: size });
        }
        Ok(Arc::new(VulkanAllocation::new(&self.context, size, location)?))
    }

    unsafe fn import(&self, pointer: NonNull<u8>, size: u64) -> Result<Arc<dyn Allocation>> {
        // SAFETY: passed on to the caller.
        Ok(Arc::new(unsafe { VulkanAllocation::import(&self.context, pointer, size) }?))
    }

    fn memory(&self) -> Result<MemoryStatus> {
        Ok(self.context.memory())
    }

    fn settle(&self) {
        self.beginner.release_left();
    }

    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>> {
        let (context, abilities) = (&self.context, &self.context.abilities);
        let refuse = |message: String| {
            Err(Error::Compile { backend: BackendKind::Vulkan, kernel: kernel.name.clone(), message })
        };
        let lanes = abilities.info.subgroup_size;
        let full = SPIRVWriter::has_full_subgroups(kernel, lanes);
        let invocations = kernel.workgroup.iter().product();
        let most = abilities.max_workgroup;
        if !full && kernel.workgroup.iter().zip(most).any(|(size, most)| *size > most) {
            return refuse(format!("a workgroup of {:?}; the device allows {most:?}", kernel.workgroup));
        }
        let collective = SPIRVWriter::uses_subgroups(kernel);
        if collective && !abilities.allows_subgroups(invocations) {
            return refuse(format!("a workgroup of {invocations} has too many subgroups"));
        }
        let module = Module::new(context, kernel)?;
        let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(lanes);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module.module)
            .name(c"main");
        if full {
            stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }
        if collective && abilities.fixes_subgroups {
            stage = stage.push_next(&mut size);
        }
        let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(context.layout);
        // SAFETY: the structures live until after the call.
        let pipelines = unsafe { context.device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
        match pipelines {
            Ok(pipelines) => Ok(Arc::new(VulkanProgram { context: context.clone(), pipeline: pipelines[0] })),
            Err((_, error)) => Err(Self::refused(&kernel.name, error)),
        }
    }

    fn queue(&self, kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        Ok(Arc::new(VulkanQueue::new(self.context.clone(), kind, Some(self.beginner.clone()))?))
    }

    fn texture(&self, texture: &TextureDescriptor) -> Result<Arc<dyn TextureObject>> {
        let context = &self.context;
        let mut usage = vk::ImageUsageFlags::TRANSFER_DST;
        if texture.samples == 1 {
            usage |= vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC;
        }
        if texture.usage.target {
            usage |= if texture.format.is_depth() {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            } else {
                vk::ImageUsageFlags::COLOR_ATTACHMENT
            };
        }
        if texture.usage.storage {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        // Targets are drawn to in a layout of their own where that can be faster.
        let has_own = texture.usage.target && !texture.usage.storage && !context.abilities.unifies_layouts;
        let home = match (has_own, texture.samples) {
            (false, _) => vk::ImageLayout::GENERAL,
            (true, 1) => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            (true, _) if texture.format.is_depth() => vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            (true, _) => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        };
        let is_volume = texture.kind == TextureKind::D3;
        let (depth, layers) = if is_volume { (texture.depth, 1) } else { (1, texture.depth) };
        let mut info = vk::ImageCreateInfo::default()
            .image_type(if is_volume { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D })
            .format(Self::format(texture.format))
            .extent(vk::Extent3D { width: texture.width, height: texture.height, depth })
            .mip_levels(texture.levels)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::from_raw(texture.samples))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage);
        if texture.kind == TextureKind::Cube {
            info = info.flags(vk::ImageCreateFlags::CUBE_COMPATIBLE);
        }
        if context.sharing.len() > 1 {
            info = info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&context.sharing);
        }
        // SAFETY: the structures live until after each call; what was made is
        // destroyed when `object` is dropped.
        unsafe {
            let limits = context.instance.instance.get_physical_device_image_format_properties(
                context.physical,
                info.format,
                info.image_type,
                info.tiling,
                info.usage,
                info.flags,
            );
            let bytes = (0..texture.levels).map(|level| texture.level_size(level)).sum();
            if limits.is_ok_and(|limits| limits.max_resource_size < bytes) {
                return Err(Error::OutOfMemory { bytes });
            }
            let fits = limits.is_ok_and(|limits| {
                limits.max_extent.width >= texture.width
                    && limits.max_extent.height >= texture.height
                    && limits.max_extent.depth >= depth
                    && limits.max_array_layers >= layers
                    && limits.max_mip_levels >= texture.levels
                    && limits.sample_counts.contains(info.samples)
            });
            if !fits {
                return Err(Error::Unavailable(format!("{} has no textures like {texture:?}", self.info().name)));
            }
            let image = context.device.create_image(&info, None).map_err(Context::error)?;
            let mut object = VulkanTexture::new(context, image, true, texture.format, home);
            let requirements = context.device.get_image_memory_requirements(image);
            let memory = context.allocate(requirements, Purpose::Device, Resident::Image(image))?;
            let bound = context.device.bind_image_memory(image, memory.memory, memory.offset);
            object.memory = Some(memory);
            bound.map_err(Context::error)?;
            if texture.samples == 1 {
                let (first, second) = match texture.kind {
                    TextureKind::D2 => (vk::ImageViewType::TYPE_2D, None),
                    TextureKind::D2Array => (vk::ImageViewType::TYPE_2D_ARRAY, None),
                    TextureKind::D3 => (vk::ImageViewType::TYPE_3D, None),
                    TextureKind::Cube => (vk::ImageViewType::CUBE, Some(vk::ImageViewType::TYPE_2D_ARRAY)),
                };
                for ty in std::iter::once(first).chain(second) {
                    let view = object.view(ty, object.range())?;
                    object.views.push(view);
                    object.sampled.push(context.bind_image(SPIRVWriter::TEXTURES, view, home)?);
                }
            }
            if texture.usage.storage {
                let range = vk::ImageSubresourceRange { level_count: 1, ..object.range() };
                let view = object.view(vk::ImageViewType::TYPE_2D, range)?;
                object.views.push(view);
                object.storage = Some(context.bind_image(SPIRVWriter::STORAGE, view, home)?);
            }
            object.begin(&self.beginner)?;
            Ok(Arc::new(object))
        }
    }

    fn sampler(&self, sampler: &SamplerDescriptor) -> Result<Arc<dyn SamplerObject>> {
        let filter = |filter| match filter {
            Filter::Nearest => vk::Filter::NEAREST,
            Filter::Linear => vk::Filter::LINEAR,
        };
        let mode = |mode| match mode {
            AddressMode::Clamp => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            AddressMode::Repeat => vk::SamplerAddressMode::REPEAT,
            AddressMode::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
        };
        let info = vk::SamplerCreateInfo::default()
            .min_filter(filter(sampler.minify))
            .mag_filter(filter(sampler.magnify))
            .mipmap_mode(match sampler.mipmap {
                Filter::Nearest => vk::SamplerMipmapMode::NEAREST,
                Filter::Linear => vk::SamplerMipmapMode::LINEAR,
            })
            .address_mode_u(mode(sampler.address[0]))
            .address_mode_v(mode(sampler.address[1]))
            .address_mode_w(mode(sampler.address[2]))
            .min_lod(sampler.levels.0)
            .max_lod(sampler.levels.1);
        // SAFETY: the structure lives until after the call.
        let object = unsafe { self.context.device.create_sampler(&info, None) }.map_err(Context::error)?;
        let mut sampler = VulkanSampler { context: self.context.clone(), sampler: object, slot: None };
        sampler.slot = Some(self.context.bind_sampler(object)?);
        Ok(Arc::new(sampler))
    }

    fn pipeline(&self, vertex: &Kernel, fragment: &Kernel, state: &PipelineState) -> Result<Arc<dyn Program>> {
        let context = &self.context;
        let modules = [Module::new(context, vertex)?, Module::new(context, fragment)?];
        let stages = [(vk::ShaderStageFlags::VERTEX, &modules[0]), (vk::ShaderStageFlags::FRAGMENT, &modules[1])].map(
            |(stage, module)| {
                vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module.module).name(c"main")
            },
        );
        let input = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(match state.draw.topology {
            Topology::Triangles => vk::PrimitiveTopology::TRIANGLE_LIST,
            Topology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
        });
        let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .cull_mode(match state.draw.cull {
                Cull::None => vk::CullModeFlags::NONE,
                Cull::Clockwise => vk::CullModeFlags::BACK,
                Cull::CounterClockwise => vk::CullModeFlags::FRONT,
            })
            .line_width(1.0);
        let samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::from_raw(state.samples));
        let mut depth = vk::PipelineDepthStencilStateCreateInfo::default();
        if let Some(test) = state.draw.depth {
            depth = depth.depth_test_enable(true).depth_write_enable(test.write).depth_compare_op(match test.compare {
                DepthCompare::Always => vk::CompareOp::ALWAYS,
                DepthCompare::Less => vk::CompareOp::LESS,
                DepthCompare::LessOrEqual => vk::CompareOp::LESS_OR_EQUAL,
                DepthCompare::Equal => vk::CompareOp::EQUAL,
                DepthCompare::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
                DepthCompare::Greater => vk::CompareOp::GREATER,
            });
        }
        let blends = vec![Self::blend(state.draw.blend); state.colors.len()];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let formats: Vec<_> = state.colors.iter().map(|format| Self::format(*format)).collect();
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&formats)
            .depth_attachment_format(state.depth.map_or(vk::Format::UNDEFINED, Self::format));
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(context.layout)
            .push_next(&mut rendering);
        let name = format!("{} and {}", vertex.name, fragment.name);
        if state.draw.blend != Blend::Replace {
            for format in &state.colors {
                // SAFETY: a plain query.
                let known = unsafe {
                    let functions = &context.instance.instance;
                    functions.get_physical_device_format_properties(context.physical, Self::format(*format))
                };
                if !known.optimal_tiling_features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND) {
                    return Err(Error::Unavailable(format!("{} cannot blend {format:?}", self.info().name)));
                }
            }
        }
        // SAFETY: the structures live until after the call.
        match unsafe { context.device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) } {
            Ok(pipelines) => Ok(Arc::new(VulkanProgram { context: context.clone(), pipeline: pipelines[0] })),
            Err((_, error)) => Err(Self::refused(&name, error)),
        }
    }

    #[cfg(feature = "surface")]
    unsafe fn surface(
        &self,
        display: raw_window_handle::RawDisplayHandle,
        window: raw_window_handle::RawWindowHandle,
    ) -> Result<Box<dyn super::SurfaceObject>> {
        // SAFETY: passed on to the caller.
        Ok(Box::new(unsafe { surface::VulkanSurface::new(&self.context, display, window) }?))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
