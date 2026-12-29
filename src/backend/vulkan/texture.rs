//! Textures and samplers.

use super::allocator::{Part, Purpose, Resident};
use super::context::Context;
use super::queue::VulkanQueue;
use super::timeline::FrameUse;
use crate::backend::{SamplerObject, TextureObject};
use crate::compile::spirv::SPIRVWriter;
use crate::error::{Error, Result};
use crate::system::Lock;
use crate::texture::{AddressMode, Filter, SamplerDescriptor, TextureDescriptor, TextureFormat, TextureKind};
use ash::vk;
use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub(super) struct VulkanTexture {
    context: Arc<Context>,
    pub(super) image: vk::Image,
    /// `None` for the images of a window, which belong to it.
    memory: Option<Part>,
    pub(super) owned: bool,
    format: vk::Format,
    pub(super) aspect: vk::ImageAspectFlags,
    /// The layout between uses.
    pub(super) layout: vk::ImageLayout,
    /// The submission that gives the image its first layout, unless it is a window's.
    initialized: Option<(Arc<VulkanQueue>, u64)>,
    views: Vec<vk::ImageView>,
    /// Views of single levels and layers, made when they are drawn to.
    targets: Mutex<HashMap<(u32, u32), vk::ImageView>>,
    sampled: Vec<u32>,
    storage: Option<u32>,
    /// Whether the image went back to its window.
    pub(super) gone: AtomicBool,
    /// Work that uses the image, if it is a window's.
    pub(super) uses: Mutex<Vec<FrameUse>>,
}

impl VulkanTexture {
    /// Makes a texture, which `initializer` gives its first layout and zeros: its memory may hold what
    /// another one left.
    pub(super) fn new(
        context: &Arc<Context>,
        initializer: &Arc<VulkanQueue>,
        texture: &TextureDescriptor,
    ) -> Result<Self> {
        let info = Self::info(context, texture);
        Self::check_limits(context, texture, &info)?;
        // SAFETY: the structures live until after the call.
        let image = unsafe { context.device.create_image(&info, None) }.map_err(Context::error)?;
        let layout = Self::layout_between_uses(context, texture);
        // From here on dropping the object cleans up.
        let mut object = Self::of_image(context, image, true, texture.format, layout);
        object.allocate()?;
        object.bind(texture)?;
        object.initialized = Some((initializer.clone(), initializer.initialize(&object)?));
        Ok(object)
    }

    /// Takes an image; it is destroyed with the texture if it is `owned`.
    pub(super) fn of_image(
        context: &Arc<Context>,
        image: vk::Image,
        owned: bool,
        format: TextureFormat,
        layout: vk::ImageLayout,
    ) -> Self {
        Self {
            context: context.clone(),
            image,
            memory: None,
            owned,
            format: Self::format_of(format),
            aspect: if format.is_depth() { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR },
            layout,
            initialized: None,
            views: Vec::new(),
            targets: Mutex::default(),
            sampled: Vec::new(),
            storage: None,
            gone: AtomicBool::new(false),
            uses: Mutex::default(),
        }
    }

    fn info<'a>(context: &'a Context, texture: &TextureDescriptor) -> vk::ImageCreateInfo<'a> {
        let is_volume = texture.kind == TextureKind::D3;
        let (depth, layers) = if is_volume { (texture.depth, 1) } else { (1, texture.depth) };
        let is_cube = texture.kind == TextureKind::Cube;
        let (sharing, families) = context.families.sharing();
        vk::ImageCreateInfo::default()
            .flags(if is_cube { vk::ImageCreateFlags::CUBE_COMPATIBLE } else { vk::ImageCreateFlags::empty() })
            .image_type(if is_volume { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D })
            .format(Self::format_of(texture.format))
            .extent(vk::Extent3D { width: texture.width, height: texture.height, depth })
            .mip_levels(texture.levels)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::from_raw(texture.samples))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(Self::usage(texture))
            .sharing_mode(sharing)
            .queue_family_indices(families)
    }

    fn usage(texture: &TextureDescriptor) -> vk::ImageUsageFlags {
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
        usage
    }

    fn layout_between_uses(context: &Context, texture: &TextureDescriptor) -> vk::ImageLayout {
        // Targets are drawn to in a layout of their own where that can be faster.
        let has_own = texture.usage.target && !texture.usage.storage && !context.abilities.unifies_layouts;
        match (has_own, texture.samples) {
            (false, _) => vk::ImageLayout::GENERAL,
            (true, 1) => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            (true, _) if texture.format.is_depth() => vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            (true, _) => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }
    }

    /// Whether the device can have an image like this.
    fn check_limits(context: &Context, texture: &TextureDescriptor, info: &vk::ImageCreateInfo<'_>) -> Result<()> {
        // SAFETY: the device is one of the instance.
        let limits = unsafe {
            context.instance.instance.get_physical_device_image_format_properties(
                context.physical,
                info.format,
                info.image_type,
                info.tiling,
                info.usage,
                info.flags,
            )
        };
        let bytes = (0..texture.levels).map(|level| texture.level_size(level)).sum();
        if limits.is_ok_and(|limits| limits.max_resource_size < bytes) {
            return Err(Error::OutOfMemory { bytes });
        }
        let fits = limits.is_ok_and(|limits| {
            limits.max_extent.width >= info.extent.width
                && limits.max_extent.height >= info.extent.height
                && limits.max_extent.depth >= info.extent.depth
                && limits.max_array_layers >= info.array_layers
                && limits.max_mip_levels >= info.mip_levels
                && limits.sample_counts.contains(info.samples)
        });
        if !fits {
            let name = &context.abilities.info.name;
            return Err(Error::Unavailable(format!("{name} has no textures like {texture:?}")));
        }
        Ok(())
    }

    /// Gives a new image its memory.
    fn allocate(&mut self) -> Result<()> {
        let device = &self.context.device;
        // SAFETY: the image is new, and the memory is allocated for it.
        unsafe {
            let requirements = device.get_image_memory_requirements(self.image);
            let memory = self.context.allocate(requirements, Purpose::Device, Resident::Image(self.image))?;
            let bound = device.bind_image_memory(self.image, memory.memory, memory.offset);
            self.memory = Some(memory);
            bound.map_err(Context::error)
        }
    }

    /// Lets kernels find a new texture.
    fn bind(&mut self, texture: &TextureDescriptor) -> Result<()> {
        if texture.samples == 1 {
            let (first, second) = match texture.kind {
                TextureKind::D2 => (vk::ImageViewType::TYPE_2D, None),
                TextureKind::D2Array => (vk::ImageViewType::TYPE_2D_ARRAY, None),
                TextureKind::D3 => (vk::ImageViewType::TYPE_3D, None),
                TextureKind::Cube => (vk::ImageViewType::CUBE, Some(vk::ImageViewType::TYPE_2D_ARRAY)),
            };
            for ty in std::iter::once(first).chain(second) {
                let view = self.view(ty, self.range())?;
                self.views.push(view);
                self.sampled.push(self.context.bind_image(SPIRVWriter::TEXTURES, view, self.layout)?);
            }
        }
        if texture.usage.storage {
            let range = vk::ImageSubresourceRange { level_count: 1, ..self.range() };
            let view = self.view(vk::ImageViewType::TYPE_2D, range)?;
            self.views.push(view);
            self.storage = Some(self.context.bind_image(SPIRVWriter::STORAGE, view, self.layout)?);
        }
        Ok(())
    }

    /// An error if this was the frame of a window, which has its image back.
    pub(super) fn check(&self) -> Result<()> {
        if self.gone.load(Ordering::Acquire) {
            return Err(Error::Invalid("a frame of a surface was used after it was shown or replaced".to_owned()));
        }
        Ok(())
    }

    /// The submission of `VulkanBackend::initializer` that has to be over before anyone uses the texture.
    pub(super) fn initialized(&self) -> u64 {
        self.initialized.as_ref().map_or(0, |(_, submission)| *submission)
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

    /// All of the image.
    pub(super) fn range(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            aspect_mask: self.aspect,
            base_mip_level: 0,
            level_count: vk::REMAINING_MIP_LEVELS,
            base_array_layer: 0,
            layer_count: vk::REMAINING_ARRAY_LAYERS,
        }
    }

    /// One level and layer of the image.
    pub(super) fn part(&self, level: u32, layer: u32) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            aspect_mask: self.aspect,
            base_mip_level: level,
            level_count: 1,
            base_array_layer: layer,
            layer_count: 1,
        }
    }

    /// The view of a level and layer to draw to.
    pub(super) fn target(&self, level: u32, layer: u32) -> Result<vk::ImageView> {
        let mut targets = Lock::get(&self.targets);
        if let Some(view) = targets.get(&(level, layer)) {
            return Ok(*view);
        }
        let view = self.view(vk::ImageViewType::TYPE_2D, self.part(level, layer))?;
        targets.insert((level, layer), view);
        Ok(view)
    }

    pub(super) fn format_of(format: TextureFormat) -> vk::Format {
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
        if let Some((initializer, submission)) = self.initialized.take() {
            initializer.leave(submission, remains);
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

/// What is left to destroy of a texture that nobody has any more.
pub(super) struct TextureRemains {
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
            self.context.descriptors.unbind(SPIRVWriter::TEXTURES, *slot);
        }
        if let Some(slot) = self.storage {
            self.context.descriptors.unbind(SPIRVWriter::STORAGE, slot);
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

pub(super) struct VulkanSampler {
    context: Arc<Context>,
    sampler: vk::Sampler,
    slot: Option<u32>,
}

impl VulkanSampler {
    pub(super) fn new(context: &Arc<Context>, sampler: &SamplerDescriptor) -> Result<Self> {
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
        let object = unsafe { context.device.create_sampler(&info, None) }.map_err(Context::error)?;
        let mut sampler = Self { context: context.clone(), sampler: object, slot: None };
        sampler.slot = Some(context.bind_sampler(object)?);
        Ok(sampler)
    }
}

impl Drop for VulkanSampler {
    fn drop(&mut self) {
        if let Some(slot) = self.slot {
            self.context.descriptors.unbind(SPIRVWriter::SAMPLERS, slot);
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
