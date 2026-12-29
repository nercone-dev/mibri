//! Textures and samplers.

use super::Object;
use super::context::Context;
use super::table::TableEntry;
use crate::backend::{SamplerObject, TextureObject};
use crate::error::{Error, Result};
use crate::texture::{AddressMode, Filter, SamplerDescriptor, TextureDescriptor, TextureFormat, TextureKind};
use objc2::rc::autoreleasepool;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::*;
use std::any::Any;
use std::sync::Arc;

pub(super) struct MetalTexture {
    pub(super) texture: Object<dyn MTLTexture>,
    /// What kernels sample, if it is not the texture itself.
    _view: Option<Object<dyn MTLTexture>>,
    /// `None` if kernels cannot use it.
    entry: Option<TableEntry>,
}

impl MetalTexture {
    pub(super) fn new(context: &Arc<Context>, texture: &TextureDescriptor) -> Result<Self> {
        autoreleasepool(|_| {
            let descriptor = MTLTextureDescriptor::new();
            descriptor.setTextureType(match texture.kind {
                TextureKind::D2 if texture.samples > 1 => MTLTextureType::Type2DMultisample,
                TextureKind::D2 => MTLTextureType::Type2D,
                TextureKind::D2Array => MTLTextureType::Type2DArray,
                TextureKind::D3 => MTLTextureType::Type3D,
                TextureKind::Cube => MTLTextureType::TypeCube,
            });
            descriptor.setPixelFormat(Self::format_of(texture.format));
            // SAFETY: sizes were checked against the limits of every GPU.
            unsafe {
                descriptor.setWidth(texture.width as usize);
                descriptor.setHeight(texture.height as usize);
                match texture.kind {
                    TextureKind::D2Array => descriptor.setArrayLength(texture.depth as usize),
                    TextureKind::D3 => descriptor.setDepth(texture.depth as usize),
                    TextureKind::D2 | TextureKind::Cube => {}
                }
                descriptor.setMipmapLevelCount(texture.levels as usize);
                descriptor.setSampleCount(texture.samples as usize);
            }
            let mut usage = MTLTextureUsage::ShaderRead;
            if texture.usage.target {
                usage |= MTLTextureUsage::RenderTarget;
            }
            if texture.usage.storage {
                usage |= MTLTextureUsage::ShaderWrite;
            }
            descriptor.setUsage(usage);
            descriptor.setStorageMode(MTLStorageMode::Private);
            let object = context.device.newTextureWithDescriptor(&descriptor);
            let bytes = (0..texture.levels).map(|level| texture.level_size(level)).sum();
            let object = object.ok_or(Error::OutOfMemory { bytes })?;
            if texture.samples > 1 {
                return Ok(Self::of_image(object));
            }
            let view = if texture.format.is_depth() { Some(Self::depth_view(&object)?) } else { None };
            let id = view.as_ref().unwrap_or(&object).gpuResourceID();
            let entry = Some(TableEntry::new(context, |context| &context.textures, id)?);
            Ok(Self { texture: object, _view: view, entry })
        })
    }

    /// Takes an image that kernels do not sample.
    pub(super) fn of_image(texture: Object<dyn MTLTexture>) -> Self {
        Self { texture, _view: None, entry: None }
    }

    pub(super) fn format_of(format: TextureFormat) -> MTLPixelFormat {
        match format {
            TextureFormat::R8Unorm => MTLPixelFormat::R8Unorm,
            TextureFormat::RG8Unorm => MTLPixelFormat::RG8Unorm,
            TextureFormat::RGBA8Unorm => MTLPixelFormat::RGBA8Unorm,
            TextureFormat::RGBA8UnormSRGB => MTLPixelFormat::RGBA8Unorm_sRGB,
            TextureFormat::BGRA8Unorm => MTLPixelFormat::BGRA8Unorm,
            TextureFormat::BGRA8UnormSRGB => MTLPixelFormat::BGRA8Unorm_sRGB,
            TextureFormat::R16Float => MTLPixelFormat::R16Float,
            TextureFormat::RG16Float => MTLPixelFormat::RG16Float,
            TextureFormat::RGBA16Float => MTLPixelFormat::RGBA16Float,
            TextureFormat::R32Float => MTLPixelFormat::R32Float,
            TextureFormat::RG32Float => MTLPixelFormat::RG32Float,
            TextureFormat::RGBA32Float => MTLPixelFormat::RGBA32Float,
            TextureFormat::Depth32Float => MTLPixelFormat::Depth32Float,
        }
    }

    /// Depth in the first channel only, as other formats have it.
    fn depth_view(texture: &ProtocolObject<dyn MTLTexture>) -> Result<Object<dyn MTLTexture>> {
        let swizzle = MTLTextureSwizzleChannels {
            red: MTLTextureSwizzle::Red,
            green: MTLTextureSwizzle::Zero,
            blue: MTLTextureSwizzle::Zero,
            alpha: MTLTextureSwizzle::One,
        };
        let layers = match texture.textureType() {
            MTLTextureType::TypeCube => 6,
            _ => texture.arrayLength(),
        };
        // SAFETY: the view has the format, type, levels and layers of the
        // texture.
        let view = unsafe {
            texture.newTextureViewWithPixelFormat_textureType_levels_slices_swizzle(
                texture.pixelFormat(),
                texture.textureType(),
                NSRange::new(0, texture.mipmapLevelCount()),
                NSRange::new(0, layers),
                swizzle,
            )
        };
        view.ok_or_else(|| Context::failed("no view of a depth texture could be made"))
    }
}

// SAFETY: Metal's textures can be used from any thread.
unsafe impl Send for MetalTexture {}
// SAFETY: as above.
unsafe impl Sync for MetalTexture {}

impl TextureObject for MetalTexture {
    fn handle(&self, _storage: bool) -> Option<u64> {
        self.entry.as_ref().map(|entry| entry.slot as u64)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub(super) struct MetalSampler {
    _sampler: Object<dyn MTLSamplerState>,
    entry: TableEntry,
}

impl MetalSampler {
    pub(super) fn new(context: &Arc<Context>, sampler: &SamplerDescriptor) -> Result<Self> {
        autoreleasepool(|_| {
            let filter = |filter| match filter {
                Filter::Nearest => MTLSamplerMinMagFilter::Nearest,
                Filter::Linear => MTLSamplerMinMagFilter::Linear,
            };
            let mode = |mode| match mode {
                AddressMode::Clamp => MTLSamplerAddressMode::ClampToEdge,
                AddressMode::Repeat => MTLSamplerAddressMode::Repeat,
                AddressMode::Mirror => MTLSamplerAddressMode::MirrorRepeat,
            };
            let descriptor = MTLSamplerDescriptor::new();
            descriptor.setMinFilter(filter(sampler.minify));
            descriptor.setMagFilter(filter(sampler.magnify));
            descriptor.setMipFilter(match sampler.mipmap {
                Filter::Nearest => MTLSamplerMipFilter::Nearest,
                Filter::Linear => MTLSamplerMipFilter::Linear,
            });
            descriptor.setSAddressMode(mode(sampler.address[0]));
            descriptor.setTAddressMode(mode(sampler.address[1]));
            descriptor.setRAddressMode(mode(sampler.address[2]));
            descriptor.setLodMinClamp(sampler.levels.0);
            descriptor.setLodMaxClamp(sampler.levels.1);
            descriptor.setSupportArgumentBuffers(true);
            let object = context.device.newSamplerStateWithDescriptor(&descriptor);
            let object = object.ok_or_else(|| Context::failed("no sampler could be made"))?;
            let entry = TableEntry::new(context, |context| &context.samplers, object.gpuResourceID())?;
            Ok(Self { _sampler: object, entry })
        })
    }
}

// SAFETY: samplers never change.
unsafe impl Send for MetalSampler {}
// SAFETY: as above.
unsafe impl Sync for MetalSampler {}

impl SamplerObject for MetalSampler {
    fn handle(&self) -> u64 {
        self.entry.slot as u64
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
