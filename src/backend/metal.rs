//! Metal, on the GPUs of Apple's systems.

mod context;
mod memory;
mod queue;
#[cfg(feature = "surface")]
mod surface;

use super::{Allocation, Backend, Program, QueueObject, SamplerObject, TextureObject};
use crate::buffer::MemoryLocation;
use crate::compile::c::CWriter;
use crate::device::{BackendKind, DeviceInfo, DeviceKind, DeviceOptions, QueueKind};
use crate::engine::Supply;
use crate::error::{Error, Result};
use crate::ir::{Builtin, Kernel, Op, Target};
use crate::memory::MemoryStatus;
use crate::precompile::Profile;
use crate::render::{BlendFactor, DepthCompare, PipelineState};
use crate::texture::{AddressMode, Filter, SamplerDescriptor, TextureDescriptor, TextureFormat, TextureKind};
use context::{Context, MetalProgram, Pooled};
use memory::{MetalAllocation, MetalSampler, MetalTexture, Table, TablePlace};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2::sel;
use objc2_foundation::{NSObjectProtocol, NSOperatingSystemVersion, NSPageSize, NSProcessInfo, NSRange};
use objc2_metal::*;
use queue::MetalQueue;
use std::any::Any;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};

type Object<T> = Retained<ProtocolObject<T>>;

pub struct MetalBackend {
    context: Arc<Context>,
    info: DeviceInfo,
    target: Target,
}

impl MetalBackend {
    const LANES: u32 = Profile::METAL_LANES;
    /// The most textures and samplers that can exist at a time.
    const TEXTURES: u32 = 1 << 18;
    const SAMPLERS: u32 = 2048;

    fn devices() -> Vec<Object<dyn MTLDevice>> {
        #[cfg(target_os = "macos")]
        {
            MTLCopyAllDevices().to_vec()
        }
        #[cfg(not(target_os = "macos"))]
        {
            MTLCreateSystemDefaultDevice().into_iter().collect()
        }
    }

    /// Whether the GPU has what every kernel may use: addresses in buffers,
    /// handles of textures, 32 lanes.
    fn is_supported(device: &ProtocolObject<dyn MTLDevice>) -> bool {
        // Older systems cannot turn off assumptions about NaNs and order.
        let has_math_modes = MTLCompileOptions::new().respondsToSelector(sel!(setMathMode:));
        has_math_modes && device.supportsFamily(MTLGPUFamily::Metal3) && device.supportsFamily(MTLGPUFamily::Apple7)
    }

    /// Whether kernels can use the matrix units. Their operations come as source
    /// code with the system, which was only seen to be there on macOS. Factors
    /// that a kernel has loaded itself are allowed from 26.2 on.
    fn has_tensors(device: &ProtocolObject<dyn MTLDevice>) -> bool {
        let version = NSOperatingSystemVersion { majorVersion: 26, minorVersion: 2, patchVersion: 0 };
        cfg!(target_os = "macos")
            && device.supportsFamily(MTLGPUFamily::Apple10)
            && NSProcessInfo::processInfo().isOperatingSystemAtLeastVersion(version)
    }

    fn describe(index: usize, device: &ProtocolObject<dyn MTLDevice>) -> DeviceInfo {
        let unified = device.hasUnifiedMemory();
        let size = device.maxThreadsPerThreadgroup();
        DeviceInfo {
            backend: BackendKind::Metal,
            index,
            name: device.name().to_string(),
            kind: if unified { DeviceKind::Integrated } else { DeviceKind::Discrete },
            memory: device.recommendedMaxWorkingSetSize(),
            unified_memory: unified,
            subgroup_size: Self::LANES,
            max_workgroup_invocations: size.width.min(1024) as u32,
            max_shared_memory: device.maxThreadgroupMemoryLength() as u32,
            max_allocation: device.maxBufferLength() as u64,
            float64: false,
            float16: true,
            atomic64: false,
            float32_filter: device.supports32BitFloatFiltering(),
            indirect_draws: true,
        }
    }

    pub fn list() -> Vec<DeviceInfo> {
        autoreleasepool(|_| {
            let devices = Self::devices();
            let devices = devices.iter().enumerate().filter(|(_, device)| Self::is_supported(device));
            devices.map(|(index, device)| Self::describe(index, device)).collect()
        })
    }

    pub fn open(index: usize, options: &DeviceOptions, checked: bool) -> Result<Arc<dyn Backend>> {
        autoreleasepool(|_| -> Result<Arc<dyn Backend>> {
            let device = Self::devices().into_iter().nth(index).filter(|device| Self::is_supported(device));
            let device = device.ok_or_else(|| Error::Unavailable(format!("there is no Metal device {index}")))?;
            let Profile { target, format, .. } = Profile::metal(Self::has_tensors(&device));
            let target = Target { checked, ..target };
            let info = Self::describe(index, &device);
            let samplers = device.maxArgumentBufferSamplerCount().min(Self::SAMPLERS as usize) as u32;
            let context = Context {
                textures: Table::new(&device, Self::TEXTURES)?,
                samplers: Table::new(&device, samplers)?,
                tools: OnceLock::new(),
                listener: MTLSharedEventListener::new(),
                supply: Supply::new(format, options),
                device: Pooled::new(device),
            };
            Ok(Arc::new(Self { context: Arc::new(context), info, target }))
        })
    }

    fn pixel_format(format: TextureFormat) -> MTLPixelFormat {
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

    fn blend_factor(factor: BlendFactor) -> MTLBlendFactor {
        match factor {
            BlendFactor::Zero => MTLBlendFactor::Zero,
            BlendFactor::One => MTLBlendFactor::One,
            BlendFactor::SourceColor => MTLBlendFactor::SourceColor,
            BlendFactor::OneMinusSourceColor => MTLBlendFactor::OneMinusSourceColor,
            BlendFactor::SourceAlpha => MTLBlendFactor::SourceAlpha,
            BlendFactor::OneMinusSourceAlpha => MTLBlendFactor::OneMinusSourceAlpha,
            BlendFactor::TargetColor => MTLBlendFactor::DestinationColor,
            BlendFactor::OneMinusTargetColor => MTLBlendFactor::OneMinusDestinationColor,
            BlendFactor::TargetAlpha => MTLBlendFactor::DestinationAlpha,
            BlendFactor::OneMinusTargetAlpha => MTLBlendFactor::OneMinusDestinationAlpha,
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

    fn depth_state(&self, state: &PipelineState) -> Result<Object<dyn MTLDepthStencilState>> {
        let descriptor = MTLDepthStencilDescriptor::new();
        if let Some(test) = state.draw.depth {
            descriptor.setDepthCompareFunction(match test.compare {
                DepthCompare::Always => MTLCompareFunction::Always,
                DepthCompare::Less => MTLCompareFunction::Less,
                DepthCompare::LessOrEqual => MTLCompareFunction::LessEqual,
                DepthCompare::Equal => MTLCompareFunction::Equal,
                DepthCompare::GreaterOrEqual => MTLCompareFunction::GreaterEqual,
                DepthCompare::Greater => MTLCompareFunction::Greater,
            });
            descriptor.setDepthWriteEnabled(test.write);
        }
        let state = self.context.device.newDepthStencilStateWithDescriptor(&descriptor);
        state.ok_or_else(|| Context::failed("no depth state could be made"))
    }
}

impl Backend for MetalBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn profile(&self) -> Option<Profile> {
        let (info, target) = (self.info.clone(), self.target.clone());
        Some(Profile { info, target, format: self.context.supply.format().clone() })
    }

    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>> {
        autoreleasepool(|_| {
            if size > self.info.max_allocation {
                return Err(Error::OutOfMemory { bytes: size });
            }
            let options = if self.info.unified_memory || location != MemoryLocation::Device {
                MTLResourceOptions::StorageModeShared
            } else {
                MTLResourceOptions::StorageModePrivate
            };
            // Kernels read small elements as part of whole words.
            let bytes = (size as usize).next_multiple_of(16);
            let buffer = self.context.device.newBufferWithLength_options(bytes, options);
            let buffer = buffer.ok_or(Error::OutOfMemory { bytes: size })?;
            Ok(Arc::new(MetalAllocation { buffer, location, size }) as Arc<dyn Allocation>)
        })
    }

    unsafe fn import(&self, pointer: NonNull<u8>, size: u64) -> Result<Arc<dyn Allocation>> {
        if size > self.info.max_allocation {
            return Err(Error::OutOfMemory { bytes: size });
        }
        let page = NSPageSize() as u64;
        if !(pointer.as_ptr() as u64).is_multiple_of(page) || !size.is_multiple_of(page) {
            return Err(Error::Invalid(format!("imported memory must start and end at a multiple of {page} bytes")));
        }
        // SAFETY: the caller keeps the memory valid.
        let buffer = autoreleasepool(|_| unsafe {
            self.context.device.newBufferWithBytesNoCopy_length_options_deallocator(
                pointer.cast(),
                size as usize,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        });
        let buffer = buffer.ok_or_else(|| Context::failed("the memory cannot be imported"))?;
        Ok(Arc::new(MetalAllocation { buffer, location: MemoryLocation::HostRead, size }))
    }

    fn memory(&self) -> Result<MemoryStatus> {
        let device = &self.context.device;
        let total = device.recommendedMaxWorkingSetSize();
        // Metal tells what this program holds. What others hold is seen where
        // they share the memory with the device.
        let own = total.saturating_sub(device.currentAllocatedSize() as u64);
        let host = MemoryStatus::of_host().filter(|_| self.info.unified_memory);
        Ok(MemoryStatus { total, available: host.map_or(own, |host| host.available.min(own)) })
    }

    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>> {
        autoreleasepool(|_| {
            let library = self.context.library_of(kernel)?;
            let pipeline = self.context.compute(&kernel.name, &library, CWriter::ENTRY)?;
            let refuse = |message: String| {
                Err(Error::Compile { backend: BackendKind::Metal, kernel: kernel.name.clone(), message })
            };
            let invocations = kernel.workgroup.iter().product::<u32>() as usize;
            if pipeline.maxTotalThreadsPerThreadgroup() < invocations {
                let most = pipeline.maxTotalThreadsPerThreadgroup();
                return refuse(format!("it needs too many registers for more than {most} invocations in a workgroup"));
            }
            // Indices made of these are taken to be small enough, or tell subgroups apart.
            let counts_lanes = |op: &Op| {
                use Builtin::{Lane, SubgroupCount, SubgroupID, SubgroupSize};
                matches!(op, Op::Builtin(Lane | SubgroupCount | SubgroupID | SubgroupSize))
            };
            let needs_lanes = kernel.collective || kernel.uses(&counts_lanes);
            if needs_lanes && pipeline.threadExecutionWidth() != Self::LANES as usize {
                return refuse(format!("its subgroups have {} lanes", pipeline.threadExecutionWidth()));
            }
            Ok(Arc::new(MetalProgram::Compute(Pooled::new(pipeline))) as Arc<dyn Program>)
        })
    }

    fn queue(&self, _kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        // Submitting waits when there are as many. Metal's own limit is 64. Each takes some
        // 100 KB of the host's memory, which Metal keeps.
        const SUBMISSIONS: usize = 256;
        autoreleasepool(|_| {
            let queue = self.context.device.newCommandQueueWithMaxCommandBufferCount(SUBMISSIONS);
            let (Some(queue), Some(event)) = (queue, self.context.device.newSharedEvent()) else {
                return Err(Context::failed("no queue could be made"));
            };
            let (context, state) = (self.context.clone(), Mutex::default());
            Ok(Arc::new(MetalQueue { context, queue, event, state }) as Arc<dyn QueueObject>)
        })
    }

    fn texture(&self, texture: &TextureDescriptor) -> Result<Arc<dyn TextureObject>> {
        autoreleasepool(|_| {
            let descriptor = MTLTextureDescriptor::new();
            descriptor.setTextureType(match texture.kind {
                TextureKind::D2 if texture.samples > 1 => MTLTextureType::Type2DMultisample,
                TextureKind::D2 => MTLTextureType::Type2D,
                TextureKind::D2Array => MTLTextureType::Type2DArray,
                TextureKind::D3 => MTLTextureType::Type3D,
                TextureKind::Cube => MTLTextureType::TypeCube,
            });
            descriptor.setPixelFormat(Self::pixel_format(texture.format));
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
            let object = self.context.device.newTextureWithDescriptor(&descriptor);
            let bytes = (0..texture.levels).map(|level| texture.level_size(level)).sum();
            let object = object.ok_or(Error::OutOfMemory { bytes })?;
            if texture.samples > 1 {
                return Ok(
                    Arc::new(MetalTexture { texture: object, _view: None, place: None }) as Arc<dyn TextureObject>
                );
            }
            let view = if texture.format.is_depth() { Some(Self::depth_view(&object)?) } else { None };
            let id = view.as_ref().unwrap_or(&object).gpuResourceID();
            let place = Some(TablePlace::new(&self.context, |context| &context.textures, id)?);
            Ok(Arc::new(MetalTexture { texture: object, _view: view, place }) as Arc<dyn TextureObject>)
        })
    }

    fn sampler(&self, sampler: &SamplerDescriptor) -> Result<Arc<dyn SamplerObject>> {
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
            let object = self.context.device.newSamplerStateWithDescriptor(&descriptor);
            let object = object.ok_or_else(|| Context::failed("no sampler could be made"))?;
            let place = TablePlace::new(&self.context, |context| &context.samplers, object.gpuResourceID())?;
            Ok(Arc::new(MetalSampler { _sampler: Pooled::new(object), place }) as Arc<dyn SamplerObject>)
        })
    }

    fn pipeline(&self, vertex: &Kernel, fragment: &Kernel, state: &PipelineState) -> Result<Arc<dyn Program>> {
        autoreleasepool(|_| {
            let name = format!("{} and {}", vertex.name, fragment.name);
            let function = |kernel: &Kernel, entry: &str| Context::function(&*self.context.library_of(kernel)?, entry);
            let descriptor = MTLRenderPipelineDescriptor::new();
            descriptor.setVertexFunction(Some(&*function(vertex, "mibri_vertex")?));
            descriptor.setFragmentFunction(Some(&*function(fragment, "mibri_fragment")?));
            descriptor.setRasterSampleCount(state.samples as usize);
            for (index, format) in state.colors.iter().enumerate() {
                // SAFETY: a pass has at most four colours.
                let color = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(index) };
                color.setPixelFormat(Self::pixel_format(*format));
                let Some((source, target)) = state.draw.blend.factors() else { continue };
                let (source, target) = (Self::blend_factor(source), Self::blend_factor(target));
                color.setBlendingEnabled(true);
                color.setSourceRGBBlendFactor(source);
                color.setSourceAlphaBlendFactor(source);
                color.setDestinationRGBBlendFactor(target);
                color.setDestinationAlphaBlendFactor(target);
            }
            if let Some(format) = state.depth {
                descriptor.setDepthAttachmentPixelFormat(Self::pixel_format(format));
            }
            let pipeline =
                self.context.device.newRenderPipelineStateWithDescriptor_error(&descriptor).map_err(|error| {
                    Error::Compile { backend: BackendKind::Metal, kernel: name, message: Context::message(&error) }
                })?;
            let (pipeline, depth) = (Pooled::new(pipeline), Pooled::new(self.depth_state(state)?));
            Ok(Arc::new(MetalProgram::Render { pipeline, depth, state: state.clone() }) as Arc<dyn Program>)
        })
    }

    #[cfg(feature = "surface")]
    unsafe fn surface(
        &self,
        _display: raw_window_handle::RawDisplayHandle,
        window: raw_window_handle::RawWindowHandle,
    ) -> Result<Box<dyn super::SurfaceObject>> {
        // SAFETY: passed on to the caller.
        Ok(Box::new(unsafe { surface::MetalSurface::new(&self.context.device, window) }?))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
