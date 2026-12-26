//! Metal, on the GPUs of Apple's systems.

#[cfg(feature = "surface")]
mod surface;

use super::{
    Allocation, Backend, Command, GroupCount, Program, QueueObject, Resource, SamplerObject, Slots, TextureObject,
};
use crate::buffer::MemoryLocation;
use crate::commands::Fence;
use crate::compile::c::{CWriter, Dialect};
use crate::device::{BackendKind, DeviceInfo, DeviceKind, DeviceOptions, Lock, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Access, Builtin, Kernel, Op, Scalar, Target, TextureModel, TileShape};
use crate::memory::MemoryStatus;
use crate::render::{
    BlendFactor, Cull, DepthCompare, DrawArguments, IndexedDrawArguments, Load, PipelineState, RenderPass, Topology,
    Vertices,
};
use crate::texture::{
    AddressMode, Filter, SamplerDescriptor, SamplerStorage, TextureDescriptor, TextureFormat, TextureKind,
    TextureMemory, TextureRegion, TextureStorage,
};
use block2::RcBlock;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2::sel;
use objc2_foundation::{
    NSError, NSObjectProtocol, NSOperatingSystemVersion, NSPageSize, NSProcessInfo, NSRange, NSString,
};
use objc2_metal::*;
use std::any::Any;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

type Object<T> = Retained<ProtocolObject<T>>;

struct MetalAllocation {
    buffer: Object<dyn MTLBuffer>,
    location: MemoryLocation,
    size: u64,
}

// SAFETY: Metal's buffers can be used from any thread.
unsafe impl Send for MetalAllocation {}
// SAFETY: as above.
unsafe impl Sync for MetalAllocation {}

impl Allocation for MetalAllocation {
    fn address(&self) -> u64 {
        self.buffer.gpuAddress()
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn mapped(&self) -> Option<NonNull<u8>> {
        (self.buffer.storageMode() == MTLStorageMode::Shared).then(|| self.buffer.contents().cast())
    }

    fn location(&self) -> MemoryLocation {
        self.location
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Ids of resources in memory, where kernels find them by number.
struct Table {
    buffer: Object<dyn MTLBuffer>,
    slots: Mutex<Slots>,
}

impl Table {
    fn new(device: &ProtocolObject<dyn MTLDevice>, length: u32) -> Result<Self> {
        let bytes = length as usize * size_of::<MTLResourceID>();
        let buffer = device.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared);
        let buffer = buffer.ok_or(Error::OutOfMemory { bytes: bytes as u64 })?;
        Ok(Self { buffer, slots: Mutex::new(Slots::new(length)) })
    }

    fn insert(&self, id: MTLResourceID) -> Result<u32> {
        let slot = Lock::get(&self.slots).take();
        let slot = slot.ok_or_else(|| Context::failed("more textures or samplers than its tables have places for"))?;
        // SAFETY: the slot is inside of the buffer, and no work uses it.
        unsafe { self.buffer.contents().cast::<MTLResourceID>().add(slot as usize).write(id) };
        Ok(slot)
    }
}

/// A place in one of the tables, free again when dropped.
struct TablePlace {
    context: Arc<Context>,
    table: fn(&Context) -> &Table,
    slot: u32,
}

impl TablePlace {
    fn new(context: &Arc<Context>, table: fn(&Context) -> &Table, id: MTLResourceID) -> Result<Self> {
        let slot = table(context).insert(id)?;
        Ok(Self { context: context.clone(), table, slot })
    }
}

impl Drop for TablePlace {
    fn drop(&mut self) {
        Lock::get(&(self.table)(&self.context).slots).give(self.slot);
    }
}

struct MetalTexture {
    texture: Object<dyn MTLTexture>,
    /// What kernels sample, if it is not the texture itself.
    _view: Option<Object<dyn MTLTexture>>,
    /// `None` if kernels cannot use it.
    place: Option<TablePlace>,
}

// SAFETY: Metal's textures can be used from any thread.
unsafe impl Send for MetalTexture {}
// SAFETY: as above.
unsafe impl Sync for MetalTexture {}

impl TextureObject for MetalTexture {
    fn handle(&self, _storage: bool) -> Option<u64> {
        self.place.as_ref().map(|place| place.slot as u64)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct MetalSampler {
    _sampler: Object<dyn MTLSamplerState>,
    place: TablePlace,
}

// SAFETY: samplers never change.
unsafe impl Send for MetalSampler {}
// SAFETY: as above.
unsafe impl Sync for MetalSampler {}

impl SamplerObject for MetalSampler {
    fn handle(&self) -> u64 {
        self.place.slot as u64
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

enum MetalProgram {
    Compute(Object<dyn MTLComputePipelineState>),
    Render {
        pipeline: Object<dyn MTLRenderPipelineState>,
        depth: Object<dyn MTLDepthStencilState>,
        state: PipelineState,
    },
}

// SAFETY: pipeline states never change.
unsafe impl Send for MetalProgram {}
// SAFETY: as above.
unsafe impl Sync for MetalProgram {}

impl Program for MetalProgram {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// What the parts of the backend share.
struct Context {
    device: Object<dyn MTLDevice>,
    textures: Table,
    samplers: Table,
    /// Fills memory with words; Metal itself fills with bytes.
    fill: OnceLock<Object<dyn MTLComputePipelineState>>,
}

// SAFETY: devices and pipeline states can be used from any thread.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

impl Context {
    /// The language of kernels, and of those with tensors.
    const VERSION: MTLLanguageVersion = MTLLanguageVersion::Version3_2;
    const TENSOR_VERSION: MTLLanguageVersion = MTLLanguageVersion::Version4_0;

    const FILL: &'static str = "#include <metal_stdlib>
kernel void mibri_fill(device uint* to [[buffer(0)]], constant uint& value [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) { to[i] = value; }";

    fn message(error: &NSError) -> String {
        error.localizedDescription().to_string()
    }

    fn library(&self, name: &str, source: &str, version: MTLLanguageVersion) -> Result<Object<dyn MTLLibrary>> {
        let options = MTLCompileOptions::new();
        // Kernels say themselves what may be contracted or reordered.
        options.setMathMode(MTLMathMode::Safe);
        options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        // Equal positions of two pipelines give equal depths.
        options.setPreserveInvariance(true);
        options.setLanguageVersion(version);
        self.device.newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options)).map_err(|error| {
            Error::Compile { backend: BackendKind::Metal, kernel: name.to_owned(), message: Self::message(&error) }
        })
    }

    fn function(library: &ProtocolObject<dyn MTLLibrary>, name: &str) -> Result<Object<dyn MTLFunction>> {
        library.newFunctionWithName(&NSString::from_str(name)).ok_or_else(|| Error::Compile {
            backend: BackendKind::Metal,
            kernel: name.to_owned(),
            message: "the function is missing from its library".to_owned(),
        })
    }

    fn compute(
        &self,
        name: &str,
        source: &str,
        entry: &str,
        version: MTLLanguageVersion,
    ) -> Result<Object<dyn MTLComputePipelineState>> {
        let library = self.library(name, source, version)?;
        let function = Self::function(&library, entry)?;
        self.device.newComputePipelineStateWithFunction_error(&function).map_err(|error| Error::Compile {
            backend: BackendKind::Metal,
            kernel: name.to_owned(),
            message: Self::message(&error),
        })
    }

    fn fill(&self) -> Result<&Object<dyn MTLComputePipelineState>> {
        if let Some(fill) = self.fill.get() {
            return Ok(fill);
        }
        // A failure is not kept: there may be room for it the next time.
        let fill = self.compute("fill", Self::FILL, "mibri_fill", Self::VERSION)?;
        Ok(self.fill.get_or_init(|| fill))
    }

    fn failed(message: impl Into<String>) -> Error {
        Error::Driver { backend: BackendKind::Metal, message: message.into() }
    }
}

pub struct MetalBackend {
    context: Arc<Context>,
    info: DeviceInfo,
    target: Target,
}

impl MetalBackend {
    const LANES: u32 = 32;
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

    /// Every GPU multiplies SIMD-group matrices. Those from the M5 and A19 on
    /// have matrix units, which are many times as fast.
    fn tiles(device: &ProtocolObject<dyn MTLDevice>) -> Vec<TileShape> {
        let floats = [(Scalar::F32, Scalar::F32), (Scalar::F16, Scalar::F32), (Scalar::F16, Scalar::F16)];
        let integers = [(Scalar::I8, Scalar::I32), (Scalar::U8, Scalar::U32)];
        let shapes = |[rows, inner, columns]: [u32; 3], scalars: &[(Scalar, Scalar)]| -> Vec<TileShape> {
            let shape = |(a, accumulator)| TileShape { rows, inner, columns, a, b: a, accumulator };
            scalars.iter().copied().map(shape).collect()
        };
        let mut tiles = shapes([8; 3], &floats);
        if Self::has_tensors(device) {
            // Sums of `f32` from factors of `f32` in larger tiles take more
            // registers than there are.
            tiles.extend(shapes([16, 32, 32], &floats[..1]));
            tiles.extend(shapes([32; 3], &floats[1..]));
            tiles.extend(shapes([32; 3], &integers));
            // Metal also allows 16 x 32 x 16. An M5 gave wrong sums of `i8` with
            // it, and is faster with SIMD-group matrices for others.
        }
        tiles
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

    pub fn open(index: usize, _options: &DeviceOptions, checked: bool) -> Result<Arc<dyn Backend>> {
        autoreleasepool(|_| -> Result<Arc<dyn Backend>> {
            let device = Self::devices().into_iter().nth(index).filter(|device| Self::is_supported(device));
            let device = device.ok_or_else(|| Error::Unavailable(format!("there is no Metal device {index}")))?;
            let target = Target {
                backend: BackendKind::Metal,
                checked,
                subgroup_size: Self::LANES,
                textures: TextureModel::Hardware,
                own_math: false,
                fma: true,
                exact_fma: true,
                reductions: Target::WORDS,
                float_atomics: true,
                long_loops: false,
                tiles: Self::tiles(&device),
                tile_alignment: 1,
                max_groups: [u32::MAX; 3],
                max_invocations: None,
            };
            let info = Self::describe(index, &device);
            let samplers = device.maxArgumentBufferSamplerCount().min(Self::SAMPLERS as usize) as u32;
            let context = Context {
                textures: Table::new(&device, Self::TEXTURES)?,
                samplers: Table::new(&device, samplers)?,
                fill: OnceLock::new(),
                device,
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
        let buffer = unsafe {
            self.context.device.newBufferWithBytesNoCopy_length_options_deallocator(
                pointer.cast(),
                size as usize,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        };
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
            let mut source = CWriter::prelude(Dialect::Metal).to_owned() + &CWriter::write(Dialect::Metal, kernel);
            let mut version = Context::VERSION;
            if CWriter::has_tensors(kernel) {
                source.insert_str(0, CWriter::tensor_prelude());
                version = Context::TENSOR_VERSION;
            }
            let pipeline = self.context.compute(&kernel.name, &source, CWriter::ENTRY, version)?;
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
            Ok(Arc::new(MetalProgram::Compute(pipeline)) as Arc<dyn Program>)
        })
    }

    fn queue(&self, _kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        // Submitting waits when there are as many. Metal's own limit is 64.
        const SUBMISSIONS: usize = 1024;
        let queue = self.context.device.newCommandQueueWithMaxCommandBufferCount(SUBMISSIONS);
        let event = self.context.device.newSharedEvent();
        let (Some(queue), Some(event)) = (queue, event) else { return Err(Context::failed("no queue could be made")) };
        Ok(Arc::new(MetalQueue { context: self.context.clone(), queue, event, state: Mutex::default() }))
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
            Ok(Arc::new(MetalSampler { _sampler: object, place }) as Arc<dyn SamplerObject>)
        })
    }

    fn pipeline(&self, vertex: &Kernel, fragment: &Kernel, state: &PipelineState) -> Result<Arc<dyn Program>> {
        autoreleasepool(|_| {
            let name = format!("{} and {}", vertex.name, fragment.name);
            let function = |kernel: &Kernel, entry: &str| {
                let source = CWriter::prelude(Dialect::Metal).to_owned() + &CWriter::write(Dialect::Metal, kernel);
                Context::function(&*self.context.library(&kernel.name, &source, Context::VERSION)?, entry)
            };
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
            let depth = self.depth_state(state)?;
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

#[derive(Default)]
struct QueueState {
    last: u64,
    running: VecDeque<(u64, Object<dyn MTLCommandBuffer>)>,
    failures: HashMap<u64, Error>,
}

struct MetalQueue {
    context: Arc<Context>,
    queue: Object<dyn MTLCommandQueue>,
    event: Object<dyn MTLSharedEvent>,
    state: Mutex<QueueState>,
}

// SAFETY: command queues, shared events and committed command buffers can be
// used from any thread.
unsafe impl Send for MetalQueue {}
// SAFETY: as above.
unsafe impl Sync for MetalQueue {}

impl MetalQueue {
    /// How long a thread stays awake for the result of work that is over.
    const SETTLING: Duration = Duration::from_micros(200);

    /// The result of a command buffer that is done.
    fn outcome(buffer: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<()> {
        match buffer.error() {
            None => Ok(()),
            Some(error) => Err(Context::failed(Context::message(&error))),
        }
    }

    fn is_finished(buffer: &ProtocolObject<dyn MTLCommandBuffer>) -> bool {
        matches!(buffer.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
    }

    /// The command buffer of a submission, unless it is known to be done.
    fn find(&self, submission: u64) -> Result<Option<Object<dyn MTLCommandBuffer>>> {
        let state = Lock::get(&self.state);
        if let Some(error) = state.failures.get(&submission) {
            return Err(error.clone());
        }
        Ok(state.running.iter().find(|(number, _)| *number == submission).map(|(_, buffer)| buffer.clone()))
    }
}

impl QueueObject for MetalQueue {
    unsafe fn submit(&self, commands: Arc<Vec<Command>>, waits: &[Fence]) -> Result<u64> {
        autoreleasepool(|_| {
            let buffer =
                self.queue.commandBuffer().ok_or_else(|| Context::failed("no command buffer could be made"))?;
            for fence in waits {
                match fence.queue.as_any().downcast_ref::<Self>() {
                    Some(queue) => buffer.encodeWaitForEvent_value(queue.event.as_ref(), fence.submission),
                    None => fence.wait()?,
                }
            }
            let mut encoder = Encoder { context: &self.context, buffer: &buffer, current: Current::None };
            for command in commands.iter() {
                if let Err(error) = encoder.encode(command) {
                    encoder.end();
                    return Err(error);
                }
            }
            encoder.end();
            let mut state = Lock::get(&self.state);
            state.last += 1;
            let submission = state.last;
            buffer.encodeSignalEvent_value(self.event.as_ref(), submission);
            let event = self.event.clone();
            // Work that failed signals nothing; other queues must not wait for
            // it forever.
            let done = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                if event.signaledValue() < submission {
                    event.setSignaledValue(submission);
                }
            });
            // SAFETY: the block takes what the handler gives, and the command
            // buffer keeps it.
            unsafe { buffer.addCompletedHandler(RcBlock::as_ptr(&done)) };
            buffer.commit();
            while let Some((number, buffer)) = state.running.front()
                && Self::is_finished(buffer)
            {
                let (number, result) = (*number, Self::outcome(buffer));
                if let Err(error) = result {
                    state.failures.insert(number, error);
                }
                state.running.pop_front();
            }
            state.running.push_back((submission, buffer));
            Ok(submission)
        })
    }

    fn is_done(&self, submission: u64) -> Result<bool> {
        match self.find(submission)? {
            None => Ok(true),
            Some(buffer) if Self::is_finished(&buffer) => Self::outcome(&buffer).map(|()| true),
            Some(_) => Ok(false),
        }
    }

    fn wait(&self, submission: u64, timeout: Option<Duration>) -> Result<()> {
        let Some(buffer) = self.find(submission)? else { return Ok(()) };
        // The event wakes a thread in less than half the time that
        // `waitUntilCompleted` takes.
        // Rounded up: less than a millisecond is not no time at all.
        // (Metal takes some very large numbers for no time.)
        const YEAR: u128 = 365 * 24 * 3600 * 1000;
        let limit = timeout.map_or(YEAR, |timeout| timeout.as_nanos().div_ceil(1_000_000).min(YEAR)) as u64;
        if !self.event.waitUntilSignaledValue_timeoutMS(submission, limit) && timeout.is_some() {
            return Err(Error::Timeout);
        }
        // Whether the work failed is known some microseconds later.
        let signaled = Instant::now();
        while !Self::is_finished(&buffer) {
            if signaled.elapsed() > Self::SETTLING {
                buffer.waitUntilCompleted();
            }
            std::thread::yield_now();
        }
        Self::outcome(&buffer)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

enum Current {
    None,
    /// With the resources it already knows, and those it may write.
    Compute(Object<dyn MTLComputeCommandEncoder>, HashSet<(usize, bool)>),
    Blit(Object<dyn MTLBlitCommandEncoder>),
}

/// Turns commands into those of a command buffer.
struct Encoder<'a> {
    context: &'a Context,
    buffer: &'a ProtocolObject<dyn MTLCommandBuffer>,
    current: Current,
}

impl Encoder<'_> {
    /// Bytes Metal copies into the command buffer itself.
    const INLINE: usize = 4096;
    /// Bytes one dispatch fills at most.
    const FILLED: u64 = 1 << 32;

    fn end(&mut self) {
        match std::mem::replace(&mut self.current, Current::None) {
            Current::None => {}
            Current::Compute(encoder, _) => encoder.endEncoding(),
            Current::Blit(encoder) => encoder.endEncoding(),
        }
    }

    fn blit(&mut self) -> Result<Object<dyn MTLBlitCommandEncoder>> {
        if let Current::Blit(encoder) = &self.current {
            return Ok(encoder.clone());
        }
        self.end();
        let encoder = self.buffer.blitCommandEncoder().ok_or_else(|| Context::failed("no encoder could be made"))?;
        self.current = Current::Blit(encoder.clone());
        Ok(encoder)
    }

    fn compute(&mut self) -> Result<Object<dyn MTLComputeCommandEncoder>> {
        if let Current::Compute(encoder, _) = &self.current {
            return Ok(encoder.clone());
        }
        self.end();
        let encoder = self.buffer.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent);
        let encoder = encoder.ok_or_else(|| Context::failed("no encoder could be made"))?;
        // SAFETY: the indices are the ones kernels use, and nothing else does.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&*self.context.textures.buffer), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(&*self.context.samplers.buffer), 0, 2);
        }
        self.current = Current::Compute(encoder.clone(), HashSet::new());
        Ok(encoder)
    }

    fn memory(memory: &Arc<dyn Allocation>) -> Result<&ProtocolObject<dyn MTLBuffer>> {
        let memory = memory.as_any().downcast_ref::<MetalAllocation>();
        memory.map(|m| &*m.buffer).ok_or_else(|| Context::failed("memory of another backend"))
    }

    fn texture(texture: &TextureMemory) -> Result<&ProtocolObject<dyn MTLTexture>> {
        let object = match &texture.storage {
            TextureStorage::Object(object) => object.as_any().downcast_ref::<MetalTexture>(),
            TextureStorage::Memory { .. } => None,
        };
        object.map(|t| &*t.texture).ok_or_else(|| Context::failed("a texture of another backend"))
    }

    /// The Metal object behind a resource; samplers need no mention.
    fn resource(resource: &Resource) -> Result<Option<&ProtocolObject<dyn MTLResource>>> {
        match resource {
            Resource::Memory { memory, .. } => Ok(Some(Self::memory(memory)?.as_ref())),
            Resource::Texture(texture) => Ok(Some(Self::texture(texture)?.as_ref())),
            Resource::Sampler(sampler) => match sampler {
                SamplerStorage::Memory(memory) => Ok(Some(Self::memory(memory)?.as_ref())),
                SamplerStorage::Object(_) => Ok(None),
            },
        }
    }

    fn usage(access: Access) -> MTLResourceUsage {
        match access {
            Access::Read => MTLResourceUsage::Read,
            Access::ReadWrite => MTLResourceUsage::Read | MTLResourceUsage::Write,
        }
    }

    const fn size([width, height, depth]: [u32; 3]) -> MTLSize {
        MTLSize { width: width as usize, height: height as usize, depth: depth as usize }
    }

    /// Gives arguments to a stage: by `inline`, which copies the bytes into the
    /// commands, or by `buffer` if they are too many for that.
    fn give_arguments(
        &self,
        bytes: &[u8],
        inline: impl FnOnce(NonNull<c_void>, usize),
        buffer: impl FnOnce(&ProtocolObject<dyn MTLBuffer>),
    ) -> Result<()> {
        let pointer = NonNull::from(bytes).cast::<c_void>();
        if bytes.len() <= Self::INLINE {
            inline(pointer, bytes.len());
            return Ok(());
        }
        // SAFETY: Metal copies `bytes.len()` bytes from there.
        let memory = unsafe {
            self.context.device.newBufferWithBytes_length_options(
                pointer,
                bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
        };
        buffer(&*memory.ok_or(Error::OutOfMemory { bytes: bytes.len() as u64 })?);
        Ok(())
    }

    fn encode(&mut self, command: &Command) -> Result<()> {
        match command {
            // Within a blit or render encoder Metal keeps the order itself.
            Command::Barrier => {
                if let Current::Compute(encoder, _) = &self.current {
                    encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers | MTLBarrierScope::Textures);
                }
                Ok(())
            }
            Command::Dispatch { program, arguments, workgroup, groups, resources, .. } => {
                let Some(MetalProgram::Compute(pipeline)) = program.as_any().downcast_ref::<MetalProgram>() else {
                    return Err(Context::failed("not a compute program of this backend"));
                };
                self.dispatch(pipeline, arguments, *workgroup, groups, resources)
            }
            Command::Copy { from, to, size } => {
                let encoder = self.blit()?;
                // SAFETY: the frontend checked both ranges.
                unsafe {
                    encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        Self::memory(&from.0)?,
                        from.1 as usize,
                        Self::memory(&to.0)?,
                        to.1 as usize,
                        *size as usize,
                    );
                }
                Ok(())
            }
            Command::Fill { memory, offset, size, value } => self.fill(memory, *offset, *size, *value),
            Command::CopyToTexture { from, texture, region } => {
                let encoder = self.blit()?;
                let descriptor = &texture.descriptor;
                Self::slices(descriptor, region, |slice, offset, row, image, size, origin| {
                    // SAFETY: the frontend checked the size of the buffer.
                    unsafe {
                        encoder.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                            Self::memory(&from.0)?,
                            from.1 as usize + offset,
                            row,
                            image,
                            size,
                            Self::texture(texture)?,
                            slice,
                            region.level as usize,
                            origin,
                        );
                    }
                    Ok(())
                })
            }
            Command::CopyFromTexture { texture, region, to } => {
                let encoder = self.blit()?;
                let descriptor = &texture.descriptor;
                Self::slices(descriptor, region, |slice, offset, row, image, size, origin| {
                    // SAFETY: the frontend checked the size of the buffer.
                    unsafe {
                        encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                            Self::texture(texture)?,
                            slice,
                            region.level as usize,
                            origin,
                            size,
                            Self::memory(&to.0)?,
                            to.1 as usize + offset,
                            row,
                            image,
                        );
                    }
                    Ok(())
                })
            }
            Command::Render(pass) => self.render(pass),
        }
    }

    /// Calls `copy` for each slice of a region, with the slice, its offset in
    /// packed memory, the bytes of a row and of an image, its extent, and where
    /// it starts.
    fn slices(
        texture: &TextureDescriptor,
        region: &TextureRegion,
        mut copy: impl FnMut(usize, usize, usize, usize, MTLSize, MTLOrigin) -> Result<()>,
    ) -> Result<()> {
        let [width, height, depth] = region.size;
        let [x, y, z] = region.origin.map(|place| place as usize);
        let row = width as usize * texture.format.size() as usize;
        let image = row * height as usize;
        if texture.kind == TextureKind::D3 {
            return copy(0, 0, row, image, Self::size(region.size), MTLOrigin { x, y, z });
        }
        for slice in 0..depth as usize {
            copy(z + slice, slice * image, row, image, Self::size([width, height, 1]), MTLOrigin { x, y, z: 0 })?;
        }
        Ok(())
    }

    fn dispatch(
        &mut self,
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        arguments: &[u8],
        workgroup: [u32; 3],
        groups: &GroupCount,
        resources: &[(Resource, Access)],
    ) -> Result<()> {
        let encoder = self.compute()?;
        encoder.setComputePipelineState(pipeline);
        // SAFETY: Metal copies the bytes; the index is the one kernels use.
        unsafe {
            self.give_arguments(
                arguments,
                |bytes, length| encoder.setBytes_length_atIndex(bytes, length, 0),
                |buffer| encoder.setBuffer_offset_atIndex(Some(buffer), 0, 0),
            )?;
        }
        if let Current::Compute(_, known) = &mut self.current {
            for (resource, access) in resources {
                let Some(resource) = Self::resource(resource)? else { continue };
                let key = std::ptr::from_ref(resource).cast::<()>() as usize;
                if known.insert((key, *access == Access::ReadWrite)) {
                    encoder.useResource_usage(resource, Self::usage(*access));
                }
            }
        }
        match groups {
            GroupCount::Direct(groups) => {
                encoder.dispatchThreadgroups_threadsPerThreadgroup(Self::size(*groups), Self::size(workgroup));
            }
            // SAFETY: the frontend checked that three numbers fit.
            GroupCount::Indirect(memory, offset) => unsafe {
                encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    Self::memory(memory)?,
                    *offset as usize,
                    Self::size(workgroup),
                );
            },
        }
        Ok(())
    }

    fn fill(&mut self, memory: &Arc<dyn Allocation>, offset: u64, size: u64, value: u32) -> Result<()> {
        let buffer = Self::memory(memory)?;
        let byte = value as u8;
        if value == u32::from_ne_bytes([byte; 4]) {
            self.blit()?.fillBuffer_range_value(buffer, NSRange::new(offset as usize, size as usize), byte);
            return Ok(());
        }
        let pipeline = self.context.fill()?;
        let encoder = self.compute()?;
        encoder.setComputePipelineState(pipeline);
        // SAFETY: the value is copied.
        unsafe { encoder.setBytes_length_atIndex(NonNull::from(&value).cast(), 4, 3) };
        // The shader counts with 32 bits.
        for start in (0..size.div_ceil(Self::FILLED)).map(|part| part * Self::FILLED) {
            // SAFETY: the range was checked by the frontend.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), (offset + start) as usize, 0) };
            let words = (size - start).min(Self::FILLED) / 4;
            let threads = MTLSize { width: words as usize, height: 1, depth: 1 };
            encoder.dispatchThreads_threadsPerThreadgroup(threads, Self::size([256, 1, 1]));
        }
        Ok(())
    }

    fn render(&mut self, pass: &RenderPass) -> Result<()> {
        self.end();
        let descriptor = MTLRenderPassDescriptor::new();
        for (index, color) in pass.colors.iter().enumerate() {
            // SAFETY: a pass has at most four colours.
            let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(index) };
            attachment.setTexture(Some(Self::texture(&color.texture)?));
            attachment.setLevel(color.level as usize);
            attachment.setSlice(color.layer as usize);
            match color.load {
                Load::Clear([red, green, blue, alpha]) => {
                    let [red, green, blue, alpha] = [red, green, blue, alpha].map(f64::from);
                    attachment.setLoadAction(MTLLoadAction::Clear);
                    attachment.setClearColor(MTLClearColor { red, green, blue, alpha });
                }
                Load::Keep => attachment.setLoadAction(MTLLoadAction::Load),
            }
            match &color.resolve {
                Some(texture) => {
                    attachment.setResolveTexture(Some(Self::texture(texture)?));
                    attachment.setStoreAction(MTLStoreAction::StoreAndMultisampleResolve);
                }
                None => attachment.setStoreAction(MTLStoreAction::Store),
            }
        }
        if let Some((texture, load)) = &pass.depth {
            let attachment = descriptor.depthAttachment();
            attachment.setTexture(Some(Self::texture(texture)?));
            attachment.setStoreAction(MTLStoreAction::Store);
            match load {
                Load::Clear(depth) => {
                    attachment.setLoadAction(MTLLoadAction::Clear);
                    attachment.setClearDepth(*depth as f64);
                }
                Load::Keep => attachment.setLoadAction(MTLLoadAction::Load),
            }
        }
        let encoder = self.buffer.renderCommandEncoderWithDescriptor(&descriptor);
        let encoder = encoder.ok_or_else(|| Context::failed("no encoder could be made"))?;
        let result = self.draws(&encoder, pass);
        encoder.endEncoding();
        result
    }

    fn draws(&self, encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>, pass: &RenderPass) -> Result<()> {
        let stages = MTLRenderStages::Vertex | MTLRenderStages::Fragment;
        let targets = pass.colors.iter().flat_map(|c| std::iter::once(&c.texture).chain(&c.resolve));
        let targets: Vec<_> = targets.chain(pass.depth.as_ref().map(|(texture, _)| texture)).collect();
        for (resource, access) in &pass.resources {
            if matches!(resource, Resource::Texture(texture) if targets.iter().any(|t| t.is(texture))) {
                continue;
            }
            if let Some(resource) = Self::resource(resource)? {
                encoder.useResource_usage_stages(resource, Self::usage(*access), stages);
            }
        }
        for (index, table) in [(1, &self.context.textures), (2, &self.context.samplers)] {
            // SAFETY: the indices are the ones shaders use.
            unsafe {
                encoder.setVertexBuffer_offset_atIndex(Some(&*table.buffer), 0, index);
                encoder.setFragmentBuffer_offset_atIndex(Some(&*table.buffer), 0, index);
            }
        }
        let (mut last, mut area) = (None, None);
        for draw in &pass.draws {
            let Some(MetalProgram::Render { pipeline, depth, state }) =
                draw.program.as_any().downcast_ref::<MetalProgram>()
            else {
                return Err(Context::failed("not a render program of this backend"));
            };
            // What stays the same is not said again: that takes as long as the
            // draw itself.
            if !last.replace(&draw.program).is_some_and(|last| Arc::ptr_eq(last, &draw.program)) {
                encoder.setRenderPipelineState(pipeline);
                encoder.setDepthStencilState(Some(depth));
                encoder.setFrontFacingWinding(MTLWinding::CounterClockwise);
                encoder.setCullMode(match state.draw.cull {
                    Cull::None => MTLCullMode::None,
                    Cull::Clockwise => MTLCullMode::Back,
                    Cull::CounterClockwise => MTLCullMode::Front,
                });
            }
            if area.replace(draw.scissor) != Some(draw.scissor) {
                let [x, y, width, height] = draw.scissor.map(|v| v as usize);
                encoder.setScissorRect(MTLScissorRect { x, y, width, height });
            }
            // SAFETY: Metal copies the arguments; the index is the one
            // shaders use.
            unsafe {
                self.give_arguments(
                    &draw.vertex_arguments,
                    |bytes, length| encoder.setVertexBytes_length_atIndex(bytes, length, 0),
                    |buffer| encoder.setVertexBuffer_offset_atIndex(Some(buffer), 0, 0),
                )?;
                self.give_arguments(
                    &draw.fragment_arguments,
                    |bytes, length| encoder.setFragmentBytes_length_atIndex(bytes, length, 0),
                    |buffer| encoder.setFragmentBuffer_offset_atIndex(Some(buffer), 0, 0),
                )?;
            }
            let topology = match state.draw.topology {
                Topology::Triangles => MTLPrimitiveType::Triangle,
                Topology::TriangleStrip => MTLPrimitiveType::TriangleStrip,
            };
            let instances = draw.instances.len();
            // SAFETY: vertices are fetched by the shader, which checks its
            // indices; the index buffer has `count` numbers.
            unsafe {
                match &draw.vertices {
                    Vertices::Range(range) => {
                        encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                            topology,
                            range.start as usize,
                            range.len(),
                            instances,
                            draw.instances.start as usize,
                        );
                    }
                    Vertices::Indexed { memory, offset, count } => {
                        encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                            topology,
                            *count as usize,
                            MTLIndexType::UInt32,
                            Self::memory(memory)?,
                            *offset as usize,
                            instances,
                            0,
                            draw.instances.start as usize,
                        );
                    }
                    Vertices::Indirect { memory, offset, draws } => {
                        let memory = Self::memory(memory)?;
                        for number in 0..*draws as usize {
                            encoder.drawPrimitives_indirectBuffer_indirectBufferOffset(
                                topology,
                                memory,
                                *offset as usize + number * size_of::<DrawArguments>(),
                            );
                        }
                    }
                    Vertices::IndexedIndirect { indices, memory, offset, draws } => {
                        let (memory, numbers) = (Self::memory(memory)?, Self::memory(&indices.0)?);
                        for number in 0..*draws as usize {
                            encoder.drawIndexedPrimitives_indexType_indexBuffer_indexBufferOffset_indirectBuffer_indirectBufferOffset(
                                topology,
                                MTLIndexType::UInt32,
                                numbers,
                                indices.1 as usize,
                                memory,
                                *offset as usize + number * size_of::<IndexedDrawArguments>(),
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
