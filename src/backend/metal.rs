//! Metal, on the GPUs of Apple's systems.

mod context;
mod encoder;
mod memory;
mod program;
mod queue;
#[cfg(feature = "surface")]
mod surface;
mod table;
mod texture;

#[cfg(feature = "surface")]
use super::SurfaceObject;
use super::{Allocation, Backend, PipelineState, Program, QueueObject, SamplerObject, Supply, TextureObject};
use crate::buffer::MemoryLocation;
use crate::device::{BackendKind, DeviceInfo, DeviceKind, DeviceOptions, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use crate::precompile::Profile;
use crate::system::MemoryStatus;
use crate::texture::{SamplerDescriptor, TextureDescriptor};
use context::Context;
use memory::MetalAllocation;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2::sel;
use objc2_foundation::{NSObjectProtocol, NSOperatingSystemVersion, NSProcessInfo};
use objc2_metal::*;
use program::MetalProgram;
use queue::MetalQueue;
use std::any::Any;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};
use table::Table;
use texture::{MetalSampler, MetalTexture};

/// An object of Metal's that has this interface.
type Object<T> = Retained<ProtocolObject<T>>;

pub struct MetalBackend {
    context: Arc<Context>,
    info: DeviceInfo,
    target: Target,
}

impl MetalBackend {
    /// The most textures and samplers that can exist at a time.
    const TEXTURES: u32 = 1 << 18;
    const SAMPLERS: u32 = 2048;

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
                transfer_kernels: OnceLock::new(),
                listener: MTLSharedEventListener::new(),
                supply: Supply::new(format, options),
                device,
            };
            Ok(Arc::new(Self { context: Arc::new(context), info, target }))
        })
    }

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
        let size = device.maxThreadsPerThreadgroup();
        DeviceInfo {
            backend: BackendKind::Metal,
            index,
            name: device.name().to_string(),
            // (All GPUs of the families that are supported share the memory of the host.)
            kind: DeviceKind::Integrated,
            memory: device.recommendedMaxWorkingSetSize(),
            unified_memory: true,
            subgroup_size: Profile::METAL_LANES,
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
        if size > self.info.max_allocation {
            return Err(Error::OutOfMemory { bytes: size });
        }
        Ok(Arc::new(MetalAllocation::new(&self.context, size, location)?))
    }

    unsafe fn import(&self, pointer: NonNull<u8>, size: u64) -> Result<Arc<dyn Allocation>> {
        if size > self.info.max_allocation {
            return Err(Error::OutOfMemory { bytes: size });
        }
        // SAFETY: passed on to the caller.
        Ok(Arc::new(unsafe { MetalAllocation::import(&self.context, pointer, size) }?))
    }

    fn memory(&self) -> Result<MemoryStatus> {
        let device = &self.context.device;
        let total = device.recommendedMaxWorkingSetSize();
        // Metal tells what this program holds. What others hold is seen in the memory of the
        // host, which is the same.
        let own = total.saturating_sub(device.currentAllocatedSize() as u64);
        let host = MemoryStatus::of_host().map_or(own, |host| host.available);
        Ok(MemoryStatus { total, available: host.min(own) })
    }

    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>> {
        Ok(Arc::new(MetalProgram::compute(&self.context, kernel)?))
    }

    fn queue(&self, _kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        Ok(Arc::new(MetalQueue::new(&self.context)?))
    }

    fn texture(&self, texture: &TextureDescriptor) -> Result<Arc<dyn TextureObject>> {
        Ok(Arc::new(MetalTexture::new(&self.context, texture)?))
    }

    fn sampler(&self, sampler: &SamplerDescriptor) -> Result<Arc<dyn SamplerObject>> {
        Ok(Arc::new(MetalSampler::new(&self.context, sampler)?))
    }

    fn pipeline(&self, vertex: &Kernel, fragment: &Kernel, state: &PipelineState) -> Result<Arc<dyn Program>> {
        Ok(Arc::new(MetalProgram::render(&self.context, vertex, fragment, state)?))
    }

    #[cfg(feature = "surface")]
    unsafe fn surface(
        &self,
        _display: raw_window_handle::RawDisplayHandle,
        window: raw_window_handle::RawWindowHandle,
    ) -> Result<Box<dyn SurfaceObject>> {
        // SAFETY: passed on to the caller.
        Ok(Box::new(unsafe { surface::MetalSurface::new(&self.context.device, window) }?))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
