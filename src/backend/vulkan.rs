//! Vulkan 1.3, or 1.2 with some extensions, on GPUs of every vendor.
//!
//! | | |
//! |---|---|
//! | `context` | The device: what it can do, how it is opened, and what all parts share |
//! | `allocator`, `memory` | Memory of the driver, divided, and the buffers in it |
//! | `texture`, `program` | Textures, samplers and pipelines |
//! | `queue`, `timeline` | Submissions, and how far they have come |
//! | `encoder` | Turns commands into those of a command buffer |
//! | `surface` | The images of a window |
//!
//! Kernels get buffers as addresses, and textures and samplers as numbers in the one descriptor set of the device. So all that
//! changes from one dispatch to the next are the pipeline and the arguments.

mod allocator;
mod context;
mod encoder;
mod memory;
mod program;
mod queue;
#[cfg(feature = "surface")]
mod surface;
mod texture;
mod timeline;

use super::{Allocation, Backend, PipelineState, Program, QueueObject, SamplerObject, TextureObject};
use crate::buffer::MemoryLocation;
use crate::device::{DeviceInfo, DeviceOptions, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use crate::precompile::Profile;
use crate::system::MemoryStatus;
use crate::texture::{SamplerDescriptor, TextureDescriptor};
use context::{Abilities, Context, Instance};
use memory::VulkanAllocation;
use program::VulkanProgram;
use queue::VulkanQueue;
use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;
use texture::{VulkanSampler, VulkanTexture};

pub struct VulkanBackend {
    context: Arc<Context>,
    /// Gives textures their first layout and zeros.
    initializer: Arc<VulkanQueue>,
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
        let initializer = Arc::new(VulkanQueue::new(context.clone(), QueueKind::General, None)?);
        Ok(Arc::new(Self { context, initializer }))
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
        self.initializer.release_left();
    }

    fn make_room(&self) {
        self.settle();
        self.context.trim();
    }

    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>> {
        Ok(Arc::new(VulkanProgram::compute(&self.context, kernel)?))
    }

    fn queue(&self, kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        Ok(Arc::new(VulkanQueue::new(self.context.clone(), kind, Some(self.initializer.clone()))?))
    }

    fn texture(&self, texture: &TextureDescriptor) -> Result<Arc<dyn TextureObject>> {
        Ok(Arc::new(VulkanTexture::new(&self.context, &self.initializer, texture)?))
    }

    fn sampler(&self, sampler: &SamplerDescriptor) -> Result<Arc<dyn SamplerObject>> {
        Ok(Arc::new(VulkanSampler::new(&self.context, sampler)?))
    }

    fn pipeline(&self, vertex: &Kernel, fragment: &Kernel, state: &PipelineState) -> Result<Arc<dyn Program>> {
        Ok(Arc::new(VulkanProgram::render(&self.context, vertex, fragment, state)?))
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
