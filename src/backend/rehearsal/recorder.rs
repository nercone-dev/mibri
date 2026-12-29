//! A device whose kernels are seen by someone else, too.

#[cfg(feature = "surface")]
use crate::backend::SurfaceObject;
use crate::backend::{Allocation, Backend, PipelineState, Program, QueueObject, SamplerObject, TextureObject};
use crate::buffer::MemoryLocation;
use crate::device::{DeviceInfo, QueueKind};
use crate::error::Result;
use crate::ir::{Kernel, Target};
use crate::precompile::Profile;
use crate::system::MemoryStatus;
use crate::texture::{SamplerDescriptor, TextureDescriptor};
use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;

/// Passes everything on to another backend, and shows every kernel and shader
/// that is to be compiled to `seen` first.
pub struct RecordingBackend<F: Fn(&Kernel) + Send + Sync + 'static> {
    backend: Arc<dyn Backend>,
    seen: F,
}

impl<F: Fn(&Kernel) + Send + Sync + 'static> RecordingBackend<F> {
    pub fn new(backend: Arc<dyn Backend>, seen: F) -> Self {
        Self { backend, seen }
    }
}

impl<F: Fn(&Kernel) + Send + Sync + 'static> Backend for RecordingBackend<F> {
    fn info(&self) -> &DeviceInfo {
        self.backend.info()
    }

    fn target(&self) -> &Target {
        self.backend.target()
    }

    fn profile(&self) -> Option<Profile> {
        self.backend.profile()
    }

    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>> {
        self.backend.allocate(size, location)
    }

    unsafe fn import(&self, pointer: NonNull<u8>, size: u64) -> Result<Arc<dyn Allocation>> {
        // SAFETY: passed on to the caller.
        unsafe { self.backend.import(pointer, size) }
    }

    fn memory(&self) -> Result<MemoryStatus> {
        self.backend.memory()
    }

    fn settle(&self) {
        self.backend.settle();
    }

    fn make_room(&self) {
        self.backend.make_room();
    }

    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>> {
        (self.seen)(kernel);
        self.backend.compile(kernel)
    }

    fn is_recorded(&self) -> bool {
        true
    }

    fn queue(&self, kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        self.backend.queue(kind)
    }

    fn texture(&self, descriptor: &TextureDescriptor) -> Result<Arc<dyn TextureObject>> {
        self.backend.texture(descriptor)
    }

    fn sampler(&self, descriptor: &SamplerDescriptor) -> Result<Arc<dyn SamplerObject>> {
        self.backend.sampler(descriptor)
    }

    fn pipeline(&self, vertex: &Kernel, fragment: &Kernel, state: &PipelineState) -> Result<Arc<dyn Program>> {
        (self.seen)(vertex);
        (self.seen)(fragment);
        self.backend.pipeline(vertex, fragment, state)
    }

    #[cfg(feature = "surface")]
    unsafe fn surface(
        &self,
        display: raw_window_handle::RawDisplayHandle,
        window: raw_window_handle::RawWindowHandle,
    ) -> Result<Box<dyn SurfaceObject>> {
        // SAFETY: passed on to the caller.
        unsafe { self.backend.surface(display, window) }
    }

    fn as_any(&self) -> &dyn Any {
        self.backend.as_any()
    }
}
