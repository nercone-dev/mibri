//! Libraries and pipelines.

use super::super::Program;
use super::Object;
use super::memory::Table;
use crate::compile::c::CWriter;
use crate::device::BackendKind;
use crate::engine::{DriverCode, Supply};
use crate::error::{Error, Result};
use crate::ir::Kernel;
use crate::render::PipelineState;
use dispatch2::DispatchData;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::*;
use std::any::Any;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::sync::OnceLock;

pub(super) enum MetalProgram {
    Compute(Pooled<Object<dyn MTLComputePipelineState>>),
    Render {
        pipeline: Pooled<Object<dyn MTLRenderPipelineState>>,
        depth: Pooled<Object<dyn MTLDepthStencilState>>,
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

/// Kernels that commands other than dispatches are made of.
pub(super) struct Tools {
    /// Fills memory with words; Metal itself fills with bytes.
    pub(super) fill: Object<dyn MTLComputePipelineState>,
    /// Copies words.
    pub(super) copy: Object<dyn MTLComputePipelineState>,
    pub(super) copy_bytes: Object<dyn MTLComputePipelineState>,
}

/// An object that is dropped with a pool of its own. Some of Metal's leave others to the
/// pool of the thread when they go, and a thread of the program may have none: these would
/// stay, and with them the device, until the thread ends.
pub(super) struct Pooled<T>(ManuallyDrop<T>);

impl<T> Pooled<T> {
    pub(super) fn new(object: T) -> Self {
        Self(ManuallyDrop::new(object))
    }
}

impl<T> Deref for Pooled<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> Drop for Pooled<T> {
    fn drop(&mut self) {
        // SAFETY: nobody uses it after this.
        autoreleasepool(|_| unsafe { ManuallyDrop::drop(&mut self.0) });
    }
}

/// What the parts of the backend share.
pub(super) struct Context {
    pub(super) device: Pooled<Object<dyn MTLDevice>>,
    pub(super) textures: Table,
    pub(super) samplers: Table,
    pub(super) tools: OnceLock<Tools>,
    /// Hears when queues are done with what others wait for.
    pub(super) listener: Retained<MTLSharedEventListener>,
    pub(super) supply: Supply,
}

// SAFETY: devices and pipeline states can be used from any thread.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

impl Context {
    /// The language of kernels, and of those with tensors.
    const VERSION: MTLLanguageVersion = MTLLanguageVersion::Version3_2;
    const TENSOR_VERSION: MTLLanguageVersion = MTLLanguageVersion::Version4_0;
    /// What a compiled library starts with.
    const LIBRARY: &[u8] = b"MTLB";

    const TOOLS: &'static str = "#include <metal_stdlib>
kernel void mibri_fill(device uint* to [[buffer(0)]], constant uint& value [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) { to[i] = value; }
kernel void mibri_copy(device uint* to [[buffer(0)]], const device uint* from [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) { to[i] = from[i]; }
kernel void mibri_copy_bytes(device uchar* to [[buffer(0)]], const device uchar* from [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) { to[i] = from[i]; }";

    pub(super) fn message(error: &NSError) -> String {
        error.localizedDescription().to_string()
    }

    fn failure(name: &str, error: &NSError) -> Error {
        Error::Compile { backend: BackendKind::Metal, kernel: name.to_owned(), message: Self::message(error) }
    }

    fn library(&self, name: &str, source: &str, version: MTLLanguageVersion) -> Result<Object<dyn MTLLibrary>> {
        let options = MTLCompileOptions::new();
        // Kernels say themselves what may be contracted or reordered.
        options.setMathMode(MTLMathMode::Safe);
        options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        // Equal positions of two pipelines give equal depths.
        options.setPreserveInvariance(true);
        options.setLanguageVersion(version);
        let library = self.device.newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options));
        library.map_err(|error| Self::failure(name, &error))
    }

    /// The library of a kernel or shader: as it was compiled with the program, or
    /// made of source.
    pub(super) fn library_of(&self, kernel: &Kernel) -> Result<Object<dyn MTLLibrary>> {
        let mut code = self.supply.code(kernel)?;
        if code.bytes().starts_with(Self::LIBRARY) {
            let data = DispatchData::from_bytes(code.bytes());
            match self.device.newLibraryWithData_error(&data) {
                Ok(library) => return Ok(library),
                // It was made for a newer system. The source suits all of them.
                Err(_) if self.supply.engines().jit => code = DriverCode::Source(self.supply.source(kernel)?),
                Err(error) => return Err(Self::failure(&kernel.name, &error)),
            }
        }
        let version = if CWriter::has_tensors(kernel) { Self::TENSOR_VERSION } else { Self::VERSION };
        self.library(&kernel.name, &String::from_utf8_lossy(code.bytes()), version)
    }

    pub(super) fn function(library: &ProtocolObject<dyn MTLLibrary>, name: &str) -> Result<Object<dyn MTLFunction>> {
        library.newFunctionWithName(&NSString::from_str(name)).ok_or_else(|| Error::Compile {
            backend: BackendKind::Metal,
            kernel: name.to_owned(),
            message: "the function is missing from its library".to_owned(),
        })
    }

    pub(super) fn compute(
        &self,
        name: &str,
        library: &ProtocolObject<dyn MTLLibrary>,
        entry: &str,
    ) -> Result<Object<dyn MTLComputePipelineState>> {
        let function = Self::function(library, entry)?;
        let pipeline = self.device.newComputePipelineStateWithFunction_error(&function);
        pipeline.map_err(|error| Self::failure(name, &error))
    }

    pub(super) fn tools(&self) -> Result<&Tools> {
        if let Some(tools) = self.tools.get() {
            return Ok(tools);
        }
        // A failure is not kept: there may be room for it the next time.
        let library = self.library("tools", Self::TOOLS, Self::VERSION)?;
        let make = |entry: &str| self.compute(entry, &library, entry);
        let [fill, copy, copy_bytes] = [make("mibri_fill")?, make("mibri_copy")?, make("mibri_copy_bytes")?];
        let tools = Tools { fill, copy, copy_bytes };
        Ok(self.tools.get_or_init(|| tools))
    }

    pub(super) fn failed(message: impl Into<String>) -> Error {
        Error::Driver { backend: BackendKind::Metal, message: message.into() }
    }
}
