//! Translators: from a kernel ([`crate::ir::Kernel`]) to what a device runs.

#[cfg(any(feature = "metal", feature = "hip"))]
pub mod c;
pub mod interpreter;
#[cfg(feature = "jit")]
pub mod jit;
#[cfg(feature = "cuda")]
pub mod ptx;
pub mod rust;
#[cfg(feature = "vulkan")]
pub mod spirv;
#[cfg(feature = "webgpu")]
pub mod wgsl;

use crate::error::{Error, Result};
use crate::ir::{Fingerprint, Kernel};

/// What a kernel can be compiled to ahead of time.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum Format {
    /// A Rust function, for processors.
    Rust,
    /// Source in the Metal Shading Language.
    MSL,
    /// A SPIR-V module, for Vulkan.
    SPIRV,
    /// Assembly for NVIDIA's GPUs, which CUDA takes.
    PTX,
    /// C++ for AMD's GPUs, which HIP compiles.
    HIP,
    /// Source in the WebGPU Shading Language.
    WGSL,
}

impl Format {
    /// The name, which is a part of the fingerprint of a compiled kernel.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::MSL => "msl",
            Self::SPIRV => "spirv",
            Self::PTX => "ptx",
            Self::HIP => "hip",
            Self::WGSL => "wgsl",
        }
    }

    /// The name of machine code for one architecture of AMD's GPUs, such as `gfx1201`,
    /// which is a part of its fingerprint.
    pub fn machine(architecture: &str) -> String {
        format!("hip-{architecture}")
    }

    /// What a kernel in this format is found by.
    pub fn fingerprint(self, kernel: &Kernel) -> Fingerprint {
        Fingerprint::of(kernel, self.name())
    }

    /// The kernel in this format: text, or the words of SPIR-V, each with its lowest
    /// byte first. A Rust function gets the name `name`.
    ///
    /// The features of the build decide which formats it writes.
    pub fn write(self, kernel: &Kernel, name: &str) -> Result<Vec<u8>> {
        match self {
            Self::Rust => Ok(rust::Writer::write(kernel, name)?.into_bytes()),
            #[cfg(feature = "metal")]
            Self::MSL => Ok(c::Writer::msl(kernel)?.into_bytes()),
            #[cfg(feature = "vulkan")]
            Self::SPIRV => Ok(spirv::Writer::write(kernel)?.into_iter().flat_map(u32::to_le_bytes).collect()),
            #[cfg(feature = "cuda")]
            Self::PTX => Ok(ptx::Writer::write(kernel)?.into_bytes()),
            #[cfg(feature = "hip")]
            Self::HIP => Ok(c::Writer::hip(kernel)?.into_bytes()),
            #[cfg(feature = "webgpu")]
            Self::WGSL => Ok(wgsl::Writer::write(kernel)?.into_bytes()),
            #[allow(unreachable_patterns)]
            other => Err(Error::Unavailable(format!("this build writes no kernels as {}", other.name()))),
        }
    }
}

/// A kernel for processors as machine code: it runs the invocations from `start`
/// to below `end` along x, at `y` and `z`, with the block of arguments that
/// [`crate::ir::Kernel`] describes.
pub type RowFunction = unsafe extern "C" fn(arguments: *const u64, start: u32, end: u32, y: u32, z: u32);
