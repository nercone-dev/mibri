#![doc = include_str!("../README.md")]
// Clippy reports initializers that are `const` already on targets without native thread
// locals: https://github.com/rust-lang/rust-clippy/issues/17566
#![cfg_attr(target_os = "android", allow(clippy::missing_const_for_thread_local))]

// The macros name the crate; inside of it the name has to exist too.
extern crate self as mibri;

pub mod algorithm;
pub mod backend;
mod buffer;
mod cache;
mod commands;
pub mod compile;
mod device;
mod error;
pub mod ir;
pub mod kernel;
mod memory;
mod program;
mod raster;
pub mod render;
#[cfg(feature = "surface")]
mod surface;
mod texels;
mod texture;

pub use buffer::{Buffer, MemoryLocation};
pub use bytemuck;
pub use cache::FileCache;
pub use commands::{Commands, Dispatch, Fence};
pub use device::{BackendKind, Device, DeviceInfo, DeviceKind, DeviceOptions, DeviceQueue, QueueKind};
pub use error::{Error, Result};
pub use half;
pub use ir::Access;
pub use memory::MemoryStatus;
pub use mibri_macros::{KernelType, fragment, function, kernel, vertex};
pub use program::{Invocation, ProgramKey, WorkgroupSize};
#[cfg(feature = "surface")]
pub use surface::{Frame, Surface};
pub use texture::{
    AddressMode, Filter, Sampler, SamplerDescriptor, SamplerStorage, Texture, TextureDescriptor, TextureFormat,
    TextureKind, TextureMemory, TextureStorage, TextureUsage,
};

/// Everything a program that writes and runs kernels needs.
pub mod prelude {
    pub use crate::kernel::*;
    pub use crate::render::{Blend, ColorTarget, Cull, DepthCompare, DepthTest, DrawState, Load, Targets, Topology};
    pub use crate::{
        BackendKind, Buffer, Commands, Device, Dispatch, Invocation, KernelType, SamplerDescriptor, Texture,
        TextureDescriptor, TextureFormat, fragment, function, half::f16, kernel, vertex,
    };
}

/// Compiles and runs the examples of the user documentation.
#[cfg(doctest)]
mod documentation {
    #[doc = include_str!("../docs/kernels.md")]
    pub struct Kernels;
    #[doc = include_str!("../docs/devices.md")]
    pub struct Devices;
    #[doc = include_str!("../docs/rendering.md")]
    pub struct Rendering;
    #[doc = include_str!("../docs/algorithms.md")]
    pub struct Algorithms;
    #[doc = include_str!("../docs/performance.md")]
    pub struct Performance;

    /// An unrolled loop has nothing to leave.
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(out: &mut [u32]) {
    ///     for j in 0..4 {
    ///         #[unroll]
    ///         for k in 0..4u32 {
    ///             if j == k { break; }
    ///         }
    ///     }
    /// }
    /// ```
    ///
    /// A closure cannot end the kernel around it.
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(out: &mut [u32]) {
    ///     let f = |i: Expr<u32>| { return; };
    ///     f(Global::id().x);
    /// }
    /// ```
    ///
    /// Attributes that would be lost are refused.
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(out: &mut [u32]) {
    ///     #[inline]
    ///     let i = Global::id().x;
    ///     out[i] = 1;
    /// }
    /// ```
    ///
    /// Unsafe functions stay unsafe.
    /// ```compile_fail,E0133
    /// use mibri::prelude::*;
    /// #[function]
    /// unsafe fn dangerous(i: u32) -> u32 { i }
    /// #[kernel]
    /// fn wrong(out: &mut [u32]) {
    ///     let i = Global::id().x;
    ///     out[i] = dangerous(i);
    /// }
    /// ```
    ///
    /// Devices need aligned fields.
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[derive(Clone, Copy, KernelType)]
    /// #[repr(C, packed)]
    /// struct Wrong { a: u8, b: u32 }
    /// ```
    ///
    /// Handles in memory may lead nowhere, so opening them is unsafe.
    /// ```compile_fail,E0133
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(handles: &[Handle<Texture2D>], out: &mut [u32]) {
    ///     out[0] = handles[0].open().levels();
    /// }
    /// ```
    pub struct Refused;
}
