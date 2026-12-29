#![doc = include_str!("../README.md")]
// Clippy reports initializers that are `const` already on targets without native thread
// locals: https://github.com/rust-lang/rust-clippy/issues/17566
#![cfg_attr(any(target_os = "android", target_os = "solaris"), allow(clippy::missing_const_for_thread_local))]
// What docs/stability.md calls stable is documented without a gap.
#![warn(missing_docs, missing_debug_implementations)]

// The macros name the crate; inside of it the name has to exist too.
extern crate self as mibri;

pub mod algorithm;
#[allow(missing_docs, missing_debug_implementations)]
pub mod backend;
mod buffer;
mod commands;
#[allow(missing_docs, missing_debug_implementations)]
pub mod compile;
mod device;
#[cfg(doctest)]
mod documentation;
mod error;
mod invocation;
#[allow(missing_docs, missing_debug_implementations)]
pub mod ir;
pub mod kernel;
pub mod precompile;
pub mod render;
#[doc(hidden)]
pub mod support;
#[cfg(feature = "surface")]
mod surface;
mod system;
mod texture;

pub use buffer::{Buffer, MemoryLocation};
pub use bytemuck;
pub use commands::{Commands, Dispatch, Fence, Plan};
pub use device::{
    BackendKind, Device, DeviceInfo, DeviceKind, DeviceOptions, DeviceQueue, Engine, Engines, FileCache, QueueKind,
};
pub use error::{Error, Result};
pub use half;
pub use invocation::{Invocation, WorkgroupSize};
pub use ir::{Access, Stage};
pub use mibri_macros::{KernelType, fragment, function, kernel, vertex};
pub use precompile::{Precompiled, Precompiler, Profile};
#[cfg(feature = "surface")]
pub use surface::{Frame, Surface};
pub use system::MemoryStatus;
pub use texture::{
    AddressMode, Filter, Sampler, SamplerDescriptor, Texture, TextureArea, TextureDescriptor, TextureFormat,
    TextureKind, TextureRegion, TextureUsage,
};

/// Everything a program that writes and runs kernels needs.
pub mod prelude {
    pub use crate::kernel::*;
    pub use crate::render::{
        Blend, BlendFactor, ColorTarget, Cull, DepthCompare, DepthTest, DrawArguments, DrawState, IndexedDrawArguments,
        Load, Pass, Store, Targets, Topology,
    };
    pub use crate::{
        BackendKind, Buffer, Commands, Device, Dispatch, Invocation, KernelType, Plan, SamplerDescriptor, Texture,
        TextureDescriptor, TextureFormat, TextureRegion, fragment, function, half::f16, kernel, vertex,
    };
}
