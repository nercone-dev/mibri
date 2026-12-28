#![doc = include_str!("../README.md")]
// Clippy reports initializers that are `const` already on targets without native thread
// locals: https://github.com/rust-lang/rust-clippy/issues/17566
#![cfg_attr(any(target_os = "android", target_os = "solaris"), allow(clippy::missing_const_for_thread_local))]
// What docs/stability.md calls stable is documented without a gap.
#![warn(missing_docs, missing_debug_implementations)]

// The macros name the crate; inside of it the name has to exist too.
extern crate self as mibri;

pub mod algorithm;
mod atomic;
#[allow(missing_docs, missing_debug_implementations)]
pub mod backend;
mod buffer;
mod cache;
mod commands;
#[allow(missing_docs, missing_debug_implementations)]
pub mod compile;
mod device;
pub mod engine;
mod error;
mod float;
#[allow(missing_docs, missing_debug_implementations)]
pub mod ir;
pub mod kernel;
#[cfg(any(
    all(any(feature = "cuda", feature = "hip"), any(target_os = "linux", windows), target_pointer_width = "64"),
    all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple"))))
))]
mod library;
mod memory;
pub mod precompile;
mod program;
mod raster;
/// Render passes and how they draw.
pub mod render;
#[cfg(feature = "surface")]
mod surface;
mod texels;
mod texture;

pub use buffer::{Buffer, MemoryLocation};
pub use bytemuck;
pub use cache::FileCache;
pub use commands::{Commands, Dispatch, Fence, Plan};
pub use device::{BackendKind, Device, DeviceInfo, DeviceKind, DeviceOptions, DeviceQueue, QueueKind};
pub use engine::{Engine, Engines};
pub use error::{Error, Result};
pub use half;
pub use ir::Access;
pub use memory::MemoryStatus;
pub use mibri_macros::{KernelType, fragment, function, kernel, vertex};
pub use precompile::{Precompiled, Precompiler, Profile};
pub use program::{Invocation, WorkgroupSize};
#[cfg(feature = "surface")]
pub use surface::{Frame, Surface};
pub use texture::{
    AddressMode, Filter, Sampler, SamplerDescriptor, Texture, TextureDescriptor, TextureFormat, TextureKind,
    TextureRegion, TextureUsage,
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
    #[doc = include_str!("../docs/precompiling.md")]
    pub struct Precompiling;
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
    ///
    /// Textures only come from the caller.
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(out: &mut [Float4]) {
    ///     let texture: Texture2D;
    ///     out[0] = texture.load(uint2(0, 0), 0);
    /// }
    /// # fn main() {
    /// #     let device = Device::new().unwrap();
    /// #     let _ = device.run(wrong(&device.buffer(1).unwrap()), 1);
    /// # }
    /// ```
    ///
    /// Nor on parts of an expression.
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(out: &mut [u32]) {
    ///     let i = Global::id().x;
    ///     out[i] = i.min(#[cfg(any())] 5);
    /// }
    /// ```
    ///
    /// What the branches of an `if` give goes to variables made for it only.
    /// ```compile_fail,E0308
    /// use mibri::kernel::Merge;
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(out: &mut [u32]) {
    ///     let place = Variable::base(&out.at(3u32));
    ///     Merge::store(Vector([1u32.constant(); 4]), &place);
    /// }
    /// ```
    ///
    /// Arrays are not copied, also as a part of something else.
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(out: &mut [u32]) {
    ///     let mut a = [0u32; 2];
    ///     let (b, c) = (a, 1u32);
    ///     out[0] = b[0] + c;
    /// }
    /// ```
    ///
    /// Arrays are not copied by a `let`, and closures do not copy variables.
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(out: &mut [u32]) {
    ///     let mut a = [0u32; 2];
    ///     let b = { a };
    ///     out[0] = b[0];
    /// }
    /// ```
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(texture: Texture2D, out: &mut [Float4]) {
    ///     let other = if Global::id().x == 0 { return; } else { texture };
    ///     out[0] = other.load(uint2(0, 0), 0);
    /// }
    /// # fn main() {
    /// #     let device = Device::new().unwrap();
    /// #     let texture = device.texture(TextureDescriptor::new(TextureFormat::RGBA8Unorm, 1, 1)).unwrap();
    /// #     let _ = device.run(wrong(&texture, &device.buffer(1).unwrap()), 1);
    /// # }
    /// ```
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(out: &mut [u32]) {
    ///     let mut y = 1u32;
    ///     let f = move |x: Expr<u32>| x + y;
    ///     y = 5;
    ///     out[0] = f(1u32.constant());
    /// }
    /// ```
    ///
    /// Places are made by Mibri only: one put together of others could reach
    /// beyond them.
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[derive(Clone, Copy, KernelType)]
    /// #[repr(C)]
    /// struct Pair { a: u32, b: u32 }
    /// #[kernel]
    /// fn wrong(out: &mut [u32]) {
    ///     let last = host!(out.at(out.len() - 1));
    ///     host!(PairPlace { a: last, b: last, __base: last.base() }.set(PairValue { a: last.get(), b: last.get() }));
    /// }
    /// ```
    ///
    /// A function with a result gives one wherever it is left.
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[function]
    /// fn wrong(c: bool) -> u32 {
    ///     if c { return; }
    ///     5
    /// }
    /// ```
    ///
    /// Literals that are too large for their type are not cut.
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(out: &mut [u32]) {
    ///     out[4_294_967_296] = 9;
    /// }
    /// ```
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(out: &mut [u32]) {
    ///     out[0] = 5_000_000_000 as u32;
    /// }
    /// ```
    ///
    /// What is taken to be read is not written.
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(values: &[u32]) {
    ///     values[0] = 1;
    /// }
    /// ```
    ///
    /// Floats have few atomic operations.
    /// ```compile_fail,E0277
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(values: &mut [f32]) {
    ///     values[0].atomic_min(1.0);
    /// }
    /// ```
    ///
    /// Loops are unrolled as a whole, and a kernel has one size of workgroups.
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(out: &mut [u32]) {
    ///     #[unroll(4)]
    ///     for i in 0..8u32 { out[i] = i; }
    /// }
    /// ```
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel(workgroup = 64, workgroup = 8)]
    /// fn wrong(out: &mut [u32]) {}
    /// ```
    ///
    /// Nothing gets to a second arm for everything.
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(out: &mut [u32]) {
    ///     out[0] = match Global::id().x { 0 => 5u32, _ => 6u32, _ => 7u32 };
    /// }
    /// ```
    ///
    /// Mistakes in the attributes of parameters and functions are not ignored.
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(#[constants] n: u32, out: &mut [u32]) {
    ///     out[0] = n;
    /// }
    /// ```
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[function(inline)]
    /// fn wrong(n: u32) -> u32 { n }
    /// ```
    /// ```compile_fail
    /// use mibri::prelude::*;
    /// #[kernel]
    /// fn wrong(out: &mut [u32]) {
    ///     let mut n = 4u32;
    ///     #[unroll]
    ///     while n > 0 { n -= 1; }
    ///     out[0] = n;
    /// }
    /// ```
    pub struct Refused;
}
