// Clippy reports initializers that are `const` already on targets without native
// thread locals: https://github.com/rust-lang/rust-clippy/issues/17566
#![cfg_attr(any(target_os = "android", target_os = "solaris"), allow(clippy::missing_const_for_thread_local))]

// The macros name the crate; inside of it the name has to exist too.
extern crate self as mibri;

pub mod algorithm;
pub mod backend;
pub mod compile;
mod device;
#[cfg(doctest)]
mod documentation;
mod error;
pub mod ir;
pub mod kernel;
mod pool;
pub mod precompile;
pub mod render;
#[doc(hidden)]
pub mod support;
pub mod system;

pub use device::image;
pub use device::{BackendKind, Device, DeviceInfo, DeviceOptions, Engine, Engines, Size};
pub use device::{Buffer, Constant, Image, Invocation, Resource, Uniform};
pub use device::{PixelOrder, Screen, Surface, Window};
pub use error::{Error, Result};
pub use mibri_macros::{KernelType, function, kernel};
pub use pool::Pool;
pub use precompile::{Precompiled, Precompiler, Profile};

/// Everything a program that writes and runs kernels needs.
pub mod prelude {
    pub use crate::image::{Color, Plane, PlaneMut, Rgba8};
    pub use crate::kernel::*;
    pub use crate::{BackendKind, Buffer, Device, DeviceOptions, Image, Invocation, KernelType, function, kernel};
}
