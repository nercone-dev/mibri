//! The examples of the documentation, as tests.

/// `docs/kernels.md`
#[doc = include_str!("../docs/kernels.md")]
pub struct Kernels;

/// `docs/devices.md`
#[doc = include_str!("../docs/devices.md")]
pub struct Devices;

/// `docs/precompiling.md`
#[doc = include_str!("../docs/precompiling.md")]
pub struct Precompiling;

/// `docs/algorithms.md`
#[doc = include_str!("../docs/algorithms.md")]
pub struct Algorithms;

/// `docs/rendering.md`
#[doc = include_str!("../docs/rendering.md")]
pub struct Rendering;

/// `docs/web.md`
#[doc = include_str!("../docs/web.md")]
pub struct Web;

/// What kernels refuse when they are compiled, as the documentation says.
///
/// ```compile_fail
/// use mibri::prelude::*;
/// #[derive(Clone, Copy, KernelType)]
/// #[repr(C)]
/// #[repr(packed)]
/// struct Packed { a: u8, b: u32 }
/// ```
///
/// ```compile_fail
/// use mibri::prelude::*;
/// #[derive(Clone, Copy, KernelType)]
/// #[repr(C)]
/// struct Padded { a: u8, b: u32 }
/// ```
///
/// ```compile_fail
/// use mibri::prelude::*;
/// #[kernel]
/// fn element(out: &mut [u32]) { std::mem::swap(&mut out[0], &mut out[1]); }
/// ```
///
/// ```compile_fail
/// use mibri::prelude::*;
/// #[kernel]
/// fn closure(out: &mut [u32]) { let f = || { return; }; f(); }
/// ```
///
/// ```compile_fail
/// use mibri::prelude::*;
/// #[kernel]
/// fn reads(out: &[u32]) { out[0] = 1u32; }
/// ```
pub struct Refused;
