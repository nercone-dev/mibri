//! What a device is made of: the traits that a backend implements, and the
//! backends.

pub mod cpu;
#[cfg(all(feature = "cuda", any(target_os = "linux", windows), target_pointer_width = "64"))]
pub mod cuda;
#[cfg(all(feature = "hip", any(target_os = "linux", windows), target_pointer_width = "64"))]
pub mod hip;
pub mod idle;
// (watchOS has no Metal.)
#[cfg(all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")))]
pub mod metal;
#[cfg(all(any(feature = "cuda", feature = "hip"), any(target_os = "linux", windows), target_pointer_width = "64"))]
pub mod stream;
#[cfg(all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple")))))]
pub mod vulkan;
#[cfg(feature = "webgpu")]
pub mod webgpu;

use crate::device::{DeviceInfo, Engine, Screen, Window};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use std::any::Any;
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;

/// Something that is done later, for those who do not hold up their thread for it.
pub type Later<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + Send + 'a>>;

/// A device that is open.
///
/// Its work happens in the order in which it is asked for: what `run` starts is
/// done before a later `Memory::read` returns.
pub trait Backend: Send + Sync + 'static {
    fn info(&self) -> &DeviceInfo;

    /// What kernels for this device can use.
    fn target(&self) -> &Target;

    /// Memory of at least `bytes` bytes, which are zero.
    fn allocate(&self, bytes: u64) -> Result<Arc<dyn Memory>>;

    /// Compiles a kernel that was checked for [`Backend::target`], has its shape,
    /// and whose checks are lowered.
    fn compile(&self, kernel: Kernel) -> Result<Arc<dyn Program>>;

    /// Starts the invocations of a grid of `size`.
    ///
    /// # Safety
    ///
    /// `program` and the memory of `arguments` are of this backend. The arguments
    /// are those of the kernel that `program` was compiled from: a slot for each
    /// value, and for each buffer its length in the slot after the one that
    /// `BufferArgument::slot` names, with that many elements inside of the memory.
    unsafe fn run(&self, program: &Arc<dyn Program>, arguments: Arguments, size: [u32; 3]) -> Result<()>;

    /// Returns when all work is done.
    fn wait(&self) -> Result<()>;

    /// As [`Backend::wait`], without holding up the thread where the device can. (Most
    /// wait as soon as the future is asked for the first time.)
    fn wait_async(&self) -> Later<'_, ()> {
        Box::pin(async { self.wait() })
    }

    /// Computes a product of matrices in the fastest way that the device has, with
    /// sums in any order. Gives `false`, and does nothing, if it has none that is
    /// faster than kernels.
    ///
    /// # Safety
    ///
    /// The memory is of this backend, and holds the matrices from the offsets on. `c`
    /// shares nothing with the others.
    unsafe fn multiply(&self, _product: MatrixProduct) -> Result<bool> {
        Ok(false)
    }

    /// Connects the device to a window. Most devices have no way to one.
    ///
    /// # Safety
    ///
    /// As [`crate::Surface::new`].
    unsafe fn presenter(&self, _window: Window, _vsync: bool) -> Result<Box<dyn Presenter>> {
        Err(Error::Unavailable(format!("{} reaches no windows of this kind", self.info().backend)))
    }
}

/// The product `c = a · b` of matrices of `f32`, whose elements lie row after row.
pub struct MatrixProduct {
    pub a: BufferArgument,
    pub b: BufferArgument,
    pub c: BufferArgument,
    /// The rows of `a` and `c`.
    pub rows: u32,
    /// The columns of `a` and the rows of `b`.
    pub inner: u32,
    /// The columns of `b` and `c`.
    pub columns: u32,
}

/// The way of a device to a window.
pub trait Presenter: Send + fmt::Debug {
    /// What the window takes now, where the program has a picture of `size`.
    fn prepare(&mut self, size: [u32; 2]) -> Result<Screen>;

    /// Shows a picture, after the work that was started before.
    ///
    /// # Safety
    ///
    /// The memory is of this backend. From the offset on, it holds a picture as the
    /// last [`Presenter::prepare`] asked for, whose size is `size`.
    unsafe fn show(&mut self, pixels: BufferArgument, size: [u32; 2]) -> Result<()>;
}

/// Memory of a device.
pub trait Memory: Send + Sync + 'static {
    fn bytes(&self) -> u64;

    /// Copies to the host, after the work that was started before.
    fn read(&self, offset: u64, data: &mut [u8]) -> Result<()>;

    /// As [`Memory::read`], without holding up the thread where the device can.
    fn read_async<'a>(&'a self, offset: u64, data: &'a mut [u8]) -> Later<'a, ()> {
        Box::pin(async move { self.read(offset, data) })
    }

    /// Copies from the host, after the work that was started before.
    fn write(&self, offset: u64, data: &[u8]) -> Result<()>;

    /// For the backend, which knows the type of its own memory.
    fn as_any(&self) -> &dyn Any;
}

/// A kernel that a backend compiled.
pub trait Program: Send + Sync + 'static {
    /// How the kernel runs.
    fn engine(&self) -> Engine;

    /// For the backend, which knows the type of its own programs.
    fn as_any(&self) -> &dyn Any;
}

/// The arguments of one run of a kernel.
pub struct Arguments {
    /// The block that the kernel reads ([`Kernel`]). The backend writes the sizes
    /// into the header and the addresses of the buffers into their slots.
    pub slots: Vec<u64>,
    pub buffers: Vec<BufferArgument>,
}

pub struct BufferArgument {
    pub memory: Arc<dyn Memory>,
    /// Where the first element lies in the memory, in bytes.
    pub offset: u64,
    /// The slot for the address.
    pub slot: usize,
}

impl Arguments {
    /// Writes the size of the grid and the position that the device counts from
    /// into the header.
    pub fn set_grid(&mut self, size: [u32; 3], base: [u32; 3]) {
        let pair = |low: u32, high: u32| low as u64 | (high as u64) << 32;
        self.slots[..Kernel::HEADER as usize].copy_from_slice(&[pair(size[0], size[1]), pair(size[2], 0), pair(base[0], base[1]), pair(base[2], 0)]);
    }
}
