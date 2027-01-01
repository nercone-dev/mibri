//! What programs hold: a device, and what lives on it.

mod buffer;
pub mod image;
mod invocation;
mod surface;

pub use buffer::Buffer;
pub use image::Image;
pub use invocation::{Constant, Invocation, Key, Resource, Uniform};
pub use surface::{PixelOrder, Screen, Surface, Window};

use crate::backend::cpu::CPUBackend;
use crate::backend::{Arguments, Backend, BufferArgument, Program};
use crate::error::{Error, Result};
use crate::ir::{Builder, Kernel, Parameter, Validator};
use crate::kernel::KernelType;
use crate::precompile::Precompiled;
use invocation::Argument;
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

/// The interface that a device is reached through.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum BackendKind {
    CPU,
    Metal,
    Vulkan,
    CUDA,
    HIP,
    WebGPU,
}

impl BackendKind {
    /// From the one that is tried first to the one that always works.
    pub const ALL: [Self; 6] = [Self::Metal, Self::Vulkan, Self::CUDA, Self::HIP, Self::WebGPU, Self::CPU];

    /// The name in lower case, as `MIBRI_BACKEND` takes it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::CPU => "cpu",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
            Self::CUDA => "cuda",
            Self::HIP => "hip",
            Self::WebGPU => "webgpu",
        }
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// What a device is.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeviceInfo {
    pub backend: BackendKind,
    pub name: String,
    /// The number of the device among those of its backend.
    pub index: u32,
    /// The memory of the device in bytes, or of the host for processors; 0 if
    /// unknown.
    pub memory: u64,
    /// Whether kernels can compute with `f64`.
    pub float64: bool,
    /// Whether buffers have atomic operations on integers of 64 bits.
    pub atomic64: bool,
}

/// A way to run a kernel.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Engine {
    /// The kernel was compiled together with the program.
    Precompiled,
    /// The kernel is compiled when it is first used.
    JIT,
    /// The kernel is executed step by step.
    Interpreter,
}

/// The engines that a device may use. It takes the first of them that can run a
/// kernel, in the order of [`Engine`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Engines {
    pub precompiled: bool,
    pub jit: bool,
    pub interpreter: bool,
}

impl Engines {
    pub const ALL: Self = Self { precompiled: true, jit: true, interpreter: true };

    /// One engine alone: every kernel that it cannot run is an error.
    pub const fn only(engine: Engine) -> Self {
        Self { precompiled: matches!(engine, Engine::Precompiled), jit: matches!(engine, Engine::JIT), interpreter: matches!(engine, Engine::Interpreter) }
    }
}

impl Default for Engines {
    fn default() -> Self {
        Self::ALL
    }
}

/// How a device is opened. New options may be added: take what you do not set from
/// `..DeviceOptions::default()`.
#[derive(Clone, Debug, Default)]
pub struct DeviceOptions {
    pub engines: Engines,
    /// Kernels that were compiled with the program.
    pub precompiled: Vec<&'static Precompiled>,
    /// The threads of a processor; one for each core if `None`.
    pub threads: Option<usize>,
    /// Lets the driver check how it is used, where it can (Vulkan's validation
    /// layer). This is slow, and for finding mistakes in Mibri itself.
    pub validation: bool,
}

/// The number of invocations along x, y and z.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Size(pub [u32; 3]);

impl From<u32> for Size {
    fn from(x: u32) -> Self {
        Self([x, 1, 1])
    }
}

impl From<[u32; 2]> for Size {
    fn from([x, y]: [u32; 2]) -> Self {
        Self([x, y, 1])
    }
}

impl From<[u32; 3]> for Size {
    fn from(size: [u32; 3]) -> Self {
        Self(size)
    }
}

impl From<(u32, u32)> for Size {
    fn from((x, y): (u32, u32)) -> Self {
        Self([x, y, 1])
    }
}

impl From<(u32, u32, u32)> for Size {
    fn from((x, y, z): (u32, u32, u32)) -> Self {
        Self([x, y, z])
    }
}

/// A kernel that a device compiled, with what it takes.
#[derive(Clone)]
struct Compiled {
    parameters: Vec<Parameter>,
    program: Arc<dyn Program>,
}

struct Shared {
    backend: Box<dyn Backend>,
    programs: Mutex<HashMap<Key, Compiled>>,
}

/// A CPU or GPU that is open for work.
///
/// A device is a handle: clones share it, and threads can use it at the same time.
/// Its work is done in the order in which it was asked for.
#[derive(Clone)]
pub struct Device(Arc<Shared>);

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Device").field(self.info()).finish()
    }
}

impl Device {
    /// The name of the environment variable that chooses the backend of
    /// [`Device::new`] and [`Device::with_options`].
    pub const BACKEND: &'static str = "MIBRI_BACKEND";

    /// Opens the best device of this machine: a GPU if there is one, else the CPU.
    pub fn new() -> Result<Self> {
        Self::with_options(DeviceOptions::default())
    }

    /// The backend that the person who runs the program chose, if any.
    fn wanted() -> Result<Option<BackendKind>> {
        let Some(name) = std::env::var(Self::BACKEND).ok().filter(|name| !name.is_empty()) else { return Ok(None) };
        let kind = BackendKind::ALL.into_iter().find(|kind| kind.name() == name.to_lowercase());
        kind.map(Some).ok_or_else(|| Error::Invalid(format!("{} names no backend: {name}", Self::BACKEND)))
    }

    /// As [`Device::new`], with options.
    pub fn with_options(options: DeviceOptions) -> Result<Self> {
        if let Some(kind) = Self::wanted()? {
            return Self::with_backend(kind, options);
        }
        let mut last = Error::Unavailable("no backend is part of this build".to_owned());
        for kind in BackendKind::ALL {
            match Self::with_backend(kind, options.clone()) {
                Ok(device) => return Ok(device),
                Err(error) => last = error,
            }
        }
        Err(last)
    }

    /// Opens the first device of a backend.
    pub fn with_backend(kind: BackendKind, options: DeviceOptions) -> Result<Self> {
        // (Only its own error tells whether the browser has no GPU, or the program cannot
        // wait for one.)
        #[cfg(all(feature = "webgpu", target_arch = "wasm32", not(target_os = "emscripten")))]
        if kind == BackendKind::WebGPU {
            return crate::system::Blocking::wait(Self::with_backend_async(kind, options));
        }
        let first = Self::list_of(kind).into_iter().next();
        let first = first.ok_or_else(|| Error::Unavailable(format!("this machine has no device for {kind}")))?;
        Self::open(&first, options)
    }

    /// As [`Device::new`], for programs that cannot wait: a browser only gives a GPU
    /// later. Elsewhere this is the same.
    pub async fn new_async() -> Result<Self> {
        Self::with_options_async(DeviceOptions::default()).await
    }

    /// As [`Device::new_async`], with options.
    pub async fn with_options_async(options: DeviceOptions) -> Result<Self> {
        if let Some(kind) = Self::wanted()? {
            return Self::with_backend_async(kind, options).await;
        }
        let mut last = Error::Unavailable("no backend is part of this build".to_owned());
        for kind in BackendKind::ALL {
            match Self::with_backend_async(kind, options.clone()).await {
                Ok(device) => return Ok(device),
                Err(error) => last = error,
            }
        }
        Err(last)
    }

    /// As [`Device::with_backend`], for programs that cannot wait.
    pub async fn with_backend_async(kind: BackendKind, options: DeviceOptions) -> Result<Self> {
        match kind {
            #[cfg(all(feature = "webgpu", target_arch = "wasm32", not(target_os = "emscripten")))]
            BackendKind::WebGPU => Ok(Self::from_backend(Box::new(crate::backend::webgpu::WebGPUBackend::open_async(options).await?))),
            _ => Self::with_backend(kind, options),
        }
    }

    /// The processor, which every machine has.
    pub fn cpu() -> Result<Self> {
        Self::with_backend(BackendKind::CPU, DeviceOptions::default())
    }

    /// Every device of this machine. This loads the drivers of all backends.
    pub fn list() -> Vec<DeviceInfo> {
        BackendKind::ALL.into_iter().flat_map(Self::list_of).collect()
    }

    /// The devices of one backend.
    pub fn list_of(kind: BackendKind) -> Vec<DeviceInfo> {
        match kind {
            BackendKind::CPU => CPUBackend::list(),
            #[cfg(all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")))]
            BackendKind::Metal => crate::backend::metal::MetalBackend::list(),
            #[cfg(all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple")))))]
            BackendKind::Vulkan => crate::backend::vulkan::VulkanBackend::list(),
            #[cfg(all(feature = "cuda", any(target_os = "linux", windows), target_pointer_width = "64"))]
            BackendKind::CUDA => crate::backend::cuda::CUDABackend::list(),
            #[cfg(all(feature = "hip", any(target_os = "linux", windows), target_pointer_width = "64"))]
            BackendKind::HIP => crate::backend::hip::HIPBackend::list(),
            #[cfg(all(feature = "webgpu", target_arch = "wasm32", not(target_os = "emscripten")))]
            BackendKind::WebGPU => crate::backend::webgpu::WebGPUBackend::list(),
            #[allow(unreachable_patterns)]
            _ => Vec::new(),
        }
    }

    /// Opens a device that [`Device::list`] gave.
    pub fn open(info: &DeviceInfo, options: DeviceOptions) -> Result<Self> {
        let backend: Box<dyn Backend> = match info.backend {
            BackendKind::CPU => Box::new(CPUBackend::open(info, options)?),
            #[cfg(all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")))]
            BackendKind::Metal => Box::new(crate::backend::metal::MetalBackend::open(info, options)?),
            #[cfg(all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple")))))]
            BackendKind::Vulkan => Box::new(crate::backend::vulkan::VulkanBackend::open(info, options)?),
            #[cfg(all(feature = "cuda", any(target_os = "linux", windows), target_pointer_width = "64"))]
            BackendKind::CUDA => Box::new(crate::backend::cuda::CUDABackend::open(info, options)?),
            #[cfg(all(feature = "hip", any(target_os = "linux", windows), target_pointer_width = "64"))]
            BackendKind::HIP => Box::new(crate::backend::hip::HIPBackend::open(info, options)?),
            #[cfg(all(feature = "webgpu", target_arch = "wasm32", not(target_os = "emscripten")))]
            BackendKind::WebGPU => Box::new(crate::backend::webgpu::WebGPUBackend::open(info, options)?),
            #[allow(unreachable_patterns)]
            kind => return Err(Error::Unavailable(format!("{kind} is no part of this build"))),
        };
        Ok(Self::from_backend(backend))
    }

    /// A device of a backend that is implemented elsewhere.
    pub fn from_backend(backend: Box<dyn Backend>) -> Self {
        Self(Arc::new(Shared { backend, programs: Mutex::new(HashMap::new()) }))
    }

    /// Whether two handles are of the same device.
    pub fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub(crate) fn backend(&self) -> &dyn Backend {
        &*self.0.backend
    }

    pub fn info(&self) -> &DeviceInfo {
        self.backend().info()
    }

    /// A buffer of `length` elements that are zero.
    pub fn buffer<T: KernelType>(&self, length: usize) -> Result<Buffer<T>> {
        Buffer::new(self, length)
    }

    /// A buffer with a copy of `elements`.
    pub fn buffer_from<T: KernelType>(&self, elements: &[T]) -> Result<Buffer<T>> {
        let buffer = Buffer::new(self, elements.len())?;
        buffer.write(elements)?;
        Ok(buffer)
    }

    /// Runs a kernel once for each position of a grid of `size`: a number of
    /// invocations, or up to three of them for the directions x, y and z.
    ///
    /// The work is started, and may still run when this returns. Whatever reads
    /// its results waits for it.
    pub fn run(&self, invocation: Invocation, size: impl Into<Size>) -> Result<()> {
        let Size(size) = size.into();
        let key = invocation.key();
        let compiled = self.compiled(key, invocation.body)?;
        let arguments = self.arguments(&compiled.parameters, invocation.arguments)?;
        if size.contains(&0) {
            return Ok(());
        }
        // SAFETY: `arguments` checked the arguments against the parameters.
        unsafe { self.backend().run(&compiled.program, arguments, size) }
    }

    /// Returns when all work of the device is done.
    pub fn wait(&self) -> Result<()> {
        self.backend().wait()
    }

    /// As [`Device::wait`], for programs that cannot wait: see
    /// [`Buffer::read_async`].
    pub async fn wait_async(&self) -> Result<()> {
        self.backend().wait_async().await
    }

    /// The compiled kernel of a key, which `body` records if the device has none.
    fn compiled(&self, key: Key, body: Box<dyn FnOnce()>) -> Result<Compiled> {
        let programs = || self.0.programs.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(compiled) = programs().get(&key) {
            return Ok(compiled.clone());
        }
        // Not under the lock: recording runs code of the program, which may use
        // the device.
        let mut kernel = Builder::record(body);
        let target = self.backend().target();
        Validator::check(&kernel, target)?;
        kernel.lower(target);
        let parameters = kernel.parameters.clone();
        let compiled = Compiled { parameters, program: self.backend().compile(kernel)? };
        Ok(programs().entry(key).or_insert(compiled).clone())
    }

    /// Checks the arguments of an invocation against the parameters of its kernel,
    /// and puts them into a block.
    fn arguments(&self, parameters: &[Parameter], arguments: Vec<Argument>) -> Result<Arguments> {
        if parameters.len() != arguments.len() {
            let (taken, given) = (parameters.len(), arguments.len());
            return Err(Error::Invalid(format!("the kernel takes {taken} scalars and buffers, and was given {given}")));
        }
        let mut slots = vec![0; Kernel::HEADER as usize];
        let mut buffers = Vec::new();
        for (number, (parameter, argument)) in parameters.iter().zip(arguments).enumerate() {
            match (*parameter, argument) {
                (Parameter::Value(scalar), Argument::Scalar(given, bits)) if scalar == given => slots.push(bits),
                (Parameter::Buffer { stride, writable }, Argument::Buffer(binding)) if stride == binding.stride && writable == binding.writable => {
                    if !binding.device.is(self) {
                        return Err(Error::Invalid(format!("argument {number} is a buffer of another device")));
                    }
                    let length = u32::try_from(binding.length)
                        .map_err(|_| Error::Invalid(format!("argument {number} has more than 2^32 elements, which kernels count to")))?;
                    // Kernels read element 0 in the place of one outside. An empty slice may
                    // lie at the end of the memory, where there is none: any other place does.
                    let offset = if length == 0 { 0 } else { binding.offset };
                    buffers.push(BufferArgument { memory: binding.memory, offset, slot: slots.len() });
                    slots.extend([0, length as u64]);
                }
                _ => return Err(Error::Invalid(format!("argument {number} is not what the kernel takes there"))),
            }
        }
        Ok(Arguments { slots, buffers })
    }
}
