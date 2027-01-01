//! GPUs, and other devices, through Vulkan.
//!
//! A device needs Vulkan 1.2 with these features: `bufferDeviceAddress`,
//! `shaderInt8`, `shaderInt16`, `shaderInt64`, `storageBuffer8BitAccess` and
//! `storageBuffer16BitAccess`. Its floats of 32 bits have to keep infinities and
//! NaN (`shaderSignedZeroInfNanPreserveFloat32`) and round to the nearest
//! (`shaderRoundingModeRTEFloat32`). No extension is needed, but for windows.
//! `f64` and atomic operations of 64 bits are used where a device has them.
//!
//! Kernels get their buffers as addresses, so nothing is bound: a run is a
//! pipeline, the address of its arguments, and a dispatch.

mod api;
mod context;
mod memory;
mod queue;
mod surface;

use super::{Arguments, Backend, BufferArgument, Memory, Presenter, Program};
use crate::compile::Format;
use crate::compile::spirv::{Module, Writer};
use crate::device::{BackendKind, DeviceInfo, DeviceOptions, Engine, Engines, Window};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use crate::precompile::{Code, Precompiled};
use context::{Context, Instance};
use memory::{Allocation, Allocator, Place};
use queue::Queue;
use std::any::Any;
use std::ptr::null;
use std::sync::Arc;
use surface::VulkanPresenter;

/// A device of Vulkan that is open.
pub struct VulkanBackend {
    info: DeviceInfo,
    target: Target,
    engines: Engines,
    precompiled: Vec<&'static Precompiled>,
    context: Arc<Context>,
    /// The memory of buffers, which lies on the device.
    memory: Arc<Allocator>,
    queue: Arc<Queue>,
}

impl VulkanBackend {
    /// The devices of this machine that kernels can run on, those with hardware
    /// first. None where Vulkan is missing.
    pub fn list() -> Vec<DeviceInfo> {
        let Ok(instance) = Instance::new(false) else { return Vec::new() };
        let devices = instance.devices().into_iter().enumerate();
        let info = |(index, device): (usize, context::Description)| DeviceInfo {
            backend: BackendKind::Vulkan,
            name: device.name,
            index: index as u32,
            memory: device.memory,
            float64: device.float64,
            atomic64: device.atomic64,
        };
        devices.map(info).collect()
    }

    /// Opens a device that [`VulkanBackend::list`] gave.
    pub fn open(info: &DeviceInfo, options: DeviceOptions) -> Result<Self> {
        let context = Arc::new(Context::new(Instance::new(options.validation)?, info.index, &info.name)?);
        let description = &context.description;
        let target = Target::gpu(description.float64, description.atomic64);
        let info = DeviceInfo {
            float64: target.float64,
            atomic64: target.atomic64,
            memory: description.memory,
            ..info.clone()
        };
        let memory = Arc::new(Allocator::new(context.clone(), Place::Device));
        let host = Arc::new(Allocator::new(context.clone(), Place::Host));
        let queue = Arc::new(Queue::new(context.clone(), host));
        Ok(Self { info, target, engines: options.engines, precompiled: options.precompiled, context, memory, queue })
    }

    /// A program from the words of a module.
    fn program(&self, mut words: Vec<u32>, engine: Engine) -> Result<Arc<dyn Program>> {
        Module::declare(&mut words, &self.context.description.modes);
        Ok(Arc::new(VulkanProgram::new(&self.context, &words, engine)?))
    }

    /// The program of a kernel, from the first engine that is allowed and makes one.
    fn compiled(&self, kernel: &Kernel) -> Result<Arc<dyn Program>> {
        let mut refusals = Vec::new();
        if self.engines.precompiled {
            let fingerprint = Format::SPIRV.fingerprint(kernel);
            match self.precompiled.iter().find_map(|precompiled| precompiled.find(&fingerprint)) {
                Some(Code::Bytes(bytes)) => {
                    let words: Vec<u32> = bytes.as_chunks().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
                    match Module::is_module(&words) {
                        true => match self.program(words, Engine::Precompiled) {
                            Ok(program) => return Ok(program),
                            Err(error) => refusals.push(error.to_string()),
                        },
                        false => refusals.push("what was compiled with the program is no SPIR-V".to_owned()),
                    }
                }
                _ => refusals.push(format!("it was not compiled with the program (fingerprint {fingerprint})")),
            }
        }
        if self.engines.jit {
            match Writer::write(kernel).and_then(|words| self.program(words, Engine::JIT)) {
                Ok(program) => return Ok(program),
                Err(error) => refusals.push(error.to_string()),
            }
        }
        if !self.engines.precompiled && !self.engines.jit {
            refusals.push("a device of Vulkan has no interpreter: allow `precompiled` or `jit`".to_owned());
        }
        Err(Error::Compile(refusals.join("; ")))
    }
}

impl Backend for VulkanBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn allocate(&self, bytes: u64) -> Result<Arc<dyn Memory>> {
        let allocation = Arc::new(self.memory.allocate(bytes)?);
        // What the driver gives may hold what was there before.
        self.queue.clear(&allocation)?;
        Ok(Arc::new(VulkanMemory {
            allocation,
            bytes: bytes.max(1),
            queue: self.queue.clone(),
            context: self.context.clone(),
        }))
    }

    fn compile(&self, kernel: Kernel) -> Result<Arc<dyn Program>> {
        self.compiled(&kernel)
    }

    unsafe fn run(&self, program: &Arc<dyn Program>, mut arguments: Arguments, size: [u32; 3]) -> Result<()> {
        let foreign = || Error::Invalid("the program is of another backend or device".to_owned());
        let compiled = program.as_any().downcast_ref::<VulkanProgram>();
        let compiled = compiled.filter(|compiled| Arc::ptr_eq(&compiled.context, &self.context)).ok_or_else(foreign)?;
        let mut memory = Vec::with_capacity(arguments.buffers.len());
        for buffer in &arguments.buffers {
            let own = VulkanMemory::of(buffer, &self.queue)?;
            let slot = arguments
                .slots
                .get_mut(buffer.slot)
                .ok_or_else(|| Error::Invalid("a buffer has no slot".to_owned()))?;
            *slot = own.address + buffer.offset;
            memory.push(own.clone());
        }
        if size.contains(&0) {
            return Ok(());
        }
        self.queue.run(program, compiled.pipeline, memory, arguments, size)
    }

    fn wait(&self) -> Result<()> {
        self.queue.wait()?;
        self.context.reports().check()
    }

    unsafe fn presenter(&self, window: Window, vsync: bool) -> Result<Box<dyn Presenter>> {
        // SAFETY: the caller's promise.
        let presenter = unsafe { VulkanPresenter::new(self.context.clone(), self.queue.clone(), window, vsync) }?;
        Ok(Box::new(presenter))
    }
}

/// Memory of a device of Vulkan.
struct VulkanMemory {
    /// Shared with the work that uses the memory, which keeps it until it is done.
    allocation: Arc<Allocation>,
    /// What was asked for; the allocation may be larger.
    bytes: u64,
    queue: Arc<Queue>,
    context: Arc<Context>,
}

impl VulkanMemory {
    /// The memory of a buffer, if it is of the device with this queue.
    fn of<'a>(buffer: &'a BufferArgument, queue: &Arc<Queue>) -> Result<&'a Arc<Allocation>> {
        let own = buffer.memory.as_any().downcast_ref::<Self>().filter(|own| Arc::ptr_eq(&own.queue, queue));
        let foreign = || Error::Invalid("a buffer is of another backend or device".to_owned());
        own.map(|own| &own.allocation).ok_or_else(foreign)
    }

    /// Checks that `count` bytes at `offset` lie inside.
    fn check(&self, offset: u64, count: usize) -> Result<()> {
        match offset.checked_add(count as u64).filter(|end| *end <= self.bytes) {
            Some(_) => Ok(()),
            None => Err(Error::Invalid(format!("{count} bytes at {offset} are outside of the memory"))),
        }
    }
}

impl Memory for VulkanMemory {
    fn bytes(&self) -> u64 {
        self.bytes
    }

    fn read(&self, offset: u64, data: &mut [u8]) -> Result<()> {
        self.check(offset, data.len())?;
        self.queue.read(&self.allocation, offset, data)?;
        self.context.reports().check()
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        self.check(offset, data.len())?;
        self.queue.write(&self.allocation, offset, data)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A kernel as a pipeline.
struct VulkanProgram {
    context: Arc<Context>,
    pipeline: api::Pipeline,
    engine: Engine,
}

impl VulkanProgram {
    /// Lets the driver compile a module.
    fn new(context: &Arc<Context>, words: &[u32], engine: Engine) -> Result<Self> {
        let (device, functions) = (context.device, &context.functions);
        // (What the driver refuses is a kernel that was not compiled, unless the
        // device has no memory or is lost.)
        let refused = |code: api::Code, function: &str| match code.error(function) {
            Error::Unavailable(message) => Error::Compile(message),
            error => error,
        };
        let info = api::ShaderModuleCreateInfo {
            structure: api::StructureType::SHADER_MODULE_CREATE_INFO,
            next: null(),
            flags: 0,
            code_size: size_of_val(words),
            code: words.as_ptr(),
        };
        let mut module = 0;
        // SAFETY: the structure and the words live until the call returns.
        let code = unsafe { (functions.create_shader_module)(device, &info, null(), &mut module) };
        if code != api::Code::SUCCESS {
            return Err(refused(code, "vkCreateShaderModule"));
        }
        let info = api::ComputePipelineCreateInfo {
            structure: api::StructureType::COMPUTE_PIPELINE_CREATE_INFO,
            next: null(),
            flags: 0,
            stage: api::PipelineShaderStageCreateInfo {
                structure: api::StructureType::PIPELINE_SHADER_STAGE_CREATE_INFO,
                next: null(),
                flags: 0,
                stage: api::Constant::SHADER_STAGE_COMPUTE,
                module,
                name: c"main".as_ptr(),
                specialization_info: null(),
            },
            layout: context.layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline = 0;
        // SAFETY: the structures live until the call returns, and the module has
        // a compute shader `main` for the layout of the context. The module is
        // not needed once the pipeline is made.
        let code = unsafe {
            let code = (functions.create_compute_pipelines)(device, 0, 1, &info, null(), &mut pipeline);
            (functions.destroy_shader_module)(device, module, null());
            code
        };
        match code {
            api::Code::SUCCESS => Ok(Self { context: context.clone(), pipeline, engine }),
            code => Err(refused(code, "vkCreateComputePipelines")),
        }
    }
}

impl Program for VulkanProgram {
    fn engine(&self) -> Engine {
        self.engine
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for VulkanProgram {
    fn drop(&mut self) {
        // SAFETY: work that uses the pipeline holds the program, so the device is
        // done with it.
        unsafe { (self.context.functions.destroy_pipeline)(self.context.device, self.pipeline, null()) };
    }
}
