//! Metal, on the GPUs of Apple's systems.

mod framework;
mod layer;
mod multiply;
mod objc;
mod queue;
mod surface;

use super::{Arguments, Backend, BufferArgument, MatrixProduct, Memory, Presenter, Program};
use crate::compile::Format;
use crate::compile::c::{Dialect, Writer};
use crate::device::{BackendKind, DeviceInfo, DeviceOptions, Engine, Engines, Window};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Parameter, Target};
use crate::precompile::{Code, Precompiled};
use framework::{MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLSize};
use multiply::{MPSMatrix, MPSMatrixMultiplication};
use objc::Pool;
use queue::Queue;
use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use surface::MetalPresenter;

/// A GPU as a device.
pub struct MetalBackend {
    info: DeviceInfo,
    target: Target,
    engines: Engines,
    precompiled: Vec<&'static Precompiled>,
    device: MTLDevice,
    queue: Arc<Queue>,
}

impl MetalBackend {
    /// The most invocations along one direction that one dispatch is asked for.
    /// Longer grids are run in pieces.
    const PIECE: u32 = 1 << 30;

    /// Up to this many bytes of arguments are copied into the command buffer,
    /// which Metal advises for less than 4 KiB. More get a buffer of their own.
    const INLINE: usize = 4096;

    /// Whether a GPU can run every kernel: simulators and old GPUs cannot.
    fn is_supported(device: &MTLDevice) -> bool {
        MTLDevice::has_math_modes() && device.supports_family(MTLDevice::FAMILY_METAL3)
    }

    pub fn list() -> Vec<DeviceInfo> {
        Pool::with(|| {
            let target = Dialect::MSL.target();
            let devices = (0..).zip(MTLDevice::all()).filter(|(_, device)| Self::is_supported(device));
            let info = |(index, device): (u32, MTLDevice)| DeviceInfo {
                backend: BackendKind::Metal,
                name: device.name(),
                index,
                memory: device.recommended_max_working_set_size(),
                float64: target.float64,
                atomic64: target.atomic64,
            };
            devices.map(info).collect()
        })
    }

    pub fn open(info: &DeviceInfo, options: DeviceOptions) -> Result<Self> {
        Pool::with(|| {
            let device = MTLDevice::all().into_iter().nth(info.index as usize);
            let device = device.filter(|device| Self::is_supported(device) && device.name() == info.name);
            let device = device
                .ok_or_else(|| Error::Unavailable(format!("Metal has no device {}: {}", info.index, info.name)))?;
            Ok(Self {
                info: info.clone(),
                target: Dialect::MSL.target(),
                engines: options.engines,
                precompiled: options.precompiled,
                queue: Arc::new(Queue::new(&device)?),
                device,
            })
        })
    }

    /// The shape of the groups that a grid is run in: as many invocations as a
    /// group can have, along x first.
    fn group(size: [u32; 3], most: u32) -> MTLSize {
        let width = size[0].clamp(1, most.max(1));
        let height = size[1].clamp(1, (most / width).max(1));
        let depth = size[2].clamp(1, (most / (width * height)).max(1));
        MTLSize::new([width, height, depth])
    }

    /// Binds the block of arguments of a run.
    fn bind(&self, encoder: &MTLComputeCommandEncoder, slots: &[u64]) -> Result<()> {
        // SAFETY: the slots are numbers, whose bytes are all set.
        let bytes = unsafe { std::slice::from_raw_parts(slots.as_ptr().cast::<u8>(), size_of_val(slots)) };
        if bytes.len() <= Self::INLINE {
            encoder.set_bytes(bytes, 0);
            return Ok(());
        }
        let buffer = self.device.new_buffer_with_bytes(bytes);
        let buffer =
            buffer.ok_or_else(|| Error::OutOfMemory("the GPU has no room for the arguments of a kernel".to_owned()))?;
        // (The command buffer keeps it alive.)
        encoder.set_buffer(&buffer, 0, 0);
        Ok(())
    }

    /// The pieces that an axis of `length` invocations is run in: where each
    /// begins, and how long it is.
    fn pieces(length: u32) -> impl Iterator<Item = (u32, u32)> + Clone {
        (0..length).step_by(Self::PIECE as usize).map(move |start| (start, (length - start).min(Self::PIECE)))
    }
}

impl Backend for MetalBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn allocate(&self, bytes: u64) -> Result<Arc<dyn Memory>> {
        let too_large = || Error::OutOfMemory(format!("the GPU has no buffer of {bytes} bytes"));
        let length = usize::try_from(bytes).ok().filter(|length| *length <= self.device.max_buffer_length());
        let length = length.ok_or_else(too_large)?;
        let buffer = Pool::with(|| self.device.new_buffer(length.max(1))).ok_or_else(too_large)?;
        Ok(Arc::new(MetalMemory { buffer, bytes, queue: self.queue.clone(), used: AtomicU64::new(0) }))
    }

    fn compile(&self, kernel: Kernel) -> Result<Arc<dyn Program>> {
        let buffers =
            kernel.parameters.iter().filter(|parameter| matches!(parameter, Parameter::Buffer { .. })).count();
        let program = |source: &str, engine: Engine| -> Result<Arc<dyn Program>> {
            let pipeline = Pool::with(|| self.device.new_compute_pipeline_state(source, Writer::ENTRY))?;
            Ok(Arc::new(MetalProgram { pipeline, engine, buffers }))
        };
        let reason = |error: Error| match error {
            Error::Compile(reason) => reason,
            other => other.to_string(),
        };
        let mut refusals = Vec::new();
        if self.engines.precompiled {
            let fingerprint = Format::MSL.fingerprint(&kernel);
            let found = self.precompiled.iter().find_map(|precompiled| precompiled.find(&fingerprint));
            match found.map(|code| match code {
                Code::Bytes(source) => program(&String::from_utf8_lossy(source), Engine::Precompiled),
                Code::Row(_) => Err(Error::Compile("what came with the program is for processors".to_owned())),
            }) {
                Some(Ok(program)) => return Ok(program),
                Some(Err(error)) => {
                    refusals.push(format!("Metal refused what was compiled with the program: {}", reason(error)))
                }
                None => refusals.push(format!("it was not compiled with the program (fingerprint {fingerprint})")),
            }
        }
        if self.engines.jit {
            match Writer::msl(&kernel).and_then(|source| program(&source, Engine::JIT)) {
                Ok(program) => return Ok(program),
                Err(error) => refusals.push(reason(error)),
            }
        } else {
            refusals
                .push("the device may compile nothing while the program runs, and a GPU interprets nothing".to_owned());
        }
        Err(Error::Compile(refusals.join("; ")))
    }

    unsafe fn run(&self, program: &Arc<dyn Program>, mut arguments: Arguments, size: [u32; 3]) -> Result<()> {
        let foreign = || Error::Invalid("the program is of another backend".to_owned());
        let program = program.as_any().downcast_ref::<MetalProgram>().ok_or_else(foreign)?;
        let given = std::mem::take(&mut arguments.buffers);
        let buffers = given.iter().map(MetalMemory::of).collect::<Result<Vec<_>>>()?;
        if buffers.len() != program.buffers {
            return Err(Error::Invalid(format!(
                "the kernel takes {} buffers, and was given {}",
                program.buffers,
                buffers.len()
            )));
        }
        // (Metal binds buffers itself. Kernels add what the slot holds to the address.)
        for buffer in &given {
            let slot = arguments.slots.get_mut(buffer.slot);
            *slot.ok_or_else(|| Error::Invalid("a buffer has no slot".to_owned()))? = 0;
        }
        let group =
            Self::group(size, program.pipeline.max_total_threads_per_threadgroup().min(u32::MAX as usize) as u32);
        let invocations = size.iter().fold(1u64, |all, length| all.saturating_mul(*length as u64));
        Pool::with(|| {
            self.queue.run(invocations, |encoder, batch| {
                encoder.set_compute_pipeline_state(&program.pipeline);
                for (binding, (memory, offset)) in (1..).zip(&buffers) {
                    encoder.set_buffer(&memory.buffer, *offset, binding);
                    memory.used.store(batch, Ordering::Relaxed);
                }
                for (z, depth) in Self::pieces(size[2]) {
                    for (y, height) in Self::pieces(size[1]) {
                        for (x, width) in Self::pieces(size[0]) {
                            arguments.set_grid(size, [x, y, z]);
                            self.bind(encoder, &arguments.slots)?;
                            encoder.dispatch_threads(MTLSize::new([width, height, depth]), group);
                        }
                    }
                }
                Ok(())
            })
        })
    }

    fn wait(&self) -> Result<()> {
        Pool::with(|| self.queue.after(&AtomicU64::new(u64::MAX), || ()))
    }

    unsafe fn multiply(&self, product: MatrixProduct) -> Result<bool> {
        Pool::with(|| {
            let (a, b, c) = (MetalMemory::of(&product.a)?, MetalMemory::of(&product.b)?, MetalMemory::of(&product.c)?);
            let [rows, inner, columns] = [product.rows, product.inner, product.columns].map(|size| size as usize);
            if [rows, inner, columns].contains(&0) {
                return Ok(false);
            }
            let matrix = |(memory, offset): (&MetalMemory, usize), size| MPSMatrix::new(&memory.buffer, offset, size);
            let matrices = (matrix(a, [rows, inner]), matrix(b, [inner, columns]), matrix(c, [rows, columns]));
            let kernel = MPSMatrixMultiplication::new(&self.device, [rows, inner, columns]);
            let ((Some(left), Some(right), Some(result)), Some(kernel)) = (matrices, kernel) else { return Ok(false) };
            self.queue.submit(|buffer, batch| {
                kernel.encode(buffer, &left, &right, &result);
                for (memory, _) in [a, b, c] {
                    memory.used.store(batch, Ordering::Relaxed);
                }
            })?;
            Ok(true)
        })
    }

    unsafe fn presenter(&self, window: Window, vsync: bool) -> Result<Box<dyn Presenter>> {
        // SAFETY: the caller's promise.
        Ok(Box::new(unsafe { MetalPresenter::new(&self.device, self.queue.clone(), window, vsync) }?))
    }
}

/// Memory of a GPU, which the host sees, too.
struct MetalMemory {
    buffer: MTLBuffer,
    /// The bytes that were asked for. The buffer has at least as many.
    bytes: u64,
    queue: Arc<Queue>,
    /// The number of the last batch of the queue that uses the memory.
    used: AtomicU64,
}

impl MetalMemory {
    /// The memory of an argument, and the byte that the argument begins at.
    fn of(argument: &BufferArgument) -> Result<(&Self, usize)> {
        let memory = argument.memory.as_any().downcast_ref::<Self>();
        let memory = memory.ok_or_else(|| Error::Invalid("a buffer is of another backend".to_owned()))?;
        let offset = usize::try_from(argument.offset).ok().filter(|offset| *offset as u64 <= memory.bytes);
        Ok((memory, offset.ok_or_else(|| Error::Invalid("a buffer begins outside of its memory".to_owned()))?))
    }

    /// The address of `count` bytes at `offset`.
    fn part(&self, offset: u64, count: usize) -> Result<*mut u8> {
        match offset.checked_add(count as u64).filter(|end| *end <= self.bytes) {
            // SAFETY: the bytes lie inside of the buffer.
            Some(_) => Ok(unsafe { self.buffer.contents().add(offset as usize) }),
            None => Err(Error::Invalid(format!("{count} bytes at {offset} are outside of the memory"))),
        }
    }
}

impl Memory for MetalMemory {
    fn bytes(&self) -> u64 {
        self.bytes
    }

    fn read(&self, offset: u64, data: &mut [u8]) -> Result<()> {
        Pool::with(|| {
            let part = self.part(offset, data.len())?;
            // SAFETY: `part` checked the range. The work that used the memory is
            // over, and the queue starts no other during the copy.
            self.queue
                .after(&self.used, || unsafe { std::ptr::copy_nonoverlapping(part, data.as_mut_ptr(), data.len()) })
        })
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        Pool::with(|| {
            let part = self.part(offset, data.len())?;
            // SAFETY: as in `read`.
            self.queue.after(&self.used, || unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), part, data.len()) })
        })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A kernel as a GPU runs it.
struct MetalProgram {
    pipeline: MTLComputePipelineState,
    engine: Engine,
    /// The number of buffers that the kernel takes.
    buffers: usize,
}

impl Program for MetalProgram {
    fn engine(&self) -> Engine {
        self.engine
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
