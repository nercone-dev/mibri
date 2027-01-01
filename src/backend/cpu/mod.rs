//! The processor of the host, which every machine has.

mod multiply;

use super::{Arguments, Backend, BufferArgument, MatrixProduct, Memory, Program};
use crate::compile::interpreter;
use crate::compile::{Format, RowFunction};
use crate::device::{BackendKind, DeviceInfo, DeviceOptions, Engine, Engines};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use crate::pool::Pool;
use crate::precompile::{Code, Precompiled};
use std::alloc::{self, Layout};
use std::any::Any;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// What the device and its memory share.
struct Shared {
    pool: Pool,
    /// Held by whoever works with the memory of the device: one run of a kernel,
    /// or one copy.
    turn: Mutex<()>,
}

impl Shared {
    fn turn(&self) -> MutexGuard<'_, ()> {
        self.turn.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The processor as a device.
pub struct CPUBackend {
    info: DeviceInfo,
    target: Target,
    engines: Engines,
    precompiled: Vec<&'static Precompiled>,
    shared: Arc<Shared>,
}

impl CPUBackend {
    /// Invocations are divided into about this many pieces for each thread, so
    /// that a thread whose piece takes long leaves the others something to do.
    const PIECES: u64 = 8;

    /// A thread runs this many statements in less time than it takes to wake the
    /// others: what is not more stays with the thread that asks for it.
    const ALONE: u64 = 1 << 13;

    pub fn list() -> Vec<DeviceInfo> {
        let target = Target::processor();
        let name = format!("{} processor", std::env::consts::ARCH);
        let info = DeviceInfo {
            backend: BackendKind::CPU,
            name,
            index: 0,
            memory: 0,
            float64: target.float64,
            atomic64: target.atomic64,
        };
        vec![info]
    }

    pub fn open(info: &DeviceInfo, options: DeviceOptions) -> Result<Self> {
        let pool = options.threads.map_or_else(Pool::with_all_cores, Pool::new);
        // The interpreter gains nothing from loops that are divided. Where it is
        // the only engine, kernels stay as they were written, and it is what
        // every other engine can be compared with.
        let loops = options.engines.precompiled || options.engines.jit;
        Ok(Self {
            info: info.clone(),
            target: Target { loops, ..Target::processor() },
            engines: options.engines,
            precompiled: options.precompiled,
            shared: Arc::new(Shared { pool, turn: Mutex::new(()) }),
        })
    }
}

impl Backend for CPUBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn allocate(&self, bytes: u64) -> Result<Arc<dyn Memory>> {
        let too_large = || Error::OutOfMemory(format!("the host has no {bytes} bytes"));
        let size = usize::try_from(bytes).map_err(|_| too_large())?;
        let bytes = size.max(1);
        // Aligned here and not by the allocator: that would write every zero itself,
        // where the system gives pages that are zero when they are first used.
        let room = bytes.checked_add(CPUMemory::ALIGN).ok_or_else(too_large)?;
        let layout = Layout::from_size_align(room, 1).map_err(|_| too_large())?;
        // SAFETY: the layout has a size above zero.
        let start = NonNull::new(unsafe { alloc::alloc_zeroed(layout) }).ok_or_else(too_large)?;
        let gap = start.addr().get().wrapping_neg() % CPUMemory::ALIGN;
        // SAFETY: the gap is less than what was asked for beyond `bytes`.
        let pointer = unsafe { start.add(gap) };
        Ok(Arc::new(CPUMemory { pointer, bytes, start, layout, shared: self.shared.clone() }))
    }

    fn compile(&self, kernel: Kernel) -> Result<Arc<dyn Program>> {
        let steps = kernel.steps();
        let program = |code| Ok(Arc::new(CPUProgram { code, steps }) as Arc<dyn Program>);
        let mut refusals = Vec::new();
        if self.engines.precompiled {
            let fingerprint = Format::Rust.fingerprint(&kernel);
            let found = self.precompiled.iter().find_map(|precompiled| precompiled.find(&fingerprint));
            match found {
                Some(Code::Row(function)) => return program(CPUCode::Row(function)),
                _ => refusals.push(format!("it was not compiled with the program (fingerprint {fingerprint})")),
            }
        }
        #[cfg(feature = "jit")]
        if self.engines.jit {
            match crate::compile::jit::Code::new(&kernel) {
                Ok(code) => return program(CPUCode::Made(code)),
                Err(error) => refusals.push(error.to_string()),
            }
        }
        if self.engines.interpreter {
            return program(CPUCode::Steps(interpreter::Program::new(&kernel)?));
        }
        Err(Error::Compile(refusals.join("; ")))
    }

    unsafe fn run(&self, program: &Arc<dyn Program>, mut arguments: Arguments, size: [u32; 3]) -> Result<()> {
        let foreign = || Error::Invalid("the program or a buffer is of another backend".to_owned());
        let program = program.as_any().downcast_ref::<CPUProgram>().ok_or_else(foreign)?;
        arguments.set_grid(size, [0; 3]);
        for buffer in &arguments.buffers {
            let memory = buffer.memory.as_any().downcast_ref::<CPUMemory>().ok_or_else(foreign)?;
            arguments.slots[buffer.slot] = memory.pointer.as_ptr() as usize as u64 + buffer.offset;
        }

        let [width, height, depth] = size.map(u64::from);
        let too_large =
            || Error::Invalid(format!("a grid of {width} by {height} by {depth} has more than 2^64 invocations"));
        let rows = height * depth;
        let invocations = width.checked_mul(rows).ok_or_else(too_large)?;
        let threads = self.shared.pool.threads() as u64;
        let alone = program.steps.is_some_and(|steps| steps.saturating_mul(invocations) <= Self::ALONE);
        let piece = match alone {
            true => width,
            false => invocations.div_ceil(threads * Self::PIECES).clamp(1, width),
        };
        let pieces = width.div_ceil(piece);
        let tasks =
            usize::try_from(rows * pieces).map_err(|_| Error::Invalid("the grid has too many rows".to_owned()))?;

        let slots = arguments.slots.as_slice();
        let failure = Mutex::new(None);
        let _turn = self.shared.turn();
        let work = |task: usize| {
            let (row, start) = (task as u64 / pieces, task as u64 % pieces * piece);
            let (start, end) = (start as u32, (start + piece).min(width) as u32);
            let (y, z) = ((row % height) as u32, (row / height) as u32);
            // SAFETY: the caller vouches for the arguments, and the turn keeps
            // everything else from the memory.
            let outcome = unsafe { program.code.run(slots.as_ptr(), start, end, y, z) };
            if let Err(error) = outcome {
                failure.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(error);
            }
        };
        match alone {
            true => (0..tasks).for_each(work),
            false => self.shared.pool.run(tasks, work),
        }
        match failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn wait(&self) -> Result<()> {
        // Work is done when `run` returns.
        Ok(())
    }

    unsafe fn multiply(&self, product: MatrixProduct) -> Result<bool> {
        let place = |argument: &BufferArgument| {
            let memory = argument.memory.as_any().downcast_ref::<CPUMemory>();
            let memory = memory.ok_or_else(|| Error::Invalid("a buffer is of another backend".to_owned()))?;
            Ok(memory.part(argument.offset, 0)?.cast::<f32>())
        };
        let (a, b, c) = (place(&product.a)?, place(&product.b)?, place(&product.c)?);
        let [rows, inner, columns] = [product.rows, product.inner, product.columns].map(|size| size as usize);
        let _turn = self.shared.turn();
        // SAFETY: the caller vouches for the matrices, and the turn keeps everything
        // else from the memory.
        Ok(unsafe { multiply::Product { a, b, c, rows, inner, columns }.run(&self.shared.pool) })
    }
}

/// Memory of the host.
struct CPUMemory {
    /// The first byte, at a multiple of `ALIGN`.
    pointer: NonNull<u8>,
    bytes: usize,
    /// What the allocator gave, and for which layout.
    start: NonNull<u8>,
    layout: Layout,
    shared: Arc<Shared>,
}

// SAFETY: the memory is only reached through raw pointers, by kernels and by
// copies that hold the turn of the device.
unsafe impl Send for CPUMemory {}
// SAFETY: as above.
unsafe impl Sync for CPUMemory {}

impl CPUMemory {
    /// Enough for every scalar, and for the vectors of processors.
    const ALIGN: usize = 64;

    /// The address of `count` bytes at `offset`.
    fn part(&self, offset: u64, count: usize) -> Result<*mut u8> {
        let end = offset.checked_add(count as u64).filter(|end| *end <= self.bytes as u64);
        match end {
            // SAFETY: the bytes lie inside of the allocation.
            Some(_) => Ok(unsafe { self.pointer.as_ptr().add(offset as usize) }),
            None => Err(Error::Invalid(format!("{count} bytes at {offset} are outside of the memory"))),
        }
    }
}

impl Memory for CPUMemory {
    fn bytes(&self) -> u64 {
        self.bytes as u64
    }

    fn read(&self, offset: u64, data: &mut [u8]) -> Result<()> {
        let part = self.part(offset, data.len())?;
        let _turn = self.shared.turn();
        // SAFETY: `part` checked the range, and no kernel runs during the turn.
        unsafe { std::ptr::copy_nonoverlapping(part, data.as_mut_ptr(), data.len()) };
        Ok(())
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        let part = self.part(offset, data.len())?;
        let _turn = self.shared.turn();
        // SAFETY: as in `read`.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), part, data.len()) };
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for CPUMemory {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout, and freed once.
        unsafe { alloc::dealloc(self.start.as_ptr(), self.layout) };
    }
}

/// The code of a kernel for a processor.
enum CPUCode {
    /// Machine code that was compiled with the program.
    Row(RowFunction),
    /// Machine code that was made for this kernel while the program runs.
    #[cfg(feature = "jit")]
    Made(crate::compile::jit::Code),
    Steps(interpreter::Program),
}

impl CPUCode {
    /// # Safety
    ///
    /// As [`interpreter::Program::run`].
    unsafe fn run(&self, arguments: *const u64, start: u32, end: u32, y: u32, z: u32) -> Result<()> {
        match self {
            // SAFETY: the caller's promise.
            Self::Row(function) => unsafe { function(arguments, start, end, y, z) },
            // SAFETY: the caller's promise.
            #[cfg(feature = "jit")]
            Self::Made(code) => unsafe { code.function()(arguments, start, end, y, z) },
            // SAFETY: the caller's promise.
            Self::Steps(program) => unsafe { program.run(arguments, start, end, y, z) }?,
        }
        Ok(())
    }
}

/// A kernel as a processor runs it.
struct CPUProgram {
    code: CPUCode,
    /// The most statements that an invocation runs: see [`Kernel::steps`].
    steps: Option<u64>,
}

impl Program for CPUProgram {
    fn engine(&self) -> Engine {
        match self.code {
            CPUCode::Row(_) => Engine::Precompiled,
            #[cfg(feature = "jit")]
            CPUCode::Made(_) => Engine::JIT,
            CPUCode::Steps(_) => Engine::Interpreter,
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
