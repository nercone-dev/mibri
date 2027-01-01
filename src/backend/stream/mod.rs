//! What CUDA and HIP have in common, which is nearly everything: their drivers
//! have the same functions under other names.

mod driver;
mod queue;

pub(super) use driver::{Driver, Names, Vendor};

use super::{Arguments, Backend, BufferArgument, Memory, Program};
use crate::device::{DeviceInfo, DeviceOptions, Engine, Engines};
use crate::error::{Error, Result};
use crate::ir::{Fingerprint, Kernel, Target};
use crate::precompile::{Code, Precompiled};
use queue::{Block, Queue};
use std::any::Any;
use std::ffi::{CString, c_int, c_void};
use std::ptr::null_mut;
use std::sync::Arc;

/// A GPU as a device, through the driver of its vendor.
pub struct StreamBackend {
    info: DeviceInfo,
    target: Target,
    engines: Engines,
    precompiled: Vec<&'static Precompiled>,
    queue: Arc<Queue>,
    /// What machine code for the device is found by.
    machine: Option<String>,
}

impl StreamBackend {
    /// The most invocations of a block. NVIDIA's GPUs have room for as many
    /// whatever registers a kernel needs, and AMD's drivers take no larger ones
    /// unasked.
    const BLOCK: u32 = 256;

    /// The most blocks along one direction of one launch, which is NVIDIA's limit
    /// for y and z. Longer grids are run in pieces.
    const BLOCKS: u32 = 65535;

    /// Opens a device that the driver lists. Its queue is shared with all others in
    /// the process that opened it.
    pub(super) fn open(driver: &'static Driver, info: &DeviceInfo, options: DeviceOptions) -> Result<Self> {
        if !driver.list().contains(info) {
            return Err(Error::Unavailable(format!("{} has no device {}: {}", driver.kind, info.index, info.name)));
        }
        let device = driver.device(info.index)?;
        Ok(Self {
            machine: driver.vendor.machine(device),
            info: info.clone(),
            // (Every GPU that these drivers support has both.)
            target: Target::gpu(true, true),
            engines: options.engines,
            precompiled: options.precompiled,
            queue: driver.queue(device, info.memory)?,
        })
    }

    /// The most invocations that a block has along each axis. (NVIDIA allows no more
    /// than 64 along z.)
    const LONGEST: [u32; 3] = [1024, 1024, 64];

    /// The size of the blocks that a grid is run in: along x as many invocations as
    /// a block can have, then along y and z what is left of them. No block has more
    /// than it needs, so that few invocations lie beyond the grid.
    fn block(size: [u32; 3], most: u32) -> [u32; 3] {
        let mut left = most.max(1);
        std::array::from_fn(|axis| {
            let (length, room) = (size[axis], left.min(Self::LONGEST[axis]));
            let block = length.div_ceil(length.div_ceil(room).max(1)).max(1);
            left /= block;
            left = left.max(1);
            block
        })
    }

    /// The pieces that an axis of `length` invocations is run in, with blocks of
    /// `block`: where each begins, and how many blocks it has.
    fn pieces(length: u32, block: u32) -> impl Iterator<Item = (u32, u32)> + Clone {
        let piece = block * Self::BLOCKS;
        (0..length).step_by(piece as usize).map(move |start| (start, (length - start).min(piece).div_ceil(block)))
    }
}

impl Backend for StreamBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn allocate(&self, bytes: u64) -> Result<Arc<dyn Memory>> {
        let mut state = self.queue.lock()?;
        let block = self.queue.take(&mut state, bytes)?;
        // (`memory` locks the queue again, if it is dropped because of an error.)
        drop(state);
        let memory = StreamMemory { queue: self.queue.clone(), block, bytes };
        self.queue.clear(&memory.block)?;
        Ok(Arc::new(memory))
    }

    fn compile(&self, kernel: Kernel) -> Result<Arc<dyn Program>> {
        let vendor = &self.queue.driver.vendor;
        let mut refusals = Vec::new();
        if self.engines.precompiled {
            let find = |fingerprint: &Fingerprint| {
                self.precompiled.iter().find_map(|precompiled| precompiled.find(fingerprint))
            };
            let machine = self.machine.as_ref().and_then(|format| find(&Fingerprint::of(&kernel, format)));
            // (Code that the driver does not take, as after an update, is passed over.)
            if let Some(Code::Bytes(code)) = machine
                && let Ok(program) = StreamProgram::new(&self.queue, code.to_vec(), Engine::Precompiled)
            {
                return Ok(Arc::new(program));
            }
            let fingerprint = vendor.format().fingerprint(&kernel);
            match find(&fingerprint) {
                Some(Code::Bytes(text)) => {
                    let text = String::from_utf8_lossy(text).into_owned();
                    match StreamProgram::compile(&self.queue, text, Engine::Precompiled) {
                        Err(Error::Compile(reason)) => {
                            refusals.push(format!("the driver refused what was compiled with the program: {reason}"))
                        }
                        result => return Ok(Arc::new(result?)),
                    }
                }
                _ => refusals.push(format!("it was not compiled with the program (fingerprint {fingerprint})")),
            }
        }
        if self.engines.jit {
            match vendor.write(&kernel).and_then(|text| StreamProgram::compile(&self.queue, text, Engine::JIT)) {
                Err(Error::Compile(reason)) => refusals.push(reason),
                result => return Ok(Arc::new(result?)),
            }
        } else {
            refusals
                .push("the device may compile nothing while the program runs, and a GPU interprets nothing".to_owned());
        }
        Err(Error::Compile(refusals.join("; ")))
    }

    unsafe fn run(&self, program: &Arc<dyn Program>, mut arguments: Arguments, size: [u32; 3]) -> Result<()> {
        let foreign = || Error::Invalid("the program is of another backend or device".to_owned());
        let program = program.as_any().downcast_ref::<StreamProgram>();
        let program = program.filter(|program| Arc::ptr_eq(&program.queue, &self.queue)).ok_or_else(foreign)?;
        if arguments.slots.len() < Kernel::HEADER as usize {
            return Err(Error::Invalid("the arguments have no header".to_owned()));
        }
        for buffer in &arguments.buffers {
            let address = StreamMemory::address(buffer, &self.queue)?;
            let slot = arguments.slots.get_mut(buffer.slot);
            *slot.ok_or_else(|| Error::Invalid("a buffer has no slot".to_owned()))? = address;
        }
        let block = Self::block(size, program.block);
        let bytes = size_of_val(arguments.slots.as_slice());
        let mut state = self.queue.lock()?;
        // Arguments that are more than a parameter can hold lie in a block of the
        // device. The order of the work lets all pieces use the same one.
        let own = match bytes > self.queue.driver.vendor.parameter() {
            true => Some(self.queue.take(&mut state, bytes as u64)?),
            false => None,
        };
        let mut launch = || -> Result<()> {
            for (z, depth) in Self::pieces(size[2], block[2]) {
                for (y, height) in Self::pieces(size[1], block[1]) {
                    for (x, width) in Self::pieces(size[0], block[0]) {
                        arguments.set_grid(size, [x, y, z]);
                        let slots = arguments.slots.as_ptr();
                        let parameter: *const c_void = match &own {
                            Some(own) => {
                                // SAFETY: the slots are numbers, whose bytes are all
                                // set, and the block has room for them.
                                unsafe {
                                    let slots = std::slice::from_raw_parts(slots.cast::<u8>(), bytes);
                                    self.queue.write(&mut state, own.address, slots)?;
                                }
                                (&raw const own.address).cast()
                            }
                            None => slots.cast(),
                        };
                        // SAFETY: the function belongs to a program of this queue,
                        // and `arguments` holds the memory that the kernel reaches,
                        // as the caller says. The parameter is what the vendor's
                        // kernels take for so many bytes.
                        unsafe { self.queue.launch(program.function, [width, height, depth], block, parameter)? };
                    }
                }
            }
            Ok(())
        };
        let launched = launch();
        if let Some(own) = own {
            self.queue.give(&mut state, own)?;
        }
        launched
    }

    fn wait(&self) -> Result<()> {
        // Nothing runs afterwards, so this is the time to give memory back.
        self.queue.trim(&mut *self.queue.lock()?)
    }
}

/// Memory of a GPU.
struct StreamMemory {
    queue: Arc<Queue>,
    block: Block,
    /// What was asked for; the block may be larger.
    bytes: u64,
}

impl StreamMemory {
    /// The address of an argument.
    fn address(argument: &BufferArgument, queue: &Arc<Queue>) -> Result<u64> {
        let memory = argument.memory.as_any().downcast_ref::<Self>();
        let memory = memory.filter(|memory| Arc::ptr_eq(&memory.queue, queue));
        let memory = memory.ok_or_else(|| Error::Invalid("a buffer is of another backend or device".to_owned()))?;
        memory.part(argument.offset, 0)
    }

    /// The address of `count` bytes at `offset`.
    fn part(&self, offset: u64, count: usize) -> Result<u64> {
        match offset.checked_add(count as u64).filter(|end| *end <= self.bytes) {
            Some(_) => Ok(self.block.address + offset),
            None => Err(Error::Invalid(format!("{count} bytes at {offset} are outside of the memory"))),
        }
    }
}

impl Memory for StreamMemory {
    fn bytes(&self) -> u64 {
        self.bytes
    }

    fn read(&self, offset: u64, data: &mut [u8]) -> Result<()> {
        let address = self.part(offset, data.len())?;
        // SAFETY: `part` checked the range.
        unsafe { self.queue.read(&mut *self.queue.lock()?, address, data) }
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        let address = self.part(offset, data.len())?;
        // SAFETY: as in `read`.
        unsafe { self.queue.write(&mut *self.queue.lock()?, address, data) }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for StreamMemory {
    fn drop(&mut self) {
        // (An error is one of the device, which the next who uses it gets, too.)
        if let Ok(mut state) = self.queue.lock() {
            let _ = self.queue.give(&mut state, self.block);
        }
    }
}

/// A kernel as a module of the driver.
struct StreamProgram {
    queue: Arc<Queue>,
    module: *mut c_void,
    function: *mut c_void,
    engine: Engine,
    /// The most invocations of a block.
    block: u32,
    /// What the module was loaded from, which HIP goes on reading.
    _code: Vec<u8>,
}

// SAFETY: modules and their functions can be used from every thread.
unsafe impl Send for StreamProgram {}
// SAFETY: as above.
unsafe impl Sync for StreamProgram {}

impl StreamProgram {
    /// The number of the attribute of a function that says how many invocations a
    /// block of it can have.
    const MOST_IN_BLOCK: c_int = 0;

    /// Lets the driver compile the text of a kernel.
    fn compile(queue: &Arc<Queue>, text: String, engine: Engine) -> Result<Self> {
        queue.enter()?;
        Self::new(queue, queue.driver.vendor.assemble(text)?, engine)
    }

    /// Loads the code of a kernel.
    fn new(queue: &Arc<Queue>, code: Vec<u8>, engine: Engine) -> Result<Self> {
        let driver = queue.driver;
        queue.enter()?;
        // SAFETY: the device was entered above. The program keeps the code for as
        // long as the module.
        let module = queue.judge(unsafe { driver.load_module(&code) })?;
        // (`drop` unloads the module, if the rest fails.)
        let mut program = Self { queue: queue.clone(), module, function: null_mut(), engine, block: 0, _code: code };
        let name = CString::new(driver.vendor.entry()).expect("the name has no zero");
        let refused = |error: Error| Error::Compile(error.to_string());
        let mut most = 0;
        // SAFETY: the module is loaded; each writes one pointer or number.
        unsafe {
            let found = (driver.functions.module_function)(&mut program.function, module, name.as_ptr());
            driver.check(found, "finding the function of a kernel").map_err(refused)?;
            let asked = (driver.functions.function_attribute)(&mut most, Self::MOST_IN_BLOCK, program.function);
            driver.check(asked, "asking for the size of blocks").map_err(refused)?;
        }
        program.block = (most.max(1) as u32).min(StreamBackend::BLOCK);
        Ok(program)
    }
}

impl Program for StreamProgram {
    fn engine(&self) -> Engine {
        self.engine
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for StreamProgram {
    fn drop(&mut self) {
        let Ok(mut state) = self.queue.lock() else { return };
        if self.queue.finish(&mut state).is_ok() {
            // SAFETY: the work that ran the module is done.
            unsafe { (self.queue.driver.functions.unload_module)(self.module) };
        }
    }
}
