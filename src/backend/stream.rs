//! What CUDA and HIP have in common, which is nearly everything: memory with
//! addresses, streams of work and events in them.

use super::{Allocation, Backend, Command, GroupCount, Program, QueueObject};
use crate::buffer::MemoryLocation;
use crate::commands::Fence;
use crate::device::{BackendKind, DeviceInfo, Lock, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use crate::memory::MemoryStatus;
use libloading::Library;
use std::any::Any;
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr::{NonNull, null_mut};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Declares the functions of a driver and what each vendor calls them.
macro_rules! stream_functions {
    ($($field:ident: $cuda:literal, $hip:literal, ($($argument:ty),*);)*) => {
        /// The functions both drivers have with the same arguments.
        pub struct StreamFunctions {
            $(pub $field: unsafe extern "C" fn($($argument),*) -> c_int,)*
        }

        impl StreamFunctions {
            /// # Safety
            ///
            /// The library must be the driver of `kind`, and stay loaded.
            unsafe fn load(library: &Library, kind: BackendKind) -> std::result::Result<Self, libloading::Error> {
                Ok(Self {
                    $(
                        $field: {
                            let name: &str = if kind == BackendKind::CUDA { $cuda } else { $hip };
                            // SAFETY: the declaration follows the vendors'
                            // headers.
                            *unsafe { library.get(name.as_bytes()) }?
                        },
                    )*
                })
            }
        }
    };
}

stream_functions! {
    initialize: "cuInit", "hipInit", (c_uint);
    device_count: "cuDeviceGetCount", "hipGetDeviceCount", (*mut c_int);
    device_name: "cuDeviceGetName", "hipDeviceGetName", (*mut c_char, c_int, c_int);
    device_memory: "cuDeviceTotalMem_v2", "hipDeviceTotalMem", (*mut usize, c_int);
    memory_left: "cuMemGetInfo_v2", "hipMemGetInfo", (*mut usize, *mut usize);
    unload_module: "cuModuleUnload", "hipModuleUnload", (*mut c_void);
    find_function: "cuModuleGetFunction", "hipModuleGetFunction", (*mut *mut c_void, *mut c_void, *const c_char);
    allocate: "cuMemAlloc_v2", "hipMalloc", (*mut u64, usize);
    free: "cuMemFree_v2", "hipFree", (u64);
    allocate_host: "cuMemHostAlloc", "hipHostMalloc", (*mut *mut c_void, usize, c_uint);
    free_host: "cuMemFreeHost", "hipHostFree", (*mut c_void);
    host_address: "cuMemHostGetDevicePointer_v2", "hipHostGetDevicePointer", (*mut u64, *mut c_void, c_uint);
    register_host: "cuMemHostRegister_v2", "hipHostRegister", (*mut c_void, usize, c_uint);
    unregister_host: "cuMemHostUnregister", "hipHostUnregister", (*mut c_void);
    create_stream: "cuStreamCreate", "hipStreamCreateWithFlags", (*mut *mut c_void, c_uint);
    finish_stream: "cuStreamSynchronize", "hipStreamSynchronize", (*mut c_void);
    destroy_stream: "cuStreamDestroy_v2", "hipStreamDestroy", (*mut c_void);
    wait_in_stream: "cuStreamWaitEvent", "hipStreamWaitEvent", (*mut c_void, *mut c_void, c_uint);
    create_event: "cuEventCreate", "hipEventCreateWithFlags", (*mut *mut c_void, c_uint);
    destroy_event: "cuEventDestroy_v2", "hipEventDestroy", (*mut c_void);
    record_event: "cuEventRecord", "hipEventRecord", (*mut c_void, *mut c_void);
    query_event: "cuEventQuery", "hipEventQuery", (*mut c_void);
    fill: "cuMemsetD32Async", "hipMemsetD32Async", (u64, c_uint, usize, *mut c_void);
    launch: "cuLaunchKernel", "hipModuleLaunchKernel", (*mut c_void, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
        c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void);
}

/// The functions the drivers disagree about.
pub enum VendorFunctions {
    CUDA {
        set_context: unsafe extern "C" fn(*mut c_void) -> c_int,
        copy: unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> c_int,
        message: unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int,
        load_module:
            unsafe extern "C" fn(*mut *mut c_void, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> c_int,
    },
    HIP {
        set_device: unsafe extern "C" fn(c_int) -> c_int,
        copy: unsafe extern "C" fn(u64, u64, usize, c_int, *mut c_void) -> c_int,
        message: unsafe extern "C" fn(c_int) -> *const c_char,
        load_module: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int,
    },
}

/// A loaded driver.
pub struct StreamDriver {
    pub kind: BackendKind,
    pub library: &'static Library,
    pub functions: StreamFunctions,
    vendor: VendorFunctions,
}

impl StreamDriver {
    const OUT_OF_MEMORY: c_int = 2;
    const NOT_READY: c_int = 600;

    /// The first of these libraries of a vendor that is there. `what` it is
    /// goes into the error. It is never unloaded: drivers have threads of
    /// their own.
    pub fn library(what: &str, names: &[&str]) -> Result<&'static Library> {
        let mut result = Err(Error::Unavailable(format!("no {what}")));
        for name in names {
            // SAFETY: the vendors' libraries can be loaded at any time.
            match unsafe { Library::new(*name) } {
                Ok(library) => return Ok(Box::leak(Box::new(library))),
                Err(error) => result = Err(Error::Unavailable(format!("no {what}: {error}"))),
            }
        }
        result
    }

    /// The first library that is there, with every function Mibri uses.
    pub fn load(kind: BackendKind, names: &[&str]) -> Result<Self> {
        let missing = |error: libloading::Error| Error::Unavailable(format!("no {kind} driver: {error}"));
        let library = Self::library(&format!("{kind} driver"), names)?;
        // SAFETY: the declarations follow the vendors' headers.
        let vendor = unsafe {
            if kind == BackendKind::CUDA {
                VendorFunctions::CUDA {
                    set_context: *library.get(b"cuCtxSetCurrent").map_err(missing)?,
                    copy: *library.get(b"cuMemcpyAsync").map_err(missing)?,
                    message: *library.get(b"cuGetErrorString").map_err(missing)?,
                    load_module: *library.get(b"cuModuleLoadDataEx").map_err(missing)?,
                }
            } else {
                VendorFunctions::HIP {
                    set_device: *library.get(b"hipSetDevice").map_err(missing)?,
                    copy: *library.get(b"hipMemcpyAsync").map_err(missing)?,
                    message: *library.get(b"hipGetErrorString").map_err(missing)?,
                    load_module: *library.get(b"hipModuleLoadData").map_err(missing)?,
                }
            }
        };
        // SAFETY: the library is the driver of this kind and never unloaded.
        let functions = unsafe { StreamFunctions::load(library, kind) }.map_err(missing)?;
        let driver = Self { kind, library, functions, vendor };
        // SAFETY: zero is the only flag there is.
        driver.check(unsafe { (driver.functions.initialize)(0) })?;
        Ok(driver)
    }

    /// Turns the result of a function into an error with the driver's words.
    pub fn check(&self, code: c_int) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: both functions give a constant string for any number.
        let message = unsafe {
            let text = match &self.vendor {
                VendorFunctions::CUDA { message, .. } => {
                    let mut text = std::ptr::null();
                    message(code, &mut text);
                    text
                }
                VendorFunctions::HIP { message, .. } => message(code),
            };
            if text.is_null() { "unknown error".into() } else { CStr::from_ptr(text).to_string_lossy() }
        };
        Err(Error::Driver { backend: self.kind, message: format!("{message} ({code})") })
    }

    /// Loads a module, and says what CUDA's assembler finds wrong with it.
    ///
    /// # Safety
    ///
    /// The code must be a whole module and, if it is text, end with a zero.
    unsafe fn load_module(&self, module: &mut *mut c_void, code: &[u8]) -> Result<()> {
        const ERROR_LOG: c_int = 5;
        const ERROR_LOG_SIZE: c_int = 6;
        let code = code.as_ptr().cast();
        match &self.vendor {
            // SAFETY: up to the caller.
            VendorFunctions::HIP { load_module, .. } => self.check(unsafe { load_module(module, code) }),
            VendorFunctions::CUDA { load_module, .. } => {
                let mut log = vec![0u8; 8192];
                let mut names = [ERROR_LOG, ERROR_LOG_SIZE];
                // The driver takes numbers as pointers.
                let mut values = [log.as_mut_ptr().cast::<c_void>(), std::ptr::without_provenance_mut(log.len() - 1)];
                // SAFETY: as above; the log has the size the driver is told,
                // and one more byte that stays zero.
                let result = unsafe { load_module(module, code, 2, names.as_mut_ptr(), values.as_mut_ptr()) };
                self.check(result).map_err(|error| {
                    let text = CStr::from_bytes_until_nul(&log).unwrap_or_default().to_string_lossy();
                    Error::Driver { backend: self.kind, message: format!("{error}\n{text}") }
                })
            }
        }
    }

    pub fn device_count(&self) -> usize {
        let mut count = 0;
        // SAFETY: writes one number.
        let code = unsafe { (self.functions.device_count)(&mut count) };
        if code == 0 { count.max(0) as usize } else { 0 }
    }

    pub fn device_name(&self, device: usize) -> Result<String> {
        let mut name = [0 as c_char; 256];
        // SAFETY: writes no more than the size it is given.
        self.check(unsafe { (self.functions.device_name)(name.as_mut_ptr(), 256, device as c_int) })?;
        name[255] = 0;
        // SAFETY: the last byte is zero.
        Ok(unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned())
    }

    pub fn device_memory(&self, device: usize) -> Result<u64> {
        let mut bytes = 0;
        // SAFETY: writes one number.
        self.check(unsafe { (self.functions.device_memory)(&mut bytes, device as c_int) })?;
        Ok(bytes as u64)
    }
}

/// One device of a driver.
struct StreamDevice {
    driver: &'static StreamDriver,
    index: c_int,
    /// CUDA's context; HIP has one for each device by itself.
    context: *mut c_void,
}

// SAFETY: contexts can be used from any thread.
unsafe impl Send for StreamDevice {}
// SAFETY: as above.
unsafe impl Sync for StreamDevice {}

impl StreamDevice {
    /// Makes this device the one the calling thread works with, and gives the
    /// functions to do so.
    fn functions(&self) -> Result<&'static StreamFunctions> {
        // SAFETY: the context and the device exist.
        self.driver.check(unsafe {
            match &self.driver.vendor {
                VendorFunctions::CUDA { set_context, .. } => set_context(self.context),
                VendorFunctions::HIP { set_device, .. } => set_device(self.index),
            }
        })?;
        Ok(&self.driver.functions)
    }

    fn check(&self, code: c_int) -> Result<()> {
        self.driver.check(code)
    }

    /// # Safety
    ///
    /// Both ranges must exist until the stream has done the copy.
    unsafe fn copy(&self, to: u64, from: u64, size: u64, stream: *mut c_void) -> Result<()> {
        const DEFAULT: c_int = 4;
        // SAFETY: up to the caller.
        self.check(unsafe {
            match &self.driver.vendor {
                VendorFunctions::CUDA { copy, .. } => copy(to, from, size as usize, stream),
                VendorFunctions::HIP { copy, .. } => copy(to, from, size as usize, DEFAULT, stream),
            }
        })
    }
}

enum Origin {
    Device,
    Host,
    Imported,
}

struct StreamAllocation {
    device: Arc<StreamDevice>,
    address: u64,
    mapped: Option<NonNull<u8>>,
    size: u64,
    location: MemoryLocation,
    origin: Origin,
}

// SAFETY: plain memory; who may touch it when is up to the frontend.
unsafe impl Send for StreamAllocation {}
// SAFETY: as above.
unsafe impl Sync for StreamAllocation {}

impl Allocation for StreamAllocation {
    fn address(&self) -> u64 {
        self.address
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn mapped(&self) -> Option<NonNull<u8>> {
        self.mapped
    }

    fn location(&self) -> MemoryLocation {
        self.location
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for StreamAllocation {
    fn drop(&mut self) {
        // Memory that cannot be freed is lost, but nothing breaks.
        let Ok(functions) = self.device.functions() else { return };
        let host = self.mapped.map_or(null_mut(), |p| p.as_ptr().cast());
        // SAFETY: this is the only owner, and the frontend dropped it after
        // all work that uses it.
        unsafe {
            match self.origin {
                Origin::Device => (functions.free)(self.address),
                Origin::Host => (functions.free_host)(host),
                Origin::Imported => (functions.unregister_host)(host),
            }
        };
    }
}

struct StreamProgram {
    device: Arc<StreamDevice>,
    module: *mut c_void,
    function: *mut c_void,
}

// SAFETY: modules can be used from any thread.
unsafe impl Send for StreamProgram {}
// SAFETY: as above.
unsafe impl Sync for StreamProgram {}

impl Program for StreamProgram {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for StreamProgram {
    fn drop(&mut self) {
        if let Ok(functions) = self.device.functions() {
            // SAFETY: the frontend drops programs after the work that runs them.
            unsafe { (functions.unload_module)(self.module) };
        }
    }
}

/// Turns kernels into something the driver can load.
pub trait StreamCompiler: Send + Sync {
    /// The code of a module whose entry point is called
    /// [`Self::ENTRY`](StreamCompiler::entry). If it has to be `fresh`, none
    /// that was kept from before.
    fn compile(&self, kernel: &Kernel, fresh: bool) -> Result<Vec<u8>>;
    fn entry(&self) -> &'static str;
}

pub struct StreamBackend {
    device: Arc<StreamDevice>,
    compiler: Box<dyn StreamCompiler>,
    info: DeviceInfo,
    target: Target,
    max_workgroup: [u32; 3],
}

impl StreamBackend {
    /// `context` is CUDA's context of the device, and null for HIP.
    pub fn new(
        driver: &'static StreamDriver,
        context: *mut c_void,
        compiler: Box<dyn StreamCompiler>,
        info: DeviceInfo,
        target: Target,
        max_workgroup: [u32; 3],
    ) -> Self {
        let device = Arc::new(StreamDevice { driver, index: info.index as c_int, context });
        Self { device, compiler, info, target, max_workgroup }
    }
}

impl Backend for StreamBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>> {
        const MAPPED: c_uint = 2;
        const WRITE_COMBINED: c_uint = 4;
        let functions = self.device.functions()?;
        let allocate = |code: c_int| match code {
            StreamDriver::OUT_OF_MEMORY => Err(Error::OutOfMemory { bytes: size }),
            code => self.device.check(code),
        };
        let bytes = usize::try_from(size).map_err(|_| Error::OutOfMemory { bytes: size })?;
        let mut address = 0;
        let mut mapped = None;
        // SAFETY: the functions write one address each.
        unsafe {
            if location == MemoryLocation::Device {
                allocate((functions.allocate)(&mut address, bytes))?;
            } else {
                let flags = if location == MemoryLocation::HostWrite { MAPPED | WRITE_COMBINED } else { MAPPED };
                let mut host = null_mut();
                allocate((functions.allocate_host)(&mut host, bytes, flags))?;
                mapped = NonNull::new(host.cast());
                let found = self.device.check((functions.host_address)(&mut address, host, 0));
                if let Err(error) = found {
                    (functions.free_host)(host);
                    return Err(error);
                }
            }
        }
        let origin = if location == MemoryLocation::Device { Origin::Device } else { Origin::Host };
        Ok(Arc::new(StreamAllocation { device: self.device.clone(), address, mapped, size, location, origin }))
    }

    unsafe fn import(&self, pointer: NonNull<u8>, size: u64) -> Result<Arc<dyn Allocation>> {
        const MAPPED: c_uint = 2;
        let functions = self.device.functions()?;
        let host = pointer.as_ptr().cast();
        let mut address = 0;
        // SAFETY: the memory is valid as the caller says.
        unsafe {
            self.device.check((functions.register_host)(host, size as usize, MAPPED))?;
            if let Err(error) = self.device.check((functions.host_address)(&mut address, host, 0)) {
                (functions.unregister_host)(host);
                return Err(error);
            }
        }
        Ok(Arc::new(StreamAllocation {
            device: self.device.clone(),
            address,
            mapped: Some(pointer),
            size,
            location: MemoryLocation::HostRead,
            origin: Origin::Imported,
        }))
    }

    fn memory(&self) -> Result<MemoryStatus> {
        let functions = self.device.functions()?;
        let (mut available, mut total) = (0, 0);
        // SAFETY: writes two numbers.
        self.device.check(unsafe { (functions.memory_left)(&mut available, &mut total) })?;
        Ok(MemoryStatus { total: total as u64, available: available as u64 })
    }

    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>> {
        let failed = |error: Error| Error::Compile {
            backend: self.info.backend,
            kernel: kernel.name.clone(),
            message: error.to_string(),
        };
        if kernel.workgroup.iter().zip(self.max_workgroup).any(|(size, most)| *size > most) {
            let (size, most) = (kernel.workgroup, self.max_workgroup);
            return Err(Error::Kernel(format!("{}: a workgroup of {size:?}; the device allows {most:?}", kernel.name)));
        }
        let entry = CString::new(self.compiler.entry()).map_err(|e| Error::Kernel(e.to_string()))?;
        let functions = self.device.functions()?;
        let load = |code: Vec<u8>| {
            let mut module = null_mut();
            // SAFETY: the code is complete and, if it is text, ends with a zero.
            unsafe { self.device.driver.load_module(&mut module, &code) }.map(|()| module)
        };
        let module = match load(self.compiler.compile(kernel, false)?) {
            Ok(module) => module,
            // Code that was kept may no longer suit the driver.
            Err(_) => load(self.compiler.compile(kernel, true)?).map_err(failed)?,
        };
        let mut program = StreamProgram { device: self.device.clone(), module, function: null_mut() };
        // SAFETY: the module was just loaded.
        let code = unsafe { (functions.find_function)(&mut program.function, module, entry.as_ptr()) };
        self.device.check(code).map_err(failed)?;
        Ok(Arc::new(program))
    }

    fn queue(&self, _kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        let functions = self.device.functions()?;
        let mut stream = null_mut();
        // SAFETY: writes one pointer.
        self.device.check(unsafe { (functions.create_stream)(&mut stream, 0) })?;
        let state = Mutex::new(StreamState { last: 0, done: 0, running: VecDeque::new() });
        Ok(Arc::new(StreamQueue { device: self.device.clone(), stream, state, groups: Mutex::default() }))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A point in a stream.
struct Event {
    device: Arc<StreamDevice>,
    event: *mut c_void,
}

// SAFETY: events can be used from any thread.
unsafe impl Send for Event {}
// SAFETY: as above.
unsafe impl Sync for Event {}

impl Event {
    fn new(device: &Arc<StreamDevice>) -> Result<Self> {
        const DISABLE_TIMING: c_uint = 2;
        let mut event = null_mut();
        // SAFETY: writes one pointer.
        device.check(unsafe { (device.functions()?.create_event)(&mut event, DISABLE_TIMING) })?;
        Ok(Self { device: device.clone(), event })
    }

    fn is_done(&self) -> Result<bool> {
        // SAFETY: the event was recorded.
        match unsafe { (self.device.functions()?.query_event)(self.event) } {
            StreamDriver::NOT_READY => Ok(false),
            code => self.device.check(code).map(|()| true),
        }
    }

    /// Waits until it is done, or gives [`Error::Timeout`] at the deadline.
    ///
    /// The drivers' own functions keep a processor busy all the time, HIP's
    /// even for events that are made to block. This one does so only as long
    /// as falling asleep would take much of the time that short work takes.
    /// Then it sleeps for a part of the time that has passed, so that long work
    /// is noticed late by that part at most.
    fn wait(&self, deadline: Option<Instant>) -> Result<()> {
        const AWAKE: Duration = Duration::from_micros(500);
        const LONGEST: Duration = Duration::from_millis(1);
        let start = Instant::now();
        while !self.is_done()? {
            let now = Instant::now();
            if deadline.is_some_and(|deadline| now >= deadline) {
                return Err(Error::Timeout);
            }
            let passed = now - start;
            if passed < AWAKE {
                std::hint::spin_loop();
            } else {
                std::thread::sleep((passed / 16).min(LONGEST));
            }
        }
        Ok(())
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Ok(functions) = self.device.functions() {
            // SAFETY: nothing else has the event; the driver keeps what is
            // still in a stream.
            unsafe { (functions.destroy_event)(self.event) };
        }
    }
}

/// Memory of the host that the driver copies to directly.
struct HostMemory {
    device: Arc<StreamDevice>,
    pointer: *mut c_void,
}

impl HostMemory {
    fn new(device: &Arc<StreamDevice>, size: usize) -> Result<Self> {
        let mut pointer = null_mut();
        // SAFETY: writes one pointer.
        device.check(unsafe { (device.functions()?.allocate_host)(&mut pointer, size, 0) })?;
        Ok(Self { device: device.clone(), pointer })
    }
}

impl Drop for HostMemory {
    fn drop(&mut self) {
        if let Ok(functions) = self.device.functions() {
            // SAFETY: the owner has waited for the copies to it.
            unsafe { (functions.free_host)(self.pointer) };
        }
    }
}

struct StreamState {
    last: u64,
    /// Everything up to this submission is done.
    done: u64,
    running: VecDeque<(u64, Arc<Event>)>,
}

struct StreamQueue {
    device: Arc<StreamDevice>,
    stream: *mut c_void,
    state: Mutex<StreamState>,
    /// Where the sizes of indirect dispatches are read, once there is one.
    groups: Mutex<Option<HostMemory>>,
}

// SAFETY: streams can be used from any thread.
unsafe impl Send for StreamQueue {}
// SAFETY: as above.
unsafe impl Sync for StreamQueue {}

impl StreamQueue {
    /// The event at the end of a submission, unless it is known to be done.
    fn event(&self, submission: u64) -> Option<Arc<Event>> {
        let state = Lock::get(&self.state);
        state.running.iter().find(|(number, _)| *number == submission).map(|(_, event)| event.clone())
    }

    fn finish(&self, submission: u64) {
        let mut state = Lock::get(&self.state);
        state.done = state.done.max(submission);
        let done = state.done;
        while state.running.front().is_some_and(|(number, _)| *number <= done) {
            state.running.pop_front();
        }
    }

    fn mark(&self) -> Result<Event> {
        let event = Event::new(&self.device)?;
        // SAFETY: the event and the stream exist.
        self.device.check(unsafe { (self.device.functions()?.record_event)(event.event, self.stream) })?;
        Ok(event)
    }

    /// The numbers of an indirect dispatch, once everything before is done:
    /// these drivers take them from the host only.
    fn read_groups(&self, memory: &Arc<dyn Allocation>, offset: u64) -> Result<[u32; 3]> {
        let mut groups = Lock::get(&self.groups);
        let host = match &mut *groups {
            Some(host) => host,
            none => none.insert(HostMemory::new(&self.device, 12)?),
        };
        // SAFETY: the memory has room for the three numbers, and the frontend
        // checked that they exist. One thread submits at a time, and when this
        // returns the copy is done, or the driver has given up.
        unsafe {
            self.device.copy(host.pointer as u64, memory.address() + offset, 12, self.stream)?;
            self.mark()?.wait(None)?;
            Ok(std::ptr::read(host.pointer.cast()))
        }
    }

    fn run(&self, command: &Command) -> Result<()> {
        let functions = self.device.functions()?;
        let failed = |message: &str| Error::Driver { backend: self.device.driver.kind, message: message.to_owned() };
        match command {
            // A stream does one thing after the other.
            Command::Barrier => Ok(()),
            Command::Dispatch { program, arguments, workgroup, groups, .. } => {
                let Some(program) = program.as_any().downcast_ref::<StreamProgram>() else {
                    return Err(failed("a program of another backend"));
                };
                let [x, y, z] = match groups {
                    GroupCount::Direct(groups) => *groups,
                    GroupCount::Indirect(memory, offset) => self.read_groups(memory, *offset)?,
                };
                if [x, y, z].contains(&0) {
                    return Ok(());
                }
                // The driver reads the block as the one parameter of the
                // kernel, which has the alignment of 16 bytes.
                let mut words = vec![0u128; arguments.len().div_ceil(16)];
                bytemuck::cast_slice_mut::<u128, u8>(&mut words)[..arguments.len()].copy_from_slice(arguments);
                let mut parameters = [words.as_ptr().cast_mut().cast::<c_void>()];
                let [width, height, depth] = *workgroup;
                // SAFETY: the block has the size the kernel was built for,
                // which the frontend checked. The driver copies it.
                self.device.check(unsafe {
                    (functions.launch)(
                        program.function,
                        x,
                        y,
                        z,
                        width,
                        height,
                        depth,
                        0,
                        self.stream,
                        parameters.as_mut_ptr(),
                        null_mut(),
                    )
                })
            }
            Command::Copy { from, to, size } => {
                // SAFETY: the frontend checked the ranges and keeps the memory.
                unsafe { self.device.copy(to.0.address() + to.1, from.0.address() + from.1, *size, self.stream) }
            }
            Command::Fill { memory, offset, size, value } => {
                let (start, count) = (memory.address() + offset, (size / 4) as usize);
                // SAFETY: as above.
                self.device.check(unsafe { (functions.fill)(start, *value, count, self.stream) })
            }
            Command::CopyToTexture { .. } | Command::CopyFromTexture { .. } | Command::Render(_) => {
                Err(failed("textures are plain memory here"))
            }
        }
    }
}

impl QueueObject for StreamQueue {
    unsafe fn submit(&self, commands: Arc<Vec<Command>>, waits: &[Fence]) -> Result<u64> {
        for fence in waits {
            match fence.queue.as_any().downcast_ref::<Self>() {
                // Events mean nothing to the driver of another vendor.
                Some(other) if std::ptr::eq(other.device.driver, self.device.driver) => {
                    if let Some(event) = other.event(fence.submission) {
                        let functions = self.device.functions()?;
                        // SAFETY: the event was recorded.
                        self.device.check(unsafe { (functions.wait_in_stream)(self.stream, event.event, 0) })?;
                    }
                }
                _ => fence.wait()?,
            }
        }
        // One submission at a time, so that their commands do not mix.
        let mut state = Lock::get(&self.state);
        let result = commands.iter().try_for_each(|command| self.run(command)).and_then(|()| self.mark());
        let event = match result {
            Ok(event) => event,
            Err(error) => {
                // What did start uses resources that are freed after this. If
                // waiting fails, too, the driver has given up on the device.
                if let Ok(functions) = self.device.functions() {
                    // SAFETY: the stream exists.
                    unsafe { (functions.finish_stream)(self.stream) };
                }
                return Err(error);
            }
        };
        state.last += 1;
        let submission = state.last;
        state.running.push_back((submission, Arc::new(event)));
        Ok(submission)
    }

    fn is_done(&self, submission: u64) -> Result<bool> {
        let Some(event) = self.event(submission) else { return Ok(true) };
        let done = event.is_done()?;
        if done {
            self.finish(submission);
        }
        Ok(done)
    }

    fn wait(&self, submission: u64, timeout: Option<Duration>) -> Result<()> {
        let Some(event) = self.event(submission) else { return Ok(()) };
        event.wait(timeout.and_then(|timeout| Instant::now().checked_add(timeout)))?;
        self.finish(submission);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for StreamQueue {
    fn drop(&mut self) {
        if let Ok(functions) = self.device.functions() {
            // SAFETY: the frontend waited for the work of the queue.
            unsafe { (functions.destroy_stream)(self.stream) };
        }
    }
}
