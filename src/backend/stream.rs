//! What CUDA and HIP have in common, which is nearly everything: memory with
//! addresses, streams of work and events in them.

use super::{Allocation, Backend, Command, GroupCount, Program, QueueObject};
use crate::buffer::MemoryLocation;
use crate::commands::Fence;
use crate::device::{BackendKind, DeviceInfo, Lock, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use crate::library::Library;
use crate::memory::MemoryStatus;
use crate::precompile::{Format, Profile};
use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr::{NonNull, null_mut};
use std::sync::{Arc, Condvar, Mutex, PoisonError, RwLock};
use std::thread::JoinHandle;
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
            unsafe fn load(library: &Library, kind: BackendKind) -> std::result::Result<Self, String> {
                Ok(Self {
                    $(
                        $field: {
                            let name: &CStr = if kind == BackendKind::CUDA { $cuda } else { $hip };
                            // SAFETY: the declaration follows the vendors'
                            // headers.
                            unsafe { library.get(name) }?
                        },
                    )*
                })
            }
        }
    };
}

stream_functions! {
    initialize: c"cuInit", c"hipInit", (c_uint);
    device_count: c"cuDeviceGetCount", c"hipGetDeviceCount", (*mut c_int);
    device_name: c"cuDeviceGetName", c"hipDeviceGetName", (*mut c_char, c_int, c_int);
    device_memory: c"cuDeviceTotalMem_v2", c"hipDeviceTotalMem", (*mut usize, c_int);
    memory_left: c"cuMemGetInfo_v2", c"hipMemGetInfo", (*mut usize, *mut usize);
    unload_module: c"cuModuleUnload", c"hipModuleUnload", (*mut c_void);
    find_function: c"cuModuleGetFunction", c"hipModuleGetFunction", (*mut *mut c_void, *mut c_void, *const c_char);
    allocate: c"cuMemAlloc_v2", c"hipMalloc", (*mut u64, usize);
    free: c"cuMemFree_v2", c"hipFree", (u64);
    allocate_host: c"cuMemHostAlloc", c"hipHostMalloc", (*mut *mut c_void, usize, c_uint);
    free_host: c"cuMemFreeHost", c"hipHostFree", (*mut c_void);
    host_address: c"cuMemHostGetDevicePointer_v2", c"hipHostGetDevicePointer", (*mut u64, *mut c_void, c_uint);
    register_host: c"cuMemHostRegister_v2", c"hipHostRegister", (*mut c_void, usize, c_uint);
    unregister_host: c"cuMemHostUnregister", c"hipHostUnregister", (*mut c_void);
    create_stream: c"cuStreamCreate", c"hipStreamCreateWithFlags", (*mut *mut c_void, c_uint);
    finish_stream: c"cuStreamSynchronize", c"hipStreamSynchronize", (*mut c_void);
    destroy_stream: c"cuStreamDestroy_v2", c"hipStreamDestroy", (*mut c_void);
    wait_in_stream: c"cuStreamWaitEvent", c"hipStreamWaitEvent", (*mut c_void, *mut c_void, c_uint);
    create_event: c"cuEventCreate", c"hipEventCreateWithFlags", (*mut *mut c_void, c_uint);
    destroy_event: c"cuEventDestroy_v2", c"hipEventDestroy", (*mut c_void);
    record_event: c"cuEventRecord", c"hipEventRecord", (*mut c_void, *mut c_void);
    query_event: c"cuEventQuery", c"hipEventQuery", (*mut c_void);
    fill: c"cuMemsetD32Async", c"hipMemsetD32Async", (u64, c_uint, usize, *mut c_void);
    launch: c"cuLaunchKernel", c"hipModuleLaunchKernel", (*mut c_void, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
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
    pub library: Library,
    pub functions: StreamFunctions,
    vendor: VendorFunctions,
}

impl StreamDriver {
    const OUT_OF_MEMORY: c_int = 2;
    const NOT_READY: c_int = 600;
    /// What both drivers say after a kernel read from nowhere, ran for too long
    /// or failed in another way. From then on they refuse everything.
    ///
    /// The documentation of CUDA says so of all these. HIP has some of them, with
    /// the same meaning.
    const FAULTS: [c_int; 11] = [700, 702, 709, 710, 714, 715, 716, 717, 718, 719, 721];

    /// The first of these libraries of a vendor that is there. `what` it is
    /// goes into the error. It is never unloaded: drivers have threads of
    /// their own.
    pub fn library(what: &str, names: &[&CStr]) -> Result<Library> {
        // SAFETY: the vendors' libraries can be loaded at any time.
        unsafe { Library::open(names) }.map_err(|error| Error::Unavailable(format!("no {what}: {error}")))
    }

    /// The first library that is there, with every function Mibri uses.
    pub fn load(kind: BackendKind, names: &[&CStr]) -> Result<Self> {
        let missing = |error: String| Error::Unavailable(format!("no {kind} driver: {error}"));
        let library = Self::library(&format!("{kind} driver"), names)?;
        // SAFETY: the declarations follow the vendors' headers.
        let vendor = unsafe {
            if kind == BackendKind::CUDA {
                VendorFunctions::CUDA {
                    set_context: library.get(c"cuCtxSetCurrent").map_err(missing)?,
                    copy: library.get(c"cuMemcpyAsync").map_err(missing)?,
                    message: library.get(c"cuGetErrorString").map_err(missing)?,
                    load_module: library.get(c"cuModuleLoadDataEx").map_err(missing)?,
                }
            } else {
                VendorFunctions::HIP {
                    set_device: library.get(c"hipSetDevice").map_err(missing)?,
                    copy: library.get(c"hipMemcpyAsync").map_err(missing)?,
                    message: library.get(c"hipGetErrorString").map_err(missing)?,
                    load_module: library.get(c"hipModuleLoadData").map_err(missing)?,
                }
            }
        };
        // SAFETY: the library is the driver of this kind and never unloaded.
        let functions = unsafe { StreamFunctions::load(&library, kind) }.map_err(missing)?;
        let driver = Self { kind, library, functions, vendor };
        // SAFETY: zero is the only flag there is.
        driver.check(unsafe { (driver.functions.initialize)(0) })?;
        Ok(driver)
    }

    fn failed(&self, message: &str) -> Error {
        Error::Driver { backend: self.kind, message: message.to_owned() }
    }

    /// Turns the result of a function into an error with the driver's words.
    pub fn check(&self, code: c_int) -> Result<()> {
        match code {
            0 => return Ok(()),
            // Whatever it was for. Who knows its size says so.
            Self::OUT_OF_MEMORY => return Err(Error::OutOfMemory { bytes: 0 }),
            _ => {}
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
        let message = format!("{message} ({code})");
        Err(if Self::FAULTS.contains(&code) {
            Error::DeviceLost { backend: self.kind, message }
        } else {
            Error::Driver { backend: self.kind, message }
        })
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
                self.check(result).map_err(|error| match error {
                    Error::OutOfMemory { .. } | Error::DeviceLost { .. } => error,
                    error => {
                        let text = CStr::from_bytes_until_nul(&log).unwrap_or_default().to_string_lossy();
                        Error::Driver { backend: self.kind, message: format!("{error}\n{text}") }
                    }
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
#[derive(Clone, Copy)]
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

/// Memory of the driver that nobody uses any more.
struct Freed {
    address: u64,
    /// Where the host sees it, if it is memory of the host.
    host: *mut c_void,
    size: u64,
    location: MemoryLocation,
}

// SAFETY: it has no other owner, and the drivers free it from any thread.
unsafe impl Send for Freed {}

#[derive(Default)]
struct Waste {
    memory: Vec<Freed>,
    closed: bool,
}

impl Waste {
    fn bytes(&self) -> u64 {
        self.memory.iter().map(|freed| freed.size).sum()
    }
}

/// What the threads of a [`Reclaimer`] share.
struct Yard {
    device: StreamDevice,
    /// Bytes that may wait to be freed.
    most: u64,
    waste: Mutex<Waste>,
    /// There is waste, or no more will come.
    changed: Condvar,
    /// Held shared while work is given to a stream, and alone while memory is
    /// freed.
    gate: RwLock<()>,
    /// Held while memory is freed when nothing works.
    freeing: Mutex<()>,
    /// The end of the last work of each stream.
    ends: Mutex<HashMap<usize, Arc<Event>>>,
}

/// Frees memory when no stream works. The drivers wait for all of them before
/// they free anything, and keep other threads from allocating meanwhile, so
/// that dropping a small buffer could cost a frame. Until then, the memory
/// serves new buffers of about the same size.
struct Reclaimer {
    yard: Arc<Yard>,
    /// `None` if it could not be started. Then memory is freed at once.
    thread: Option<JoinHandle<()>>,
}

impl Yard {
    /// Whether no stream has anything to do. A stream that failed has nothing.
    fn is_idle(&self) -> bool {
        let mut ends = Lock::get(&self.ends);
        ends.retain(|_, end| !end.is_done().unwrap_or(true));
        ends.is_empty()
    }

    /// Frees everything if no stream works, and tells whether it did. What
    /// another thread began to free is freed when this returns.
    fn try_free(&self) -> bool {
        let _one = Lock::get(&self.freeing);
        let Ok(_alone) = self.gate.try_write() else { return false };
        if !self.is_idle() {
            return false;
        }
        let memory = std::mem::take(&mut Lock::get(&self.waste).memory);
        memory.into_iter().for_each(|freed| self.device.free(freed));
        true
    }

    /// Frees everything, however long the driver waits for that.
    fn free_now(&self) -> bool {
        // (Also what another thread frees now is there then.)
        let _one = Lock::get(&self.freeing);
        let memory = std::mem::take(&mut Lock::get(&self.waste).memory);
        let any = !memory.is_empty();
        memory.into_iter().for_each(|freed| self.device.free(freed));
        any
    }

    /// Waits for waste, and then for a moment without work.
    fn work(&self) {
        const SHORTEST: Duration = Duration::from_millis(1);
        const LONGEST: Duration = Duration::from_millis(64);
        loop {
            let mut waste = Lock::get(&self.waste);
            while waste.memory.is_empty() && !waste.closed {
                waste = self.changed.wait(waste).unwrap_or_else(PoisonError::into_inner);
            }
            let closed = waste.closed;
            drop(waste);
            if closed {
                // Nobody has the device any more, so nothing waits for this.
                self.free_now();
                return;
            }
            let mut pause = SHORTEST;
            while !self.try_free() {
                let waste = Lock::get(&self.waste);
                if waste.closed {
                    break;
                }
                drop(self.changed.wait_timeout(waste, pause));
                pause = (pause * 2).min(LONGEST);
            }
        }
    }
}

impl Reclaimer {
    fn new(device: StreamDevice, most: u64) -> Self {
        let yard = Arc::new(Yard {
            device,
            most,
            waste: Mutex::default(),
            changed: Condvar::new(),
            gate: RwLock::default(),
            freeing: Mutex::default(),
            ends: Mutex::default(),
        });
        let shared = yard.clone();
        let thread = std::thread::Builder::new().name("mibri-free".to_owned()).spawn(move || shared.work()).ok();
        Self { yard, thread }
    }

    fn free(&self, freed: Freed) {
        if self.thread.is_none() {
            return self.yard.device.free(freed);
        }
        let mut waste = Lock::get(&self.yard.waste);
        waste.memory.push(freed);
        let is_much = waste.bytes() > self.yard.most;
        drop(waste);
        // At once if that keeps nobody waiting. The thread is for the rest only:
        // a program that ended meanwhile would take the driver away under it.
        if !self.yard.try_free() {
            if is_much {
                self.yard.free_now();
            } else {
                self.yard.changed.notify_all();
            }
        }
    }

    /// Memory of at least this size that waits to be freed, and hardly more.
    fn reuse(&self, size: u64, location: MemoryLocation) -> Option<Freed> {
        let mut waste = Lock::get(&self.yard.waste);
        let fits =
            |freed: &Freed| freed.location == location && (size..=size.saturating_add(size / 8)).contains(&freed.size);
        let index = waste.memory.iter().position(fits)?;
        Some(waste.memory.swap_remove(index))
    }

    /// Bytes on the device that are about to be free.
    fn waiting(&self) -> u64 {
        let waste = Lock::get(&self.yard.waste);
        waste.memory.iter().filter(|freed| freed.host.is_null()).map(|freed| freed.size).sum()
    }
}

impl Drop for Reclaimer {
    fn drop(&mut self) {
        Lock::get(&self.yard.waste).closed = true;
        self.yard.changed.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl StreamDevice {
    /// Memory that cannot be freed is lost, but nothing breaks.
    fn free(&self, freed: Freed) {
        let Ok(functions) = self.functions() else { return };
        // SAFETY: this was the only owner, and the frontend dropped it after
        // all work that uses it.
        unsafe {
            if freed.host.is_null() { (functions.free)(freed.address) } else { (functions.free_host)(freed.host) }
        };
    }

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

struct StreamAllocation {
    device: StreamDevice,
    /// Who frees it. `None` for memory that belongs to someone else.
    reclaimer: Option<Arc<Reclaimer>>,
    address: u64,
    mapped: Option<NonNull<u8>>,
    size: u64,
    /// What the driver gave, which may be a little more.
    room: u64,
    location: MemoryLocation,
}

// SAFETY: plain memory; who may touch it when is up to the frontend.
unsafe impl Send for StreamAllocation {}
// SAFETY: as above.
unsafe impl Sync for StreamAllocation {}

impl StreamAllocation {
    fn new(reclaimer: &Arc<Reclaimer>, size: u64, location: MemoryLocation) -> Result<Self> {
        const MAPPED: c_uint = 2;
        const WRITE_COMBINED: c_uint = 4;
        let device = reclaimer.yard.device;
        let functions = device.functions()?;
        let allocate = |make: &mut dyn FnMut() -> c_int| {
            match make() {
                // Dropped memory may still be on its way back.
                StreamDriver::OUT_OF_MEMORY if reclaimer.yard.free_now() => device.check(make()),
                code => device.check(code),
            }
            .map_err(|error| match error {
                Error::OutOfMemory { .. } => Error::OutOfMemory { bytes: size },
                error => error,
            })
        };
        if let Some(Freed { address, host, size: room, .. }) = reclaimer.reuse(size, location) {
            let (reclaimer, mapped) = (Some(reclaimer.clone()), NonNull::new(host.cast()));
            return Ok(Self { device, reclaimer, address, mapped, size, room, location });
        }
        let bytes = usize::try_from(size).map_err(|_| Error::OutOfMemory { bytes: size })?;
        let mut address = 0;
        let mut mapped = None;
        // SAFETY: the functions write one address each.
        unsafe {
            if location == MemoryLocation::Device {
                allocate(&mut || (functions.allocate)(&mut address, bytes))?;
            } else {
                let flags = if location == MemoryLocation::HostRead { MAPPED } else { MAPPED | WRITE_COMBINED };
                let mut host = null_mut();
                allocate(&mut || (functions.allocate_host)(&mut host, bytes, flags))?;
                mapped = NonNull::new(host.cast());
                let found = device.check((functions.host_address)(&mut address, host, 0));
                if let Err(error) = found {
                    (functions.free_host)(host);
                    return Err(error);
                }
            }
        }
        let reclaimer = Some(reclaimer.clone());
        Ok(Self { device, reclaimer, address, mapped, size, room: size, location })
    }
}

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
        let host = self.mapped.map_or(null_mut(), |p| p.as_ptr().cast());
        match &self.reclaimer {
            Some(reclaimer) => {
                let (address, size, location) = (self.address, self.room, self.location);
                reclaimer.free(Freed { address, host, size, location });
            }
            // At once: its owner may free it as soon as this returns.
            None => {
                if let Ok(functions) = self.device.functions() {
                    // SAFETY: this is the only owner, and the frontend dropped
                    // it after all work that uses it.
                    unsafe { (functions.unregister_host)(host) };
                }
            }
        }
    }
}

struct StreamProgram {
    device: StreamDevice,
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
    fn compile(&self, kernel: &Kernel, fresh: bool) -> Result<ModuleCode>;
    fn entry(&self) -> &'static str;
    fn format(&self) -> &Format;
}

/// What a [`StreamCompiler`] gives.
pub struct ModuleCode {
    pub bytes: Vec<u8>,
    /// Whether it was made earlier, perhaps for another version of the driver.
    pub kept: bool,
}

pub struct StreamBackend {
    device: StreamDevice,
    reclaimer: Arc<Reclaimer>,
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
        let device = StreamDevice { driver, index: info.index as c_int, context };
        // Dropped memory counts as free. An eighth of all may stay so for a while.
        let reclaimer = Arc::new(Reclaimer::new(device, info.memory / 8));
        Self { device, reclaimer, compiler, info, target, max_workgroup }
    }
}

impl Backend for StreamBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn profile(&self) -> Option<Profile> {
        let (info, target) = (self.info.clone(), self.target.clone());
        Some(Profile { info, target, format: self.compiler.format().clone() })
    }

    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>> {
        Ok(Arc::new(StreamAllocation::new(&self.reclaimer, size, location)?))
    }

    unsafe fn import(&self, pointer: NonNull<u8>, size: u64) -> Result<Arc<dyn Allocation>> {
        const MAPPED: c_uint = 2;
        const READ_ONLY: c_uint = 8;
        let functions = self.device.functions()?;
        let host = pointer.as_ptr().cast();
        let mut address = 0;
        // SAFETY: the memory is valid as the caller says.
        unsafe {
            let register = |flags: c_uint| self.device.check((functions.register_host)(host, size as usize, flags));
            let registered = match register(MAPPED) {
                // CUDA has to be told if the host cannot write to it itself. (To
                // HIP the number says something else.)
                Err(error) if self.info.backend == BackendKind::CUDA => register(MAPPED | READ_ONLY).map_err(|_| error),
                registered => registered,
            };
            registered?;
            if let Err(error) = self.device.check((functions.host_address)(&mut address, host, 0)) {
                (functions.unregister_host)(host);
                return Err(error);
            }
        }
        Ok(Arc::new(StreamAllocation {
            device: self.device,
            reclaimer: None,
            address,
            mapped: Some(pointer),
            size,
            room: size,
            location: MemoryLocation::HostRead,
        }))
    }

    fn memory(&self) -> Result<MemoryStatus> {
        let functions = self.device.functions()?;
        let (mut available, mut total) = (0, 0);
        // SAFETY: writes two numbers.
        self.device.check(unsafe { (functions.memory_left)(&mut available, &mut total) })?;
        let (total, available) = (total as u64, available as u64);
        Ok(MemoryStatus { total, available: (available + self.reclaimer.waiting()).min(total) })
    }

    fn settle(&self) {
        self.reclaimer.yard.try_free();
    }

    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>> {
        let failed = |error: Error| match error {
            // The frontend can make room, and a lost device is no fault of the
            // kernel.
            Error::OutOfMemory { .. } | Error::DeviceLost { .. } => error,
            error => {
                Error::Compile { backend: self.info.backend, kernel: kernel.name.clone(), message: error.to_string() }
            }
        };
        if kernel.workgroup.iter().zip(self.max_workgroup).any(|(size, most)| *size > most) {
            let (size, most) = (kernel.workgroup, self.max_workgroup);
            return Err(Error::Kernel(format!("{}: a workgroup of {size:?}; the device allows {most:?}", kernel.name)));
        }
        let entry = CString::new(self.compiler.entry()).map_err(|e| Error::Kernel(e.to_string()))?;
        let functions = self.device.functions()?;
        let load = |code: &[u8]| {
            let mut module = null_mut();
            // SAFETY: the code is complete and, if it is text, ends with a zero.
            unsafe { self.device.driver.load_module(&mut module, code) }.map(|()| module)
        };
        let code = self.compiler.compile(kernel, false)?;
        let module = match load(&code.bytes) {
            // Code that was kept may no longer suit the driver.
            Err(Error::Driver { .. }) if code.kept => load(&self.compiler.compile(kernel, true)?.bytes),
            loaded => loaded,
        }
        .map_err(failed)?;
        let mut program = StreamProgram { device: self.device, module, function: null_mut() };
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
        Ok(Arc::new(StreamQueue {
            device: self.device,
            reclaimer: self.reclaimer.clone(),
            stream,
            turn: Mutex::default(),
            state: Mutex::default(),
        }))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A point in a stream.
struct Event {
    device: StreamDevice,
    event: *mut c_void,
}

// SAFETY: events can be used from any thread.
unsafe impl Send for Event {}
// SAFETY: as above.
unsafe impl Sync for Event {}

impl Event {
    fn new(device: StreamDevice) -> Result<Self> {
        const DISABLE_TIMING: c_uint = 2;
        let mut event = null_mut();
        // SAFETY: writes one pointer.
        device.check(unsafe { (device.functions()?.create_event)(&mut event, DISABLE_TIMING) })?;
        Ok(Self { device, event })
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

#[derive(Default)]
struct StreamState {
    last: u64,
    /// Those that are not known to be done.
    running: VecDeque<(u64, Arc<Event>)>,
}

struct StreamQueue {
    device: StreamDevice,
    reclaimer: Arc<Reclaimer>,
    stream: *mut c_void,
    /// Held while commands are given to the driver, so that those of two
    /// submissions do not mix. With an indirect dispatch among them that
    /// lasts, and nobody who only asks for progress may wait for it.
    ///
    /// Has the place where the sizes of such dispatches are read, once there
    /// is one.
    turn: Mutex<Option<StreamAllocation>>,
    state: Mutex<StreamState>,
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
        while state.running.pop_front_if(|(number, _)| *number <= submission).is_some() {}
    }

    fn mark(&self) -> Result<Event> {
        let event = Event::new(self.device)?;
        // SAFETY: the event and the stream exist.
        self.device.check(unsafe { (self.device.functions()?.record_event)(event.event, self.stream) })?;
        Ok(event)
    }

    /// The numbers of an indirect dispatch, once everything before is done:
    /// these drivers take them from the host only.
    fn read_groups(
        &self,
        room: &mut Option<StreamAllocation>,
        memory: &Arc<dyn Allocation>,
        offset: u64,
    ) -> Result<[u32; 3]> {
        let host = match room {
            Some(host) => host,
            none => none.insert(StreamAllocation::new(&self.reclaimer, 12, MemoryLocation::HostRead)?),
        };
        let host = host.mapped.ok_or_else(|| self.device.driver.failed("host memory is not mapped"))?;
        // SAFETY: the memory has room for the three numbers, and the frontend
        // checked that they exist. One thread submits at a time, and when this
        // returns the copy is done, or the driver has given up.
        unsafe {
            self.device.copy(host.as_ptr() as u64, memory.address() + offset, 12, self.stream)?;
            self.mark()?.wait(None)?;
            Ok(std::ptr::read(host.as_ptr().cast()))
        }
    }

    fn run(&self, command: &Command, room: &mut Option<StreamAllocation>) -> Result<()> {
        let functions = self.device.functions()?;
        let failed = |message: &str| self.device.driver.failed(message);
        match command {
            // A stream does one thing after the other.
            Command::Barrier => Ok(()),
            Command::Dispatch { program, arguments, workgroup, groups, .. } => {
                let Some(program) = program.as_any().downcast_ref::<StreamProgram>() else {
                    return Err(failed("a program of another backend"));
                };
                let [x, y, z] = match groups {
                    GroupCount::Direct(groups) => *groups,
                    GroupCount::Indirect(memory, offset) => self.read_groups(room, memory, *offset)?,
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
        let mut room = Lock::get(&self.turn);
        let _open = self.reclaimer.yard.gate.read().unwrap_or_else(PoisonError::into_inner);
        let result = commands.iter().try_for_each(|command| self.run(command, &mut room)).and_then(|()| self.mark());
        let event = match result {
            Ok(event) => Arc::new(event),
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
        Lock::get(&self.reclaimer.yard.ends).insert(self.stream as usize, event.clone());
        // Before the turn ends, so that the numbers have the order of the work.
        let mut state = Lock::get(&self.state);
        state.last += 1;
        let submission = state.last;
        state.running.push_back((submission, event));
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
