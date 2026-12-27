//! The functions of a driver.

use super::memory::Freed;
use crate::device::BackendKind;
use crate::error::{Error, Result};
use crate::library::Library;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::{PoisonError, RwLock};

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
    device: c"cuDeviceGet", c"hipDeviceGet", (*mut c_int, c_int);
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
    /// Devices that work no more, and why. Neither driver takes that back while the
    /// process lives.
    lost: RwLock<Vec<(c_int, Error)>>,
}

impl StreamDriver {
    pub(super) const OUT_OF_MEMORY: c_int = 2;
    pub(super) const NOT_READY: c_int = 600;
    /// What both drivers say after a kernel read from nowhere, ran for too long
    /// or failed in another way. From then on they refuse everything.
    ///
    /// The documentation of CUDA says so of all these. HIP has some of them, with
    /// the same meaning. (226 is an error that the device kept from spreading.)
    const FAULTS: [c_int; 14] = [226, 700, 702, 709, 710, 714, 715, 716, 717, 718, 719, 721, 810, 911];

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
        let driver = Self { kind, library, functions, vendor, lost: RwLock::default() };
        // SAFETY: zero is the only flag there is.
        driver.check(unsafe { (driver.functions.initialize)(0) })?;
        Ok(driver)
    }

    pub(super) fn failed(&self, message: &str) -> Error {
        Error::Driver { backend: self.kind, message: message.to_owned() }
    }

    /// Turns the result of a function into an error with the driver's words.
    pub fn check(&self, code: c_int) -> Result<()> {
        if code == 0 { Ok(()) } else { Err(self.error(code)) }
    }

    /// What a result other than zero means.
    pub(super) fn error(&self, code: c_int) -> Error {
        if code == Self::OUT_OF_MEMORY {
            // Whatever it was for. Who knows its size says so.
            return Error::OutOfMemory { bytes: 0 };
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
        if Self::FAULTS.contains(&code) {
            Error::DeviceLost { backend: self.kind, message }
        } else {
            Error::Driver { backend: self.kind, message }
        }
    }

    /// Loads a module, and says what CUDA's assembler finds wrong with it.
    ///
    /// # Safety
    ///
    /// The code must be a whole module and, if it is text, end with a zero.
    pub(super) unsafe fn load_module(&self, module: &mut *mut c_void, code: &[u8]) -> Result<()> {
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

    /// What the driver calls a device, by its place in the list.
    pub fn device(&self, index: usize) -> Result<c_int> {
        let mut device = 0;
        // SAFETY: writes one number.
        self.check(unsafe { (self.functions.device)(&mut device, index as c_int) })?;
        Ok(device)
    }

    pub fn device_name(&self, index: usize) -> Result<String> {
        let device = self.device(index)?;
        let mut name = [0 as c_char; 256];
        // SAFETY: writes no more than the size it is given.
        self.check(unsafe { (self.functions.device_name)(name.as_mut_ptr(), 256, device) })?;
        name[255] = 0;
        // SAFETY: the last byte is zero.
        Ok(unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned())
    }

    pub fn device_memory(&self, index: usize) -> Result<u64> {
        let device = self.device(index)?;
        let mut bytes = 0;
        // SAFETY: writes one number.
        self.check(unsafe { (self.functions.device_memory)(&mut bytes, device) })?;
        Ok(bytes as u64)
    }
}

/// One device of a driver.
#[derive(Clone, Copy)]
pub(super) struct StreamDevice {
    pub(super) driver: &'static StreamDriver,
    pub(super) index: c_int,
    /// CUDA's context; HIP has one for each device by itself.
    pub(super) context: *mut c_void,
}

// SAFETY: contexts can be used from any thread.
unsafe impl Send for StreamDevice {}
// SAFETY: as above.
unsafe impl Sync for StreamDevice {}

impl StreamDevice {
    /// Memory that cannot be freed is lost, but nothing breaks.
    pub(super) fn free(&self, freed: Freed) {
        let Ok(functions) = self.functions() else { return };
        // SAFETY: this was the only owner, and the frontend dropped it after
        // all work that uses it.
        unsafe {
            if freed.host.is_null() { (functions.free)(freed.address) } else { (functions.free_host)(freed.host) }
        };
    }

    /// Makes this device the one the calling thread works with, and gives the
    /// functions to do so.
    pub(super) fn functions(&self) -> Result<&'static StreamFunctions> {
        self.expect_working()?;
        // SAFETY: the context and the device exist.
        let code = unsafe {
            match &self.driver.vendor {
                VendorFunctions::CUDA { set_context, .. } => set_context(self.context),
                VendorFunctions::HIP { set_device, .. } => set_device(self.index),
            }
        };
        // With a device that exists this only fails in HIP once it refuses everything. It says
        // so with many codes, which mean something else at other times.
        let is_hip = self.driver.kind == BackendKind::HIP;
        self.check(code).map_err(|error| if is_hip { self.lose(error) } else { error })?;
        Ok(&self.driver.functions)
    }

    /// The error of a code. If it means that the device is lost, everyone who asks gets to
    /// know from then on.
    pub(super) fn check(&self, code: c_int) -> Result<()> {
        match self.driver.check(code) {
            Err(error @ Error::DeviceLost { .. }) => Err(self.lose(error)),
            result => result,
        }
    }

    /// An error if the device is known to be lost.
    fn expect_working(&self) -> Result<()> {
        let lost = self.driver.lost.read().unwrap_or_else(PoisonError::into_inner);
        lost.iter().find(|(index, _)| *index == self.index).map_or(Ok(()), |(_, error)| Err(error.clone()))
    }

    /// Notes that the device is lost, and gives the error that says so. What waits for work
    /// has to hear the same from every event: were some of them still taken for unfinished,
    /// nobody would learn that their results are missing.
    pub(super) fn lose(&self, error: Error) -> Error {
        let error = match error {
            lost @ Error::DeviceLost { .. } => lost,
            other => Error::DeviceLost { backend: self.driver.kind, message: other.to_string() },
        };
        let mut lost = self.driver.lost.write().unwrap_or_else(PoisonError::into_inner);
        match lost.iter().find(|(index, _)| *index == self.index) {
            Some((_, first)) => first.clone(),
            None => {
                lost.push((self.index, error.clone()));
                error
            }
        }
    }

    /// # Safety
    ///
    /// Both ranges must exist until the stream has done the copy.
    pub(super) unsafe fn copy(&self, to: u64, from: u64, size: u64, stream: *mut c_void) -> Result<()> {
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
