use super::queue::Queue;
use crate::compile::Format;
use crate::device::{BackendKind, DeviceInfo};
use crate::error::{Error, Result};
use crate::ir::Kernel;
use crate::system::Library;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex, PoisonError, Weak};

/// Declares the functions that both drivers have with the same arguments.
macro_rules! functions {
    ($($function:ident: ($($argument:ty),*),)*) => {
        /// What a driver calls its functions.
        pub struct Names {
            $(pub $function: &'static CStr,)*
        }

        /// The functions of a driver.
        #[derive(Clone, Copy)]
        pub struct Functions {
            $(pub $function: unsafe extern "C" fn($($argument),*) -> c_int,)*
        }

        impl Functions {
            /// # Safety
            ///
            /// The names are those of functions with these arguments.
            unsafe fn load(library: &Library, names: &Names) -> Result<Self> {
                // SAFETY: as the caller says.
                unsafe { Ok(Self { $($function: library.function(names.$function)?,)* }) }
            }
        }
    };
}

functions! {
    initialize: (c_uint),
    error_string: (c_int, *mut *const c_char),
    device_count: (*mut c_int),
    device: (*mut c_int, c_int),
    device_name: (*mut c_char, c_int, c_int),
    device_memory: (*mut usize, c_int),
    // The module, its code, and options: how many, which, and their values.
    load_module: (*mut *mut c_void, *const c_void, c_uint, *mut c_int, *mut *mut c_void),
    unload_module: (*mut c_void),
    module_function: (*mut *mut c_void, *mut c_void, *const c_char),
    function_attribute: (*mut c_int, c_int, *mut c_void),
    // The function, blocks along each axis, the size of a block, shared memory,
    // the stream, a pointer to each parameter, and what is not used here.
    launch: (*mut c_void, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *mut *mut c_void,
        *mut *mut c_void),
    allocate: (*mut u64, usize),
    free: (u64),
    allocate_host: (*mut *mut c_void, usize, c_uint),
    free_host: (*mut c_void),
    create_stream: (*mut *mut c_void, c_uint),
    destroy_stream: (*mut c_void),
    query_stream: (*mut c_void),
    fill: (u64, c_uint, usize, *mut c_void),
    copy_to_device: (u64, *const c_void, usize, *mut c_void),
    copy_to_host: (*mut c_void, u64, usize, *mut c_void),
}

/// What the drivers do in different ways.
pub trait Vendor: Send + Sync + 'static {
    /// What kernels are translated to.
    fn format(&self) -> Format;

    /// The most bytes of arguments that a kernel takes as its parameter. If there
    /// are more, it takes the address of its block.
    fn parameter(&self) -> usize;

    /// The name of the function of every kernel.
    fn entry(&self) -> &'static str;

    /// Whether kernels can run on a device.
    fn supports(&self, device: c_int) -> bool;

    /// What [`Vendor::enter`] takes for a device.
    fn context(&self, driver: &Driver, device: c_int) -> Result<*mut c_void>;

    /// Makes a device the one that the calling thread works with.
    ///
    /// # Safety
    ///
    /// `context` is what [`Vendor::context`] gave for the device.
    unsafe fn enter(&self, device: c_int, context: *mut c_void) -> c_int;

    /// A kernel as text.
    fn write(&self, kernel: &Kernel) -> Result<String>;

    /// What machine code for a device is found by among the kernels of a program, if
    /// there can be any.
    fn machine(&self, _device: c_int) -> Option<String> {
        None
    }

    /// The text of a kernel as what the driver loads, for the device that the
    /// calling thread works with.
    fn assemble(&self, text: String) -> Result<Vec<u8>>;
}

/// A driver that is loaded. There is one of each vendor in a process, which is
/// never unloaded: drivers have threads of their own.
pub struct Driver {
    pub kind: BackendKind,
    pub functions: Functions,
    pub vendor: Box<dyn Vendor>,
    /// The devices that failed, and why. No driver works with such a device again
    /// while the process lives.
    lost: Mutex<Vec<(c_int, Error)>>,
    /// The queue of each device that is open.
    queues: Mutex<Vec<(c_int, Weak<Queue>)>>,
    _library: Library,
}

impl Driver {
    pub const OUT_OF_MEMORY: c_int = 2;
    pub const NOT_READY: c_int = 600;

    /// Loads the driver of `kind`: the first library of `libraries` that is there.
    ///
    /// # Safety
    ///
    /// The library has the functions of `names`, with the arguments that
    /// [`Functions`] says.
    pub unsafe fn load(
        kind: BackendKind,
        libraries: &[&str],
        names: &Names,
        vendor: impl FnOnce(&Library) -> Result<Box<dyn Vendor>>,
    ) -> Result<Self> {
        let library = Library::open(libraries)?;
        // SAFETY: as the caller says.
        let functions = unsafe { Functions::load(&library, names) }?;
        let vendor = vendor(&library)?;
        let driver =
            Self { kind, functions, vendor, lost: Mutex::default(), queues: Mutex::default(), _library: library };
        // SAFETY: zero is the only flag that there is.
        driver.check(unsafe { (functions.initialize)(0) }, "starting the driver")?;
        Ok(driver)
    }

    /// The error of what a function gave, if it is one. `what` was being done.
    pub fn check(&self, code: c_int, what: &str) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        let mut text = null();
        // SAFETY: gives a constant string for each number that it knows.
        let found = unsafe { (self.functions.error_string)(code, &mut text) };
        let text = match found == 0 && !text.is_null() {
            // SAFETY: as above: it ends with zero.
            true => unsafe { CStr::from_ptr(text) }.to_string_lossy(),
            false => "an unknown error".into(),
        };
        let message = format!("{what}: {text} ({} {code})", self.kind);
        Err(if code == Self::OUT_OF_MEMORY { Error::OutOfMemory(message) } else { Error::Unavailable(message) })
    }

    /// Notes that a device failed, and gives the error that everybody gets who
    /// uses the device from now on.
    pub fn lose(&self, device: c_int, reason: Error) -> Error {
        let mut lost = self.lost.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, first)) = lost.iter().find(|(other, _)| *other == device) {
            return first.clone();
        }
        let error = match reason {
            Error::OutOfMemory(message) | Error::Unavailable(message) => Error::DeviceLost(message),
            other => other,
        };
        lost.push((device, error.clone()));
        error
    }

    /// An error if a device failed before.
    pub fn expect_working(&self, device: c_int) -> Result<()> {
        let lost = self.lost.lock().unwrap_or_else(PoisonError::into_inner);
        lost.iter().find(|(other, _)| *other == device).map_or(Ok(()), |(_, error)| Err(error.clone()))
    }

    /// The device with a number, as the driver names it.
    pub fn device(&self, index: u32) -> Result<c_int> {
        let mut device = 0;
        // SAFETY: writes one number.
        self.check(unsafe { (self.functions.device)(&mut device, index as c_int) }, "finding a device")?;
        Ok(device)
    }

    /// The queue of a device, which has `memory` bytes of memory. All who open the
    /// device in this process get the same one: AMD's GPUs have four hardware queues
    /// for kernels, and some stand still for ever when programs ask for more.
    pub fn queue(&'static self, device: c_int, memory: u64) -> Result<Arc<Queue>> {
        self.expect_working(device)?;
        let mut queues = self.queues.lock().unwrap_or_else(PoisonError::into_inner);
        queues.retain(|(_, queue)| queue.strong_count() > 0);
        let open = queues.iter().find(|(other, _)| *other == device);
        if let Some(queue) = open.and_then(|(_, queue)| queue.upgrade()) {
            return Ok(queue);
        }
        let queue = Arc::new(Queue::new(self, device, memory)?);
        queues.push((device, Arc::downgrade(&queue)));
        Ok(queue)
    }

    fn describe(&self, index: u32) -> Result<DeviceInfo> {
        let device = self.device(index)?;
        if !self.vendor.supports(device) {
            return Err(Error::Unavailable(format!("kernels cannot run on device {index} of {}", self.kind)));
        }
        let mut name = [0 as c_char; 256];
        let mut memory = 0;
        // SAFETY: the first writes no more than the length that it is given, less
        // than there is room for, so that a zero is left; the second one number.
        let name = unsafe {
            let length = name.len() as c_int - 1;
            self.check((self.functions.device_name)(name.as_mut_ptr(), length, device), "naming a device")?;
            self.check((self.functions.device_memory)(&mut memory, device), "measuring the memory of a device")?;
            CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned()
        };
        // Every GPU that these drivers support has both.
        Ok(DeviceInfo { backend: self.kind, name, index, memory: memory as u64, float64: true, atomic64: true })
    }

    /// The devices that kernels can run on.
    pub fn list(&self) -> Vec<DeviceInfo> {
        let mut count = 0;
        // SAFETY: writes one number.
        let code = unsafe { (self.functions.device_count)(&mut count) };
        let count = if code == 0 { count.max(0) as u32 } else { 0 };
        (0..count).filter_map(|index| self.describe(index).ok()).collect()
    }

    /// The options that ask for what the driver finds wrong with the code of a
    /// module: where to write it, and how much there is room for.
    const LOG: [c_int; 2] = [5, 6];

    /// Loads a module.
    ///
    /// # Safety
    ///
    /// The calling thread has entered a device. `code` is a module as
    /// [`Vendor::assemble`] gives it, and stays where it is until the module is
    /// unloaded: HIP makes no copy.
    pub unsafe fn load_module(&self, code: &[u8]) -> Result<*mut c_void> {
        let mut module = null_mut();
        let mut log = vec![0u8; 8192];
        // (The drivers take the number in the place of a pointer.)
        let mut values = [log.as_mut_ptr().cast::<c_void>(), std::ptr::without_provenance_mut(log.len() - 1)];
        let mut options = Self::LOG;
        let count = options.len() as c_uint;
        // SAFETY: the code is as the caller says. The log is one byte longer than
        // the driver is told, so that it ends with zero.
        let code = unsafe {
            let (options, values) = (options.as_mut_ptr(), values.as_mut_ptr());
            (self.functions.load_module)(&mut module, code.as_ptr().cast(), count, options, values)
        };
        self.check(code, "loading a kernel").map_err(|error| match error {
            Error::Unavailable(message) => {
                let log = CStr::from_bytes_until_nul(&log).unwrap_or_default().to_string_lossy();
                Error::Compile(format!("{message}\n{log}").trim_end().to_owned())
            }
            other => other,
        })?;
        Ok(module)
    }
}
