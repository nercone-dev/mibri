//! Libraries that are loaded at run time.

#[cfg(unix)]
use std::ffi::c_int;
use std::ffi::{CStr, c_char, c_void};
use std::ptr::NonNull;

/// A library of the system or of a driver, which is looked for when the program
/// runs. It is never unloaded: drivers have threads of their own.
#[derive(Clone, Copy, Debug)]
pub struct Library(NonNull<c_void>);

// SAFETY: the handle is only given back to the system, which takes it from any
// thread.
unsafe impl Send for Library {}
// SAFETY: as above.
unsafe impl Sync for Library {}

impl Library {
    /// The handle (`HINSTANCE`) of the running program.
    #[cfg(windows)]
    pub fn program() -> isize {
        // SAFETY: without a name it is that of the program, which is always loaded.
        unsafe { GetModuleHandleA(std::ptr::null()) as isize }
    }

    /// The first of these libraries that is there, or what the system says about
    /// the last.
    ///
    /// # Safety
    ///
    /// What the libraries do when they are loaded must be fine at any time.
    pub unsafe fn open(names: &[&CStr]) -> Result<Self, String> {
        let mut error = "it has no name".to_owned();
        for name in names {
            // SAFETY: passed on to the caller.
            match NonNull::new(unsafe { System::open(name) }) {
                Some(handle) => return Ok(Self(handle)),
                None => error = System::error(name),
            }
        }
        Err(error)
    }

    /// A function of the library.
    ///
    /// # Safety
    ///
    /// `F` is the type of a function pointer, and that of the function with this
    /// name.
    pub unsafe fn get<F: Copy>(&self, name: &CStr) -> Result<F, String> {
        const { assert!(size_of::<F>() == size_of::<*mut c_void>()) };
        // SAFETY: the library stays loaded.
        let address = unsafe { System::find(self.0.as_ptr(), name) };
        if address.is_null() {
            return Err(System::error(name));
        }
        // SAFETY: both are pointers, and the caller vouches for the type.
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, F>(&address) })
    }
}

/// The functions of the system that load libraries.
struct System;

#[cfg(unix)]
impl System {
    unsafe fn open(name: &CStr) -> *mut c_void {
        // The numbers of `RTLD_LAZY` and `RTLD_LOCAL`, which is only one on Apple's
        // systems and otherwise what happens anyway.
        const FLAGS: c_int = if cfg!(target_vendor = "apple") { 1 | 4 } else { 1 };
        // SAFETY: the name ends with a zero, and the caller vouches for the library.
        unsafe { dlopen(name.as_ptr(), FLAGS) }
    }

    unsafe fn find(library: *mut c_void, name: &CStr) -> *mut c_void {
        // SAFETY: the caller gives a library that is loaded.
        unsafe { dlsym(library, name.as_ptr()) }
    }

    fn error(name: &CStr) -> String {
        // SAFETY: gives a string, or null, which stays until the next call of this
        // thread.
        let message = unsafe { dlerror() };
        if message.is_null() {
            return format!("no {}", name.to_string_lossy());
        }
        // SAFETY: as above.
        unsafe { CStr::from_ptr(message) }.to_string_lossy().into_owned()
    }
}

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

#[cfg(windows)]
impl System {
    unsafe fn open(name: &CStr) -> *mut c_void {
        // Otherwise the system shows a window about a library that is damaged.
        const FAIL_CRITICAL_ERRORS: u32 = 1;
        // The directories of the program and of the system. By itself, Windows also
        // looks where the program was started, and anyone may have put a library
        // there.
        const DEFAULT_DIRECTORIES: u32 = 0x1000;
        let mut before = 0;
        // (The names are ASCII.)
        // SAFETY: the name ends with a zero, and the caller vouches for the library.
        // The mode is that of this thread, and set back.
        unsafe {
            let is_set = SetThreadErrorMode(FAIL_CRITICAL_ERRORS, &mut before) != 0;
            let library = LoadLibraryExA(name.as_ptr(), std::ptr::null_mut(), DEFAULT_DIRECTORIES);
            // (Keeps why it failed.)
            let error = GetLastError();
            if is_set {
                SetThreadErrorMode(before, std::ptr::null_mut());
            }
            SetLastError(error);
            library
        }
    }

    unsafe fn find(library: *mut c_void, name: &CStr) -> *mut c_void {
        // SAFETY: the caller gives a library that is loaded.
        unsafe { GetProcAddress(library, name.as_ptr()) }
    }

    fn error(name: &CStr) -> String {
        format!("{}: {}", name.to_string_lossy(), std::io::Error::last_os_error())
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetThreadErrorMode(mode: u32, before: *mut u32) -> i32;
    fn GetModuleHandleA(name: *const c_char) -> *mut c_void;
    fn GetLastError() -> u32;
    fn SetLastError(error: u32);
    fn LoadLibraryExA(name: *const c_char, reserved: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(library: *mut c_void, name: *const c_char) -> *mut c_void;
}
