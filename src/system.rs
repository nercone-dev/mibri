//! What systems do in different ways.

use crate::error::{Error, Result};
use loader::Loader;
use std::ffi::{CStr, CString, c_void};
use std::pin::pin;
use std::sync::Arc;
#[cfg(all(feature = "webgpu", target_arch = "wasm32", not(target_os = "emscripten")))]
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll, Wake, Waker};

/// A library of a driver, which is loaded while the program runs: nothing links
/// against one, so that a program also starts where it is missing.
#[derive(Debug)]
pub struct Library {
    handle: *mut c_void,
}

// SAFETY: the handle only names the library; the functions of the system that take
// it can be called from every thread.
unsafe impl Send for Library {}
// SAFETY: as above.
unsafe impl Sync for Library {}

/// The functions of the system that load libraries.
#[cfg(unix)]
mod loader {
    use std::ffi::{CStr, c_char, c_int, c_void};

    unsafe extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub struct Loader;

    impl Loader {
        /// Symbols are looked up when they are used, and stay out of the way of
        /// other libraries (`RTLD_LAZY | RTLD_LOCAL`; the second one is zero except on
        /// systems of Apple).
        const FLAGS: c_int = if cfg!(target_vendor = "apple") { 1 | 4 } else { 1 };

        pub fn open(name: &CStr) -> *mut c_void {
            // SAFETY: the name ends with zero. Loading a library runs its
            // initializers, which is what its user asked for.
            unsafe { dlopen(name.as_ptr(), Self::FLAGS) }
        }

        /// # Safety
        ///
        /// `handle` is of a library that is open.
        pub unsafe fn symbol(handle: *mut c_void, name: &CStr) -> *mut c_void {
            // SAFETY: the caller's promise, and the name ends with zero.
            unsafe { dlsym(handle, name.as_ptr()) }
        }

        /// # Safety
        ///
        /// `handle` is of a library that is open, and not used afterwards.
        pub unsafe fn close(handle: *mut c_void) {
            // SAFETY: the caller's promise.
            unsafe { dlclose(handle) };
        }
    }
}

#[cfg(windows)]
mod loader {
    use std::ffi::{CStr, c_char, c_int, c_void};

    unsafe extern "system" {
        fn LoadLibraryExA(name: *const c_char, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn FreeLibrary(handle: *mut c_void) -> c_int;
    }

    pub struct Loader;

    impl Loader {
        /// `LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`: the directories of the system and of
        /// the program, and not the one that it was started in, where anybody may
        /// have put a library of this name.
        const FLAGS: u32 = 0x1000;

        pub fn open(name: &CStr) -> *mut c_void {
            // SAFETY: the name ends with zero, and the second argument is reserved
            // as null. Loading a library runs its initializers, which is what its
            // user asked for.
            unsafe { LoadLibraryExA(name.as_ptr(), std::ptr::null_mut(), Self::FLAGS) }
        }

        /// # Safety
        ///
        /// `handle` is of a library that is open.
        pub unsafe fn symbol(handle: *mut c_void, name: &CStr) -> *mut c_void {
            // SAFETY: the caller's promise, and the name ends with zero.
            unsafe { GetProcAddress(handle, name.as_ptr()) }
        }

        /// # Safety
        ///
        /// `handle` is of a library that is open, and not used afterwards.
        pub unsafe fn close(handle: *mut c_void) {
            // SAFETY: the caller's promise.
            unsafe { FreeLibrary(handle) };
        }
    }
}

/// Systems without libraries that are loaded, as WebAssembly.
#[cfg(not(any(unix, windows)))]
mod loader {
    use std::ffi::{CStr, c_void};
    use std::ptr::null_mut;

    pub struct Loader;

    impl Loader {
        pub fn open(_: &CStr) -> *mut c_void {
            null_mut()
        }

        /// # Safety
        ///
        /// None: there is no library.
        pub unsafe fn symbol(_: *mut c_void, _: &CStr) -> *mut c_void {
            null_mut()
        }

        /// # Safety
        ///
        /// None: there is no library.
        pub unsafe fn close(_: *mut c_void) {}
    }
}

impl Library {
    /// Opens the first of `names` that the system finds.
    pub fn open(names: &[&str]) -> Result<Self> {
        let names_with_end = names.iter().filter_map(|name| CString::new(*name).ok());
        let handle = names_with_end.map(|name| Loader::open(&name)).find(|handle| !handle.is_null());
        let missing = || Error::Unavailable(format!("none of these libraries is installed: {}", names.join(", ")));
        handle.map(|handle| Self { handle }).ok_or_else(missing)
    }

    /// The address of a symbol.
    pub fn symbol(&self, name: &CStr) -> Result<*mut c_void> {
        // SAFETY: the library is open as long as this exists.
        let address = unsafe { Loader::symbol(self.handle, name) };
        match address.is_null() {
            true => Err(Error::Unavailable(format!("the library has no `{}`", name.to_string_lossy()))),
            false => Ok(address),
        }
    }

    /// A function of the library.
    ///
    /// # Safety
    ///
    /// `F` is a function pointer type, and the symbol is a function of that type.
    pub unsafe fn function<F: Copy>(&self, name: &CStr) -> Result<F> {
        assert!(size_of::<F>() == size_of::<*mut c_void>(), "a function is taken as a function pointer");
        let address = self.symbol(name)?;
        // SAFETY: the caller says that the symbol has this type, which has the size
        // of an address.
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, F>(&address) })
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: opened once, and closed once. Whoever holds functions of the
        // library holds the library.
        unsafe { Loader::close(self.handle) };
    }
}

/// Waiting for what happens elsewhere.
#[derive(Debug)]
pub struct Blocking;

impl Blocking {
    /// Runs a future to its end, and holds up the thread meanwhile.
    ///
    /// In a browser, this works inside of `run` of `mibri.js`, and is
    /// [`Error::Unavailable`] elsewhere: a page cannot wait.
    pub fn wait<T>(future: impl Future<Output = Result<T>>) -> Result<T> {
        let mut future = pin!(future);
        let sleeper = Sleeper::new();
        let waker = Waker::from(sleeper.clone());
        loop {
            match future.as_mut().poll(&mut Context::from_waker(&waker)) {
                Poll::Ready(result) => return result,
                Poll::Pending => sleeper.sleep()?,
            }
        }
    }
}

/// A thread that waits until it is woken.
#[cfg(not(all(feature = "webgpu", target_arch = "wasm32", not(target_os = "emscripten"))))]
struct Sleeper(std::thread::Thread);

#[cfg(not(all(feature = "webgpu", target_arch = "wasm32", not(target_os = "emscripten"))))]
impl Sleeper {
    fn new() -> Arc<Self> {
        Arc::new(Self(std::thread::current()))
    }

    fn sleep(&self) -> Result<()> {
        std::thread::park();
        Ok(())
    }
}

#[cfg(not(all(feature = "webgpu", target_arch = "wasm32", not(target_os = "emscripten"))))]
impl Wake for Sleeper {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// A call of `run` of `mibri.js`, and whether it was woken since it slept.
#[cfg(all(feature = "webgpu", target_arch = "wasm32", not(target_os = "emscripten")))]
struct Sleeper(AtomicBool);

#[cfg(all(feature = "webgpu", target_arch = "wasm32", not(target_os = "emscripten")))]
impl Sleeper {
    fn new() -> Arc<Self> {
        Arc::new(Self(AtomicBool::new(false)))
    }

    fn sleep(&self) -> Result<()> {
        match self.0.swap(false, Ordering::Relaxed) {
            true => Ok(()),
            false => crate::backend::webgpu::Page::sleep(),
        }
    }
}

#[cfg(all(feature = "webgpu", target_arch = "wasm32", not(target_os = "emscripten")))]
impl Wake for Sleeper {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::Relaxed);
        crate::backend::webgpu::Page::rouse();
    }
}
