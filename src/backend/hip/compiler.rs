//! HIPRTC, and how kernels get to it.

use super::HIPBackend;
use crate::backend::Supply;
use crate::backend::stream::{ModuleCode, StreamCompiler, StreamDriver};
use crate::compile::c::CWriter;
use crate::device::FileCache;
use crate::error::{Error, Result};
use crate::ir::Kernel;
use crate::precompile::{Format, PrecompiledCode};
use crate::system::Library;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr::null_mut;
use std::sync::OnceLock;

/// Translates kernels and has them compiled, or finds code that was made before.
pub(super) struct HIPCompiler {
    pub(super) supply: Supply,
    /// Where code is kept, and the version of ROCm that makes it. `None` if none is kept.
    pub(super) cache: Option<(FileCache, c_int)>,
}

impl StreamCompiler for HIPCompiler {
    fn compile(&self, kernel: &Kernel, fresh: bool) -> Result<ModuleCode> {
        let format = self.supply.format();
        // (Code that the driver refused is compiled again, from the source.)
        if !fresh && let Some(PrecompiledCode::Bytes(_, bytes)) = self.supply.precompiled(kernel) {
            return Ok(ModuleCode { bytes: bytes.into(), kept: self.supply.engines().jit });
        }
        let source = self.supply.source(kernel)?;
        let options = format.options();
        // Everything the code depends on.
        let key = |version: &c_int| [format!("HIP {version}\n{}\n", options.join("\n")).as_bytes(), &source].concat();
        let kept = self.cache.as_ref().map(|(cache, version)| (cache, key(version)));
        if !fresh && let Some(bytes) = kept.as_ref().and_then(|(cache, key)| cache.get(key)) {
            return Ok(ModuleCode { bytes: bytes.into(), kept: true });
        }
        let bytes = HIPBackend::compile_source(&kernel.name, &source, &options)?;
        if let Some((cache, key)) = kept {
            // The kernel runs all the same when it cannot be kept.
            let _ = cache.put(&key, &bytes);
        }
        Ok(ModuleCode { bytes: bytes.into(), kept: false })
    }

    fn entry(&self) -> &'static str {
        CWriter::ENTRY
    }

    fn format(&self) -> &Format {
        self.supply.format()
    }
}

/// HIPRTC, the compiler that comes with the driver.
pub(super) struct RuntimeCompiler {
    create: unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    compile: unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int,
    log_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    log: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    code_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    code: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    destroy: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    message: unsafe extern "C" fn(c_int) -> *const c_char,
}

impl RuntimeCompiler {
    /// The one of this process. (It is loaded once.)
    pub(super) fn get() -> Result<&'static Self> {
        static COMPILER: OnceLock<Result<RuntimeCompiler>> = OnceLock::new();
        COMPILER.get_or_init(Self::load).as_ref().map_err(Clone::clone)
    }

    fn load() -> Result<Self> {
        let missing = |error: String| Error::Unavailable(format!("no HIPRTC: {error}"));
        let library = Self::library()?;
        // SAFETY: the declarations follow `hiprtc.h`.
        unsafe {
            Ok(Self {
                create: library.get(c"hiprtcCreateProgram").map_err(missing)?,
                compile: library.get(c"hiprtcCompileProgram").map_err(missing)?,
                log_size: library.get(c"hiprtcGetProgramLogSize").map_err(missing)?,
                log: library.get(c"hiprtcGetProgramLog").map_err(missing)?,
                code_size: library.get(c"hiprtcGetCodeSize").map_err(missing)?,
                code: library.get(c"hiprtcGetCode").map_err(missing)?,
                destroy: library.get(c"hiprtcDestroyProgram").map_err(missing)?,
                message: library.get(c"hiprtcGetErrorString").map_err(missing)?,
            })
        }
    }

    #[cfg(not(windows))]
    fn library() -> Result<Library> {
        StreamDriver::library("HIPRTC", &[c"libhiprtc.so.7", c"libhiprtc.so.6"])
    }

    /// There, its name has both numbers of the driver's version: `hiprtc0602.dll` belongs
    /// to `amdhip64_6.dll` of HIP 6.2.
    #[cfg(windows)]
    fn library() -> Result<Library> {
        let version = HIPBackend::version(HIPBackend::driver()?);
        let version =
            version.ok_or_else(|| Error::Unavailable("the HIP driver does not tell its version".to_owned()))?;
        let name = Self::library_name(version);
        let name = CString::new(name).map_err(|error| Error::Unavailable(error.to_string()))?;
        StreamDriver::library("HIPRTC", &[&name])
    }

    /// As HIP's build scripts put it together. (The version is ten million times the first
    /// number, a hundred thousand times the second, and the build.)
    #[cfg(any(windows, test))]
    fn library_name(version: c_int) -> String {
        let (major, minor) = (version / 10_000_000, version / 100_000 % 100);
        format!("hiprtc{major:02}0{minor}.dll")
    }

    /// Compiles source code to machine code. An error has what the compiler says about it.
    pub(super) fn compile(&self, source: &[u8], options: &[String]) -> std::result::Result<Vec<u8>, String> {
        let source = CString::new(source).map_err(|e| e.to_string())?;
        let options: Vec<_> = options.iter().filter_map(|o| CString::new(o.as_str()).ok()).collect();
        let pointers: Vec<_> = options.iter().map(|o| o.as_ptr()).collect();
        let mut program = null_mut();
        let none = std::ptr::null();
        // SAFETY: the strings live until the call returns; no headers.
        self.check(unsafe { (self.create)(&mut program, source.as_ptr(), none, 0, none.cast(), none.cast()) })?;
        // SAFETY: the program exists until it is destroyed here.
        unsafe {
            let compiled = self.check((self.compile)(program, pointers.len() as c_int, pointers.as_ptr()));
            let result = match compiled {
                Ok(()) => self.code_of(program),
                Err(error) => Err(format!("{error}\n{}", self.log_of(program))),
            };
            (self.destroy)(&mut program);
            result
        }
    }

    /// # Safety
    ///
    /// The program must exist, and be compiled.
    unsafe fn code_of(&self, program: *mut c_void) -> std::result::Result<Vec<u8>, String> {
        let mut size = 0;
        // SAFETY: writes one number.
        self.check(unsafe { (self.code_size)(program, &mut size) })?;
        let mut code = vec![0u8; size];
        // SAFETY: there is room for as much as HIPRTC asked for.
        self.check(unsafe { (self.code)(program, code.as_mut_ptr().cast()) })?;
        Ok(code)
    }

    /// What the compiler said, if anything.
    ///
    /// # Safety
    ///
    /// The program must exist.
    unsafe fn log_of(&self, program: *mut c_void) -> String {
        let mut size = 0;
        let mut log = Vec::new();
        // SAFETY: writes one number, and then no more than the size that HIPRTC asked for.
        unsafe {
            if (self.log_size)(program, &mut size) == 0 {
                log.resize(size + 1, 0u8);
                (self.log)(program, log.as_mut_ptr().cast());
            }
        }
        String::from_utf8_lossy(&log).trim_end_matches('\0').to_owned()
    }

    fn check(&self, code: c_int) -> std::result::Result<(), String> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: gives a constant string for any number.
        let text = unsafe { (self.message)(code) };
        if text.is_null() {
            return Err(format!("HIPRTC error {code}"));
        }
        // SAFETY: as above.
        Err(unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::RuntimeCompiler;

    #[test]
    fn compilers_have_the_names_of_amd() {
        assert_eq!(RuntimeCompiler::library_name(60_241_512), "hiprtc0602.dll");
        assert_eq!(RuntimeCompiler::library_name(70_051_831), "hiprtc0700.dll");
    }
}
