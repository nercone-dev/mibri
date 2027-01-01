use crate::error::{Error, Result};
use crate::system::Library;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr::{null, null_mut};

/// HIPRTC, the compiler for C++ that comes with HIP.
pub struct Compiler {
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
    error_string: unsafe extern "C" fn(c_int) -> *const c_char,
    _library: Library,
}

impl Compiler {
    /// What makes the compiler keep to what [`crate::ir::Arithmetic`] says, and to
    /// what kernels may do.
    const OPTIONS: [&'static CStr; 6] = [
        c"-std=c++17",
        // Nothing is fused.
        c"-ffp-contract=off",
        // Quotients and roots of `float` are rounded once.
        c"-fhip-fp32-correctly-rounded-divide-sqrt",
        // One buffer can be seen as elements of several types.
        c"-fno-strict-aliasing",
        // A loop need not end. If the compiler took it for granted, it would
        // conclude from that what is not true.
        c"-fno-finite-loops",
        // What looks odd in source that was generated means nothing.
        c"-w",
    ];

    /// Loads the compiler that belongs to a runtime.
    pub fn load(runtime: &Library) -> Result<Self> {
        let library = Self::library(runtime)?;
        // SAFETY: the types follow `hiprtc.h`.
        unsafe {
            Ok(Self {
                create: library.function(c"hiprtcCreateProgram")?,
                compile: library.function(c"hiprtcCompileProgram")?,
                log_size: library.function(c"hiprtcGetProgramLogSize")?,
                log: library.function(c"hiprtcGetProgramLog")?,
                code_size: library.function(c"hiprtcGetCodeSize")?,
                code: library.function(c"hiprtcGetCode")?,
                destroy: library.function(c"hiprtcDestroyProgram")?,
                error_string: library.function(c"hiprtcGetErrorString")?,
                _library: library,
            })
        }
    }

    #[cfg(not(windows))]
    fn library(_: &Library) -> Result<Library> {
        Library::open(&["libhiprtc.so.7", "libhiprtc.so.6"])
    }

    /// There, the name has the version of the runtime in it: `hiprtc0602.dll`
    /// belongs to HIP 6.2.
    #[cfg(windows)]
    fn library(runtime: &Library) -> Result<Library> {
        let mut version = 0;
        // SAFETY: the type follows `hip_runtime_api.h`, and one number is written.
        let code = unsafe {
            let get: unsafe extern "C" fn(*mut c_int) -> c_int = runtime.function(c"hipRuntimeGetVersion")?;
            get(&mut version)
        };
        if code != 0 {
            return Err(Error::Unavailable("HIP does not tell its version".to_owned()));
        }
        // (Ten million times the first number, and a hundred thousand times the
        // second.)
        let (major, minor) = (version / 10_000_000, version / 100_000 % 100);
        Library::open(&[&format!("hiprtc{major:02}{minor:02}.dll")])
    }

    fn check(&self, code: c_int) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: gives a constant string for any number.
        let text = unsafe { (self.error_string)(code) };
        let text = match text.is_null() {
            true => "an unknown error".into(),
            // SAFETY: as above: it ends with zero.
            false => unsafe { CStr::from_ptr(text) }.to_string_lossy(),
        };
        Err(Error::Compile(format!("{text} (hiprtc {code})")))
    }

    /// Compiles source to machine code for an architecture, such as `gfx1201`, or for
    /// the device that the calling thread works with.
    pub fn compile(&self, source: String, architecture: Option<&str>) -> Result<Vec<u8>> {
        let source =
            CString::new(source).map_err(|_| Error::Compile("the source of the kernel has a zero".to_owned()))?;
        let target = architecture.map(|name| CString::new(format!("--offload-arch={name}")));
        let target =
            target.transpose().map_err(|_| Error::Invalid("the name of the architecture has a zero".to_owned()))?;
        let options: Vec<_> = Self::OPTIONS.into_iter().chain(target.as_deref()).map(CStr::as_ptr).collect();
        let mut program = null_mut();
        // SAFETY: the source lives until the call returns; there is no name and no
        // header.
        self.check(unsafe { (self.create)(&mut program, source.as_ptr(), null(), 0, null(), null()) })?;
        // SAFETY: the program exists until it is destroyed here, and the options are
        // strings that end with zero.
        unsafe {
            let compiled = self.check((self.compile)(program, options.len() as c_int, options.as_ptr()));
            let result = match compiled {
                Ok(()) => self.code_of(program),
                Err(error) => Err(Error::Compile(format!("{error}\n{}", self.log_of(program)))),
            };
            (self.destroy)(&mut program);
            result
        }
    }

    /// The machine code of a program.
    ///
    /// # Safety
    ///
    /// The program exists and is compiled.
    unsafe fn code_of(&self, program: *mut c_void) -> Result<Vec<u8>> {
        let mut size = 0;
        // SAFETY: writes one number.
        self.check(unsafe { (self.code_size)(program, &mut size) })?;
        let mut code = vec![0u8; size];
        // SAFETY: there is room for as much as was asked for.
        self.check(unsafe { (self.code)(program, code.as_mut_ptr().cast()) })?;
        Ok(code)
    }

    /// What the compiler said, if anything.
    ///
    /// # Safety
    ///
    /// The program exists.
    unsafe fn log_of(&self, program: *mut c_void) -> String {
        let mut size = 0;
        // SAFETY: writes one number, and then no more than that many bytes.
        let log = unsafe {
            let known = (self.log_size)(program, &mut size) == 0;
            let mut log = vec![0u8; if known { size } else { 0 }];
            if !log.is_empty() {
                (self.log)(program, log.as_mut_ptr().cast());
            }
            log
        };
        String::from_utf8_lossy(&log).trim_end_matches('\0').trim_end().to_owned()
    }
}
