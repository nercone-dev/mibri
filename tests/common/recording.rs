//! Notes the kernels of all tests, and compiles them after each (`.docs/testing.md`).

use super::Devices;
use mibri::backend::Backends;
use mibri::{Device, DeviceInfo, DeviceOptions, Precompiler};
use std::path::PathBuf;
use std::sync::Mutex;

pub struct Recording;

static KERNELS: Mutex<Option<Precompiler>> = Mutex::new(None);

unsafe extern "C" {
    fn atexit(function: extern "C" fn()) -> std::ffi::c_int;
}

impl Recording {
    /// Where the kernels go, if somebody asked for them.
    pub fn directory() -> Option<PathBuf> {
        std::env::var_os("MIBRI_TEST_RECORD").map(PathBuf::from)
    }

    /// The same device, whose kernels are built as if they were to be compiled.
    pub fn device(info: &DeviceInfo, options: DeviceOptions, directory: PathBuf) -> Device {
        let options = DeviceOptions { precompiled: vec![Devices::no_kernels()], ..options };
        let mut kernels = KERNELS.lock().unwrap();
        let precompiler = kernels.get_or_insert_with(|| {
            // SAFETY: the function is a part of the C library.
            assert_eq!(unsafe { atexit(Self::finish) }, 0);
            Precompiler::new(directory.join(env!("CARGO_CRATE_NAME")))
        });
        let backend = precompiler.recorder(Backends::open(info, &options, true).unwrap()).unwrap();
        // SAFETY: it does what Mibri's own backend does.
        unsafe { Device::from_backend(backend, &options) }.unwrap()
    }

    /// Compiles what is new. (Not only when the process ends: by then HIP's
    /// compiler is gone.)
    pub fn compile() {
        if let Ok(mut kernels) = KERNELS.lock()
            && let Some(precompiler) = &mut *kernels
            && let Err(error) = precompiler.finish()
        {
            eprintln!("the kernels were not compiled: {error}");
        }
    }

    extern "C" fn finish() {
        Self::compile();
    }
}
