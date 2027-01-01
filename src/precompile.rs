//! Kernels that are compiled together with a program.
//!
//! A build script goes through the work of the program once, on a device that
//! computes nothing ([`Precompiler::record`]). Every kernel that this device is
//! asked for is written into the directory of the build, and
//! [`crate::precompiled!`] makes them a part of the program. A device that is given
//! them finds each by a fingerprint of all that the kernel is made of, so a kernel
//! that has changed is never mistaken for its old code.

use crate::backend::idle::IdleBackend;
use crate::compile::{Format, RowFunction};
use crate::device::{BackendKind, Device, DeviceInfo};
use crate::error::{Error, Result};
use crate::ir::{Fingerprint, Kernel, Shape, Target};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

/// What a kernel was compiled to.
#[derive(Clone, Copy, Debug)]
pub enum Code {
    /// Machine code for the processor that the program runs on.
    Row(RowFunction),
    /// What the driver of a device takes.
    Bytes(&'static [u8]),
}

/// The kernels that a build script compiled, each with the fingerprint that it is
/// found by.
#[derive(Clone, Copy, Debug)]
pub struct Precompiled {
    /// Sorted by the fingerprint.
    kernels: &'static [([u8; 32], Code)],
}

impl Precompiled {
    /// The kernels of a program, sorted by the fingerprint. [`Precompiler`] writes
    /// the call.
    ///
    /// # Safety
    ///
    /// Each code is what the kernel with that fingerprint was compiled to: devices
    /// run it with the arguments of the kernel.
    pub const unsafe fn new(kernels: &'static [([u8; 32], Code)]) -> Self {
        Self { kernels }
    }

    /// The code of a kernel, if it is among these.
    pub fn find(&self, fingerprint: &Fingerprint) -> Option<Code> {
        let found = self.kernels.binary_search_by(|(other, _)| other.cmp(&fingerprint.0)).ok()?;
        Some(self.kernels[found].1)
    }
}

/// A device that a program expects, which need not be there when it is built.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Profile {
    pub info: DeviceInfo,
    pub target: Target,
    /// What its kernels are compiled to.
    pub format: Format,
    /// The architecture that they are compiled to machine code for, besides
    /// ([`Profile::hip`]).
    pub architecture: Option<String>,
}

impl Profile {
    fn new(backend: BackendKind, target: Target, format: Format) -> Self {
        let name = format!("{backend} (rehearsal)");
        let info = DeviceInfo { backend, name, index: 0, memory: 0, float64: target.float64, atomic64: target.atomic64 };
        Self { info, target, format, architecture: None }
    }

    /// The processor that the program is built for.
    pub fn processor() -> Self {
        Self::new(BackendKind::CPU, Target::processor(), Format::Rust)
    }

    /// A GPU of Metal, whose kernels come with the program as source.
    #[cfg(feature = "metal")]
    pub fn metal() -> Self {
        Self::new(BackendKind::Metal, crate::compile::c::Dialect::MSL.target(), Format::MSL)
    }

    /// A device of Vulkan, whose kernels come with the program as SPIR-V.
    ///
    /// `float64` and `atomic64` say what the kernels may use. A device that lacks
    /// one of them takes all kernels that do without, and refuses the others; a
    /// profile without them refuses those when the program is built.
    #[cfg(feature = "vulkan")]
    pub fn vulkan(float64: bool, atomic64: bool) -> Self {
        Self::new(BackendKind::Vulkan, Target::gpu(float64, atomic64), Format::SPIRV)
    }

    /// A GPU of NVIDIA, whose kernels come with the program as PTX.
    #[cfg(feature = "cuda")]
    pub fn cuda() -> Self {
        Self::new(BackendKind::CUDA, Target::gpu(true, true), Format::PTX)
    }

    /// A GPU of AMD of an architecture, such as `gfx1201`: its kernels become machine
    /// code. All others get the source that comes with it, which HIP takes a fifth of
    /// a second to compile, for each kernel and each time that a program runs.
    ///
    /// The machine that builds needs ROCm, and no GPU. Without ROCm there is a warning,
    /// and only the source. Settings after a colon, as in `gfx90a:xnack+`, are left out:
    /// the code runs with any.
    #[cfg(feature = "hip")]
    pub fn hip(architecture: &str) -> Self {
        let profile = Self::new(BackendKind::HIP, Target::gpu(true, true), Format::HIP);
        let name = architecture.split(':').next().unwrap_or_default();
        Self { architecture: Some(name.to_owned()), ..profile }
    }

    /// A device of WebGPU, whose kernels come with the program as WGSL.
    ///
    /// The kernels may take as many buffers as every browser binds.
    #[cfg(feature = "webgpu")]
    pub fn webgpu() -> Self {
        Self::new(BackendKind::WebGPU, crate::compile::wgsl::Writer::target(8), Format::WGSL)
    }

    /// The profile of a device that is there. (One of HIP does not tell its
    /// architecture: see [`Profile::hip`].)
    pub fn of(device: &Device) -> Result<Self> {
        let info = device.info();
        match info.backend {
            BackendKind::CPU => Ok(Self::processor()),
            #[cfg(feature = "metal")]
            BackendKind::Metal => Ok(Self::metal()),
            #[cfg(feature = "vulkan")]
            BackendKind::Vulkan => Ok(Self::vulkan(info.float64, info.atomic64)),
            #[cfg(feature = "cuda")]
            BackendKind::CUDA => Ok(Self::cuda()),
            #[cfg(feature = "webgpu")]
            BackendKind::WebGPU => Ok(Self::webgpu()),
            #[allow(unreachable_patterns)]
            backend => Err(Error::Unavailable(format!("this build has no kernels for {backend}"))),
        }
    }
}

/// Collects the kernels of a program in a build script, and writes them to where
/// [`crate::precompiled!`] takes them from.
#[derive(Debug)]
pub struct Precompiler {
    directory: PathBuf,
    /// The source of each kernel for processors, and the file of each other one.
    kernels: BTreeMap<Fingerprint, (Format, String)>,
}

impl Precompiler {
    /// The name of the file that [`crate::precompiled!`] includes.
    pub const FILE: &'static str = "kernels.rs";

    /// For a build script: writes to the directory that Cargo gave it (`OUT_DIR`).
    pub fn for_build_script() -> Result<Self> {
        let out = std::env::var_os("OUT_DIR");
        let out = out.ok_or_else(|| Error::File("OUT_DIR is not set: this is for build scripts".to_owned()))?;
        Self::new(Path::new(&out).join("mibri"))
    }

    /// Writes to a directory, which is made if it does not exist. ([`crate::precompiled!`]
    /// takes the kernels from where [`Precompiler::for_build_script`] writes them.)
    pub fn new(directory: impl Into<PathBuf>) -> Result<Self> {
        let directory = directory.into();
        std::fs::create_dir_all(&directory).map_err(|error| Self::failure(&directory, error))?;
        Ok(Self { directory, kernels: BTreeMap::new() })
    }

    fn failure(path: &Path, error: std::io::Error) -> Error {
        Error::File(format!("{}: {error}", path.display()))
    }

    /// Runs `rehearse` with a device that looks like `profile` and computes
    /// nothing, and keeps every kernel that the device is asked for.
    ///
    /// `rehearse` does what the program will do with its device. Only its kernels
    /// matter: buffers can be small, and no result is right.
    pub fn record(&mut self, profile: &Profile, rehearse: impl FnOnce(&Device) -> Result<()>) -> Result<()> {
        let kernels = Arc::new(Mutex::new(Vec::new()));
        let backend = IdleBackend::new(profile.info.clone(), profile.target.clone(), kernels.clone());
        rehearse(&Device::from_backend(Box::new(backend)))?;
        let kernels = std::mem::take(&mut *kernels.lock().unwrap_or_else(PoisonError::into_inner));
        for kernel in &kernels {
            self.add(kernel, profile.format)?;
        }
        let Some(architecture) = &profile.architecture else { return Ok(()) };
        for kernel in &kernels {
            match self.add_machine_code(kernel, architecture) {
                // It is missing for all of them.
                Err(Error::Unavailable(reason)) => {
                    println!("cargo::warning=kernels for {architecture} are not compiled ahead: {reason}");
                    return Ok(());
                }
                other => other?,
            }
        }
        Ok(())
    }

    /// Adds a kernel as machine code for an architecture of AMD's GPUs. Without ROCm
    /// that is unavailable.
    fn add_machine_code(&mut self, kernel: &Kernel, architecture: &str) -> Result<()> {
        let fingerprint = Fingerprint::of(kernel, &Format::machine(architecture));
        if self.kernels.contains_key(&fingerprint) {
            return Ok(());
        }
        #[cfg(all(feature = "hip", any(target_os = "linux", windows), target_pointer_width = "64"))]
        let code = crate::backend::hip::HIPBackend::compile(kernel, architecture);
        #[cfg(not(all(feature = "hip", any(target_os = "linux", windows), target_pointer_width = "64")))]
        let code: Result<Vec<u8>> = Err(Error::Unavailable("ROCm does not run on this system".to_owned()));
        self.keep(fingerprint, Format::HIP, code?)
    }

    /// Writes the bytes of a kernel to a file of their own.
    fn keep(&mut self, fingerprint: Fingerprint, format: Format, bytes: Vec<u8>) -> Result<()> {
        let name = format!("{fingerprint}.{}", format.name());
        let path = self.directory.join(&name);
        std::fs::write(&path, bytes).map_err(|error| Self::failure(&path, error))?;
        self.kernels.insert(fingerprint, (format, name));
        Ok(())
    }

    /// Adds a kernel that is in the form that engines take ([`Kernel::lower`]).
    pub fn add(&mut self, kernel: &Kernel, format: Format) -> Result<()> {
        let fingerprint = format.fingerprint(kernel);
        if self.kernels.contains_key(&fingerprint) {
            return Ok(());
        }
        let name = format!("kernel_{fingerprint}");
        let bytes = format.write(kernel, &name)?;
        match (format, kernel.shape) {
            (Format::Rust, Shape::Row) => {
                let source = String::from_utf8(bytes).map_err(|_| Error::Compile("the kernel is no text".to_owned()))?;
                self.kernels.insert(fingerprint, (format, source));
                Ok(())
            }
            (Format::Rust, Shape::Invocation) => Err(Error::Compile("kernels for rows become Rust".to_owned())),
            _ => self.keep(fingerprint, format, bytes),
        }
    }

    /// Writes the file that [`crate::precompiled!`] includes.
    pub fn finish(self) -> Result<()> {
        let mut table = String::new();
        let mut functions = String::new();
        for (fingerprint, (format, code)) in &self.kernels {
            let code = match format {
                Format::Rust => {
                    functions.push_str(code);
                    functions.push('\n');
                    format!("::mibri::precompile::Code::Row(kernel_{fingerprint})")
                }
                _ => format!("::mibri::precompile::Code::Bytes(include_bytes!(concat!(env!(\"OUT_DIR\"), \"/mibri/{code}\")))"),
            };
            let _ = writeln!(table, "        ({:?}, {code}),", fingerprint.0);
        }
        let source = format!(
            "// Written by mibri::Precompiler. The kernels of the program, compiled with it.\n\n\
             // SAFETY: each code was written from the kernel with that fingerprint.\n\
             pub static PRECOMPILED: ::mibri::Precompiled = unsafe {{\n    ::mibri::Precompiled::new(&[\n{table}    ])\n}};\n\n\
             {functions}"
        );
        let path = self.directory.join(Self::FILE);
        std::fs::write(&path, source).map_err(|error| Self::failure(&path, error))
    }
}

/// Makes the kernels that the build script compiled a part of the program:
/// `mibri::precompiled!(static KERNELS);` gives a `static KERNELS: Precompiled`
/// for [`crate::DeviceOptions::precompiled`].
///
/// (It also makes a private module of the same name, which holds the kernels.)
#[macro_export]
macro_rules! precompiled {
    ($(#[$attribute:meta])* $visibility:vis static $name:ident) => {
        #[allow(warnings, arithmetic_overflow, clippy::all, non_snake_case)]
        mod $name {
            include!(concat!(env!("OUT_DIR"), "/mibri/kernels.rs"));
        }

        $(#[$attribute])*
        $visibility static $name: $crate::Precompiled = $name::PRECOMPILED;
    };
}
