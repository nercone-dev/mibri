//! Finds and compiles the kernels of a program.

use super::{Fingerprint, Format, Profile};
use crate::backend::Backend;
use crate::backend::idle::IdleBackend;
use crate::backend::recorder::Recorder;
use crate::compile::c::CWriter;
use crate::compile::processor::precompiled::RustSource;
use crate::compile::processor::{Instructions, Processor};
use crate::device::{BackendKind, Device, DeviceOptions, Lock};
use crate::error::{Error, Result};
use crate::ir::Kernel;
use std::collections::BTreeMap;
use std::fmt::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

type Seen = BTreeMap<Fingerprint, (Format, Kernel)>;

/// Compiles kernels while a program is built.
///
/// ```no_run
/// // build.rs
/// use mibri::prelude::*;
///
/// // The same source as in the program.
/// # /*
/// #[path = "src/kernels.rs"]
/// mod kernels;
/// # */
/// # mod kernels {
/// #     use mibri::prelude::*;
/// #     #[kernel]
/// #     pub fn double(values: &mut [f32]) {
/// #         let i = Global::id().x;
/// #         values[i] = values[i] * 2.0;
/// #     }
/// # }
///
/// fn main() -> mibri::Result<()> {
///     let mut precompiler = mibri::Precompiler::for_build_script()?;
///     for profile in precompiler.processors()? {
///         precompiler.record(profile, |device| {
///             // Whatever the program does with a device. Nothing is computed.
///             let values = device.buffer::<f32>(1)?;
///             device.run(kernels::double(&values), 1)?;
///             Ok(())
///         })?;
///     }
///     precompiler.finish()
/// }
/// ```
pub struct Precompiler {
    directory: PathBuf,
    seen: Arc<Mutex<Seen>>,
    /// The kernels that files were written for, and whether there is code: `false`
    /// where the compiler for a GPU is not installed.
    written: Option<BTreeMap<Fingerprint, bool>>,
}

/// What was written for kernels.
#[derive(Default)]
struct Compiled {
    /// Whether there is code for a kernel.
    written: BTreeMap<Fingerprint, bool>,
    /// Why something is missing, and for which kernels. Without a compiler that is the
    /// same for all.
    complaints: BTreeMap<String, Vec<String>>,
}

impl fmt::Debug for Precompiler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (directory, count) = (&self.directory, self.len());
        f.debug_struct("Precompiler").field("directory", directory).field("kernels", &count).finish_non_exhaustive()
    }
}

impl Precompiler {
    /// The file with an expression, which [`precompiled!`](crate::precompiled) gives as a value.
    const FILE: &'static str = "mibri.rs";
    /// The directory beside it with a file for each kernel.
    const CODE: &'static str = "mibri";
    /// The file there that puts them together, which
    /// [`precompiled!`](crate::precompiled) makes a module of.
    const MODULE: &'static str = "kernels.rs";

    /// Writes to a directory: the file `mibri.rs`, and beside it the directory `mibri` with
    /// `kernels.rs` and a file for each kernel.
    pub fn new(directory: impl Into<PathBuf>) -> Self {
        Self { directory: directory.into(), seen: Arc::default(), written: None }
    }

    /// Writes to where Cargo wants files of build scripts.
    pub fn for_build_script() -> Result<Self> {
        Ok(Self::new(Self::variable("OUT_DIR")?))
    }

    fn variable(name: &str) -> Result<String> {
        std::env::var(name).map_err(|error| Error::Invalid(format!("{name}, which Cargo sets: {error}")))
    }

    /// Every processor that the program is built for, as Cargo tells build
    /// scripts: two kinds on x86-64, and otherwise one.
    pub fn processors(&self) -> Result<Vec<Profile>> {
        let [arch, vendor] = ["CARGO_CFG_TARGET_ARCH", "CARGO_CFG_TARGET_VENDOR"].map(Self::variable);
        let [features, atomics] = ["CARGO_CFG_TARGET_FEATURE", "CARGO_CFG_TARGET_HAS_ATOMIC"]
            .map(|name| std::env::var(name).unwrap_or_default());
        let processors = Processor::of_target(&arch?, &vendor?, &features, &atomics);
        processors.into_iter().map(|processor| Profile::processor(processor, Processor::LANES)).collect()
    }

    /// Goes through the work of a program on a device that looks like `profile`
    /// and runs no kernels: what is read is what the host wrote or copied there, and
    /// zero elsewhere, also in textures. Kernels that are used, those of algorithms and
    /// draws among them, are noted.
    pub fn record(&mut self, profile: Profile, program: impl FnOnce(&Device) -> Result<()>) -> Result<()> {
        let backend: Arc<dyn Backend> = Arc::new(IdleBackend::new(profile));
        let backend = self.recorder(backend)?;
        // SAFETY: the backend keeps allocations as it should. What it copies and fills is
        // done when a submission returns, one after the other.
        let device = unsafe { Device::from_backend(backend, &DeviceOptions::default()) }?;
        program(&device)?;
        device.wait()
    }

    /// A backend that does what another one does, and whose kernels are noted. A
    /// device of the CPU backend that interprets has other kernels, and is refused.
    pub fn recorder(&self, backend: Arc<dyn Backend>) -> Result<Arc<dyn Backend>> {
        let profile = backend.profile();
        let Profile { target, format, .. } =
            profile.ok_or_else(|| Error::Invalid("no kernels can be compiled ahead for the backend".to_owned()))?;
        if target != *backend.target() {
            return Err(Error::Invalid("the device builds kernels to interpret them, not to compile them".to_owned()));
        }
        let seen = self.seen.clone();
        Ok(Arc::new(Recorder::new(backend, move |kernel: &Kernel| {
            let fingerprint = Fingerprint::of(&format, kernel);
            Lock::get(&seen).entry(fingerprint).or_insert_with(|| (format.clone(), kernel.clone()));
        })))
    }

    /// The kernels that were noted, in order.
    pub fn fingerprints(&self) -> Vec<Fingerprint> {
        Lock::get(&self.seen).keys().copied().collect()
    }

    /// How many kernels were noted.
    pub fn len(&self) -> usize {
        Lock::get(&self.seen).len()
    }

    /// Whether no kernel was noted yet.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Compiles what was noted, and writes the file for
    /// [`precompiled!`](crate::precompiled). After more was noted this can be
    /// done again, and then only compiles what is new.
    pub fn finish(&mut self) -> Result<()> {
        let code = self.directory.join(Self::CODE);
        if self.written.is_none() {
            if code.exists() {
                // What an earlier run of the build script left.
                Self::clean(&code).map_err(|error| Self::failed(&code, error))?;
            }
            std::fs::create_dir_all(&code).map_err(|error| Self::failed(&code, error))?;
        }
        let written = self.written.get_or_insert_default();
        let seen = Lock::get(&self.seen);
        written.extend(Self::compile_all(&seen, written, &code)?);
        // (Cargo tells build scripts how the program is compiled.)
        let is_optimized = std::env::var("OPT_LEVEL").is_ok_and(|level| level != "0");
        let mut processors: Vec<(Instructions, u32)> = Vec::new();
        let (mut functions, mut entries) = (String::new(), String::new());
        for (index, (fingerprint, (format, kernel))) in seen.iter().enumerate() {
            let code = if let Format::Processor { instructions, lanes } = format {
                if !processors.contains(&(*instructions, *lanes)) {
                    processors.push((*instructions, *lanes));
                }
                // Compilers divide their work by modules, and the time that Rust's takes for a file
                // grows with the square of its size.
                let name = format!("kernel_{index}");
                let _ = writeln!(
                    functions,
                    "/// {}\nmod {name} {{\n    use super::*;\n    include!(\"{fingerprint}.rs\");\n}}",
                    kernel.name.escape_debug()
                );
                format!(
                    "Processor(ProcessorCode::new({name}::run, {name}::CONTEXT_SIZE, {name}::NUMBERS, {is_optimized}))"
                )
            } else if written.get(fingerprint) == Some(&false) {
                continue;
            } else {
                // (Rust looks beside the file that says so.)
                format!("Bytes(include_bytes!(\"{fingerprint}\"))")
            };
            let _ = writeln!(
                entries,
                "    PrecompiledKernel {{ fingerprint: Fingerprint({:?}), code: PrecompiledCode::{code} }},",
                fingerprint.0
            );
        }
        let processors: Vec<_> = processors
            .into_iter()
            .map(|(instructions, lanes)| format!("(Instructions::{instructions:?}, {lanes})"))
            .collect();
        let module = format!(
            "// Written by Mibri.\n\
             use ::mibri::compile::processor::Instructions;\n\
             use ::mibri::compile::processor::precompiled::{{ProcessorCode, lanes::*}};\n\
             use ::mibri::precompile::{{Fingerprint, Precompiled, PrecompiledCode, PrecompiledKernel}};\n\n\
             {functions}\
             const PROCESSORS: &[(Instructions, u32)] = &[{}];\n\
             // SAFETY: the functions were written for the kernels with these fingerprints.\n\
             const KERNELS: &[PrecompiledKernel] = unsafe {{ &[\n{entries}] }};\n\
             // SAFETY: as above.\n\
             pub const PRECOMPILED: Precompiled = unsafe {{ Precompiled::new(PROCESSORS, KERNELS) }};\n",
            processors.join(", ")
        );
        let expression = format!(
            "// Written by Mibri.\n{{\n\
             #[allow(warnings, unused, unreachable_pub, unsafe_code, unsafe_op_in_unsafe_fn)]\n\
             #[allow(clippy::all, clippy::pedantic, clippy::restriction)]\n\
             mod kernels {{\n    include!(\"{}/{}\");\n}}\nkernels::PRECOMPILED\n}}\n",
            Self::CODE,
            Self::MODULE
        );
        for (path, text) in [(code.join(Self::MODULE), module), (self.directory.join(Self::FILE), expression)] {
            std::fs::write(&path, text).map_err(|error| Self::failed(&path, error))?;
        }
        Ok(())
    }

    /// Removes the code of kernels from a directory, and nothing else: it may be
    /// one of the user's that has the same name.
    fn clean(code: &Path) -> std::io::Result<()> {
        for entry in std::fs::read_dir(code)? {
            let entry = entry?;
            let name = entry.file_name();
            let is_ours = name.to_str().is_some_and(|name| {
                let name = [".metallib", ".metal", ".rs"].iter().find_map(|end| name.strip_suffix(end)).unwrap_or(name);
                name.len() == 2 * size_of::<Fingerprint>() && name.bytes().all(|byte| byte.is_ascii_hexdigit())
            });
            if is_ours && entry.file_type()?.is_file() {
                std::fs::remove_file(entry.path())?;
            }
        }
        Ok(())
    }

    fn failed(path: &Path, error: std::io::Error) -> Error {
        Error::File(format!("{}: {error}", path.display()))
    }

    /// Writes a file for each kernel. Some compilers for GPUs take a good part of a
    /// second for each, so several run at once.
    fn compile_all(
        seen: &Seen,
        written: &BTreeMap<Fingerprint, bool>,
        directory: &Path,
    ) -> Result<BTreeMap<Fingerprint, bool>> {
        let is_wanted = |(fingerprint, _): &(&Fingerprint, &(Format, Kernel))| !written.contains_key(*fingerprint);
        let kernels: Vec<_> = seen.iter().filter(is_wanted).collect();
        let next = AtomicUsize::new(0);
        let compiled = Mutex::new(Compiled::default());
        let complain = |kernel: &Kernel, message: &str| {
            let message = message.lines().next().unwrap_or_default().to_owned();
            Lock::get(&compiled).complaints.entry(message).or_default().push(kernel.name.clone());
        };
        let work = || -> Result<()> {
            while let Some((fingerprint, (format, kernel))) = kernels.get(next.fetch_add(1, Ordering::Relaxed)) {
                let path = directory.join(fingerprint.to_string());
                let bytes = match Self::compile(format, kernel, &path, |message| complain(kernel, message)) {
                    // The device compiles the kernel, as it would without a build script.
                    Err(Error::Unavailable(message)) => {
                        complain(kernel, &message);
                        None
                    }
                    result => Some(result?),
                };
                if let Some(bytes) = &bytes {
                    let is_rust = matches!(format, Format::Processor { .. });
                    let path = if is_rust { path.with_extension("rs") } else { path };
                    std::fs::write(&path, bytes).map_err(|error| Self::failed(&path, error))?;
                }
                Lock::get(&compiled).written.insert(**fingerprint, bytes.is_some());
            }
            Ok(())
        };
        let threads = std::thread::available_parallelism().map_or(1, usize::from).min(kernels.len());
        std::thread::scope(|scope| {
            let threads: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
            threads.into_iter().try_for_each(|thread| {
                let ended = Err(Error::Invalid("a panic ended the compilation of kernels".to_owned()));
                thread.join().unwrap_or(ended)
            })
        })?;
        let Compiled { written, complaints } = std::mem::take(&mut *Lock::get(&compiled));
        for (message, kernels) in complaints {
            let others = if kernels.len() > 1 { format!(" and {} more", kernels.len() - 1) } else { String::new() };
            println!("cargo::warning=no machine code of {}{others}: {message}", kernels[0]);
        }
        Ok(written)
    }

    /// What the compiler of the program takes for a processor, and a driver with the least left to do.
    /// [`Error::Unavailable`] if there is no compiler, and `complain` is told if there is
    /// something in its place.
    fn compile(format: &Format, kernel: &Kernel, path: &Path, complain: impl Fn(&str)) -> Result<Vec<u8>> {
        if let Format::Processor { .. } = format {
            let refused = |message| Error::Compile { backend: BackendKind::CPU, kernel: kernel.name.clone(), message };
            let source = format.rust("run", kernel).map_err(refused)?;
            let RustSource { text, context_size, numbers } = source;
            let constants =
                format!("pub const CONTEXT_SIZE: u32 = {context_size};\npub const NUMBERS: u32 = {numbers};\n");
            return Ok((constants + &text).into_bytes());
        }
        let source = format.write(kernel);
        let source = source.map_err(|message| Error::Kernel(format!("{}: {message}", kernel.name)))?;
        match format {
            Format::Metal => Ok(Self::metal_library(kernel, &source, path).unwrap_or_else(|message| {
                // The device compiles the source instead, as it would without this.
                complain(&message);
                source
            })),
            Format::HIP { .. } => Self::hip_code(format, kernel, &source),
            _ => Ok(source),
        }
    }

    /// Compiles with the tools of Xcode, which have to be installed.
    fn metal_library(kernel: &Kernel, source: &[u8], path: &Path) -> std::result::Result<Vec<u8>, String> {
        let system = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_else(|_| "macos".to_owned());
        let kind = std::env::var("CARGO_CFG_TARGET_ABI").unwrap_or_default();
        let has_tensors = CWriter::has_tensors(kernel);
        let (sdk, name, oldest, suffix) = match (system.as_str(), kind.as_str()) {
            ("ios", "macabi") => ("macosx", "ios", "18.0", "-macabi"),
            ("ios", "sim") => ("iphonesimulator", "ios", "18.0", "-simulator"),
            ("ios", _) => ("iphoneos", "ios", "18.0", ""),
            ("tvos", "sim") => ("appletvsimulator", "tvos", "18.0", "-simulator"),
            ("tvos", _) => ("appletvos", "tvos", "18.0", ""),
            ("visionos", "sim") => ("xrsimulator", "xros", "2.0", "-simulator"),
            ("visionos", _) => ("xros", "xros", "2.0", ""),
            _ => ("macosx", "macos", "15.0", ""),
        };
        // The oldest system that Mibri runs on, so that the library does not ask for the
        // newest, or that has the tensors (`MetalBackend::has_tensors`). For older ones
        // Apple's headers take another way, whose products are wrong, without a warning.
        let version = if has_tensors { "26.2" } else { oldest };
        let target = format!("{name}{version}{suffix}");
        let [from, to] = ["metal", "metallib"].map(|extension| path.with_extension(extension));
        std::fs::write(&from, source).map_err(|error| error.to_string())?;
        let version = if has_tensors { "metal4.0" } else { "metal3.2" };
        let result = Command::new("xcrun")
            .args(["-sdk", sdk, "metal", &format!("-std={version}"), "-target", &format!("air64-apple-{target}")])
            // The same as `Context::library` of the Metal backend asks for.
            .args(["-fmetal-math-mode=safe", "-fmetal-math-fp32-functions=precise", "-fpreserve-invariance"])
            .args(["-w", "-o"])
            .args([&to, &from])
            .output();
        let output = result.map_err(|error| error.to_string())?;
        let library = if output.status.success() {
            std::fs::read(&to).map_err(|error| error.to_string())
        } else {
            Err(String::from_utf8_lossy(&output.stderr).trim().to_owned())
        };
        [from, to].iter().for_each(|file| {
            let _ = std::fs::remove_file(file);
        });
        library
    }

    #[cfg(all(feature = "hip", any(target_os = "linux", windows), target_pointer_width = "64"))]
    fn hip_code(format: &Format, kernel: &Kernel, source: &[u8]) -> Result<Vec<u8>> {
        crate::backend::hip::HIPBackend::compile_source(&kernel.name, source, &format.options())
    }

    #[cfg(not(all(feature = "hip", any(target_os = "linux", windows), target_pointer_width = "64")))]
    fn hip_code(_format: &Format, _kernel: &Kernel, _source: &[u8]) -> Result<Vec<u8>> {
        Err(Error::Unavailable("kernels for HIP are compiled on Linux or Windows, with the feature `hip`".to_owned()))
    }
}
