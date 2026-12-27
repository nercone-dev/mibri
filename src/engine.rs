//! The ways a kernel gets to run, and which of them a device takes.
//!
//! | | When | Processors | GPUs |
//! |---|---|---|---|
//! | [`Engine::Precompiled`] | With the program | Machine code, by the compiler of the program | What a driver takes with the least left to do |
//! | [`Engine::JIT`] | When a kernel is first used | Machine code, by Cranelift (feature `jit`) | Source or SPIR-V, by the driver |
//! | [`Engine::Interpreter`] | Never | Steps that are a part of this library | |
//!
//! A device takes the first of them that it can, in this order: a kernel that was
//! compiled with the program, then a compiler of its own, and the interpreter
//! where programs may make no code. [`Engines`] says which ones it may take at
//! all. [`precompile`](crate::precompile) is about the first of them.

use crate::device::{BackendKind, DeviceOptions};
use crate::error::{Error, Result};
use crate::ir::Kernel;
use crate::precompile::{Fingerprint, Format, Precompiled, PrecompiledCode};
use std::borrow::Cow;
use std::fmt;

/// A way for kernels to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Engine {
    /// Compiled together with the program ([`Precompiler`](crate::Precompiler)).
    Precompiled,
    /// Compiled while the program runs.
    JIT,
    /// Gone through step by step. Only processors do this.
    Interpreter,
}

impl Engine {
    /// All of them, the best first.
    pub const ALL: [Self; 3] = [Self::Precompiled, Self::JIT, Self::Interpreter];
}

impl fmt::Display for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Precompiled => "precompiled",
            Self::JIT => "JIT",
            Self::Interpreter => "interpreter",
        })
    }
}

/// The engines that a device may use. It takes the best of them for each kernel,
/// and refuses kernels that none of them can run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Engines {
    /// Whether [`Engine::Precompiled`] is allowed.
    pub precompiled: bool,
    /// Whether [`Engine::JIT`] is allowed.
    pub jit: bool,
    /// Whether [`Engine::Interpreter`] is allowed.
    pub interpreter: bool,
}

impl Engines {
    /// Every engine.
    pub const ALL: Self = Self { precompiled: true, jit: true, interpreter: true };
    /// No engine. A device that is opened with this runs nothing.
    pub const NONE: Self = Self { precompiled: false, jit: false, interpreter: false };

    /// One of them, and no other in its place: to find kernels that a build script
    /// does not know ([`Engine::Precompiled`]), or to compare engines.
    pub const fn only(engine: Engine) -> Self {
        match engine {
            Engine::Precompiled => Self { precompiled: true, ..Self::NONE },
            Engine::JIT => Self { jit: true, ..Self::NONE },
            Engine::Interpreter => Self { interpreter: true, ..Self::NONE },
        }
    }

    /// Whether this one is allowed.
    pub const fn contains(self, engine: Engine) -> bool {
        match engine {
            Engine::Precompiled => self.precompiled,
            Engine::JIT => self.jit,
            Engine::Interpreter => self.interpreter,
        }
    }
}

/// All of them.
impl Default for Engines {
    fn default() -> Self {
        Self::ALL
    }
}

/// Such as "precompiled or JIT".
impl fmt::Display for Engines {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut is_first = true;
        for engine in Engine::ALL.into_iter().filter(|engine| self.contains(*engine)) {
            let before = if is_first { "" } else { " or " };
            write!(f, "{before}{engine}")?;
            is_first = false;
        }
        if is_first { f.write_str("none") } else { Ok(()) }
    }
}

/// What the driver of a GPU gets for a kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DriverCode {
    /// What was compiled with the program.
    Precompiled(&'static [u8]),
    /// What Mibri writes now, for the driver to compile.
    Source(Vec<u8>),
}

impl DriverCode {
    /// What the driver gets.
    pub fn bytes(&self) -> &[u8] {
        match self {
            Self::Precompiled(bytes) => bytes,
            Self::Source(bytes) => bytes,
        }
    }

    /// The same without a copy.
    pub fn into_bytes(self) -> Cow<'static, [u8]> {
        match self {
            Self::Precompiled(bytes) => bytes.into(),
            Self::Source(bytes) => bytes.into(),
        }
    }
}

/// Where a device looks for the code of kernels.
#[derive(Clone, Debug)]
pub struct Supply {
    format: Format,
    precompiled: Vec<&'static Precompiled>,
    engines: Engines,
}

impl Supply {
    /// Looks among the kernels and engines that the options name.
    pub fn new(format: Format, options: &DeviceOptions) -> Self {
        Self { format, precompiled: options.precompiled.clone(), engines: options.engines }
    }

    /// What the device takes kernels as.
    pub fn format(&self) -> &Format {
        &self.format
    }

    /// The engines that the device may use.
    pub fn engines(&self) -> Engines {
        self.engines
    }

    /// The code that was compiled with the program, if there is any and the device
    /// may use it.
    pub fn precompiled(&self, kernel: &Kernel) -> Option<PrecompiledCode> {
        if !self.engines.precompiled || self.precompiled.is_empty() {
            return None;
        }
        let find = |format: &Format| {
            let fingerprint = Fingerprint::of(format, kernel);
            self.precompiled.iter().find_map(|precompiled| precompiled.find(&fingerprint))
        };
        find(&self.format).or_else(|| find(&self.format.general()?))
    }

    /// What the driver of a GPU gets for a kernel, by the best engine.
    pub fn code(&self, kernel: &Kernel) -> Result<DriverCode> {
        match self.precompiled(kernel) {
            Some(PrecompiledCode::Bytes(bytes)) => Ok(DriverCode::Precompiled(bytes)),
            _ => self.source(kernel).map(DriverCode::Source),
        }
    }

    /// What Mibri writes for a kernel now, for the driver to compile. An error if
    /// the device may not do that.
    pub fn source(&self, kernel: &Kernel) -> Result<Vec<u8>> {
        if !self.engines.jit {
            return Err(self.refusal(kernel, None));
        }
        let written = self.format.write(kernel);
        written.map_err(|message| Error::Kernel(format!("{}: {message}", kernel.name)))
    }

    /// The error for a kernel that no engine of the device runs, and why the last
    /// one that was tried did not.
    pub fn refusal(&self, kernel: &Kernel, reason: Option<&str>) -> Error {
        let backend = self.format.backend();
        let looked = self.engines.precompiled.then_some("it was not compiled with the program");
        let reasons: Vec<_> = looked.into_iter().chain(reason).collect();
        let reasons = if reasons.is_empty() { "no engine is left" } else { &reasons.join("; ") };
        // (Only processors have an interpreter.)
        let has_interpreter = backend == BackendKind::CPU;
        let allowed = Engines { interpreter: self.engines.interpreter && has_interpreter, ..self.engines };
        let message = format!("{reasons} (engines that `DeviceOptions` allow: {allowed})");
        Error::Compile { backend, kernel: kernel.name.clone(), message }
    }
}
