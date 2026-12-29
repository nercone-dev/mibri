//! Where a backend gets the code of a kernel.

use crate::device::{BackendKind, DeviceOptions, Engines};
use crate::error::{Error, Result};
use crate::ir::Kernel;
use crate::precompile::{Fingerprint, Format, Precompiled, PrecompiledCode};
use std::borrow::Cow;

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
            Some(PrecompiledCode::Bytes(_, bytes)) => Ok(DriverCode::Precompiled(bytes)),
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
