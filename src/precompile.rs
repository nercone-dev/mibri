//! Kernels that are compiled when a program is built.
//!
//! A build script goes through the work of the program on a device that does
//! nothing ([`Precompiler`]), once for each kind of device the program may meet.
//! Every kernel that this device is asked for becomes a part of the program
//! ([`Precompiled`]): for processors as Rust, which the compiler of the program
//! turns into machine code, and for GPUs as what their driver takes.
//!
//! When the program runs, a kernel is recorded as always, and then looked up by
//! everything it is made of ([`Fingerprint`]). So what was compiled for another
//! kernel is never used by mistake, and what is missing is translated or
//! interpreted as if nothing had been compiled.

mod compiler;
mod fingerprint;
mod format;
mod profile;

pub use compiler::Precompiler;
pub use fingerprint::{Digest, Fingerprint};
pub use format::Format;
pub use profile::Profile;

use crate::compile::processor::{Instructions, ProcessorCode};
use crate::device::{BackendKind, DeviceOptions};
use crate::error::{Error, Result};
use crate::ir::Kernel;
use std::fmt;

/// Code of one kernel for one format.
#[derive(Clone, Copy, Debug)]
pub enum PrecompiledCode {
    Processor(ProcessorCode),
    /// What the driver takes.
    Bytes(&'static [u8]),
}

/// A kernel in a program.
#[derive(Clone, Copy, Debug)]
pub struct PrecompiledKernel {
    pub fingerprint: Fingerprint,
    pub code: PrecompiledCode,
}

/// The kernels that were compiled with a program. [`precompiled!`] gives those
/// of a build script, and [`DeviceOptions::precompiled`] takes them.
///
/// [`precompiled!`]: crate::precompiled
#[derive(Clone, Copy)]
pub struct Precompiled {
    /// The processors that kernels were compiled for, with the lanes of a
    /// subgroup.
    processors: &'static [(Instructions, u32)],
    kernels: &'static [PrecompiledKernel],
}

impl Precompiled {
    /// # Safety
    ///
    /// The code is what a [`Precompiler`] made of the kernels with these
    /// fingerprints.
    pub const unsafe fn new(processors: &'static [(Instructions, u32)], kernels: &'static [PrecompiledKernel]) -> Self {
        Self { processors, kernels }
    }

    pub const fn kernels(&self) -> &'static [PrecompiledKernel] {
        self.kernels
    }

    pub const fn processors(&self) -> &'static [(Instructions, u32)] {
        self.processors
    }

    pub fn find(&self, fingerprint: &Fingerprint) -> Option<PrecompiledCode> {
        self.kernels.iter().find(|kernel| kernel.fingerprint == *fingerprint).map(|kernel| kernel.code)
    }
}

impl fmt::Debug for Precompiled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.kernels.len();
        f.debug_struct("Precompiled").field("processors", &self.processors).field("kernels", &count).finish()
    }
}

/// The same kernels at the same place.
impl PartialEq for Precompiled {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.kernels, other.kernels)
    }
}

/// Where a device looks for the code of kernels.
#[derive(Clone, Debug)]
pub struct Supply {
    format: Format,
    precompiled: Vec<&'static Precompiled>,
    is_required: bool,
}

impl Supply {
    pub fn new(format: Format, options: &DeviceOptions) -> Self {
        Self { format, precompiled: options.precompiled.clone(), is_required: options.require_precompiled }
    }

    pub fn format(&self) -> &Format {
        &self.format
    }

    /// The code of a kernel, if there is any. It is an error if there has to be.
    pub fn find(&self, kernel: &Kernel, backend: BackendKind) -> Result<Option<PrecompiledCode>> {
        if self.precompiled.is_empty() && !self.is_required {
            return Ok(None);
        }
        let find = |format: &Format| {
            let fingerprint = Fingerprint::of(format, kernel);
            self.precompiled.iter().find_map(|precompiled| precompiled.find(&fingerprint))
        };
        let code = find(&self.format).or_else(|| find(&self.format.general()?));
        if code.is_none() && self.is_required {
            let message = "it was not compiled with the program, which `DeviceOptions` require".to_owned();
            return Err(Error::Compile { backend, kernel: kernel.name.clone(), message });
        }
        Ok(code)
    }

    /// What the driver takes for a kernel: as it was compiled with the program, or
    /// [`source`](Self::source).
    pub fn bytes(&self, kernel: &Kernel, backend: BackendKind) -> Result<Vec<u8>> {
        match self.find(kernel, backend)? {
            Some(PrecompiledCode::Bytes(bytes)) => Ok(bytes.to_vec()),
            _ => self.source(kernel),
        }
    }

    /// What Mibri writes for a kernel now.
    pub fn source(&self, kernel: &Kernel) -> Result<Vec<u8>> {
        let written = self.format.write(kernel);
        written.map_err(|message| Error::Kernel(format!("{}: {message}", kernel.name)))
    }
}

/// The kernels that the build script of this crate compiled, as a
/// [`Precompiled`](crate::Precompiled) for a `static`:
///
/// ```ignore
/// static KERNELS: mibri::Precompiled = mibri::precompiled!();
/// ```
///
/// The code of the kernels is compiled as a part of the crate, with its options.
/// Without optimization it is slower than interpreting. It is `unsafe` inside, so
/// a crate that forbids that needs another one for its kernels.
#[macro_export]
macro_rules! precompiled {
    () => {
        include!(concat!(env!("OUT_DIR"), "/mibri.rs"))
    };
}
