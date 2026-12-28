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
//! kernel is never used by mistake, and what is missing goes to the next
//! [`Engine`](crate::engine::Engine).

mod compiler;
mod fingerprint;
mod format;
mod profile;

pub use compiler::Precompiler;
pub use fingerprint::{Digest, Fingerprint};
pub use format::Format;
pub use profile::Profile;

use crate::compile::processor::{Instructions, ProcessorCode};
use std::fmt;

/// Code of one kernel for one format.
#[derive(Clone, Copy, Debug)]
pub enum PrecompiledCode {
    /// A function of the program.
    Processor(ProcessorCode),
    /// What the driver takes.
    Bytes(&'static [u8]),
}

/// A kernel in a program.
#[derive(Clone, Copy, Debug)]
pub struct PrecompiledKernel {
    /// What the kernel is found by.
    pub fingerprint: Fingerprint,
    /// What it was compiled to.
    pub code: PrecompiledCode,
}

/// The kernels that were compiled with a program. [`precompiled!`] gives those
/// of a build script, and [`DeviceOptions::precompiled`] takes them.
///
/// [`DeviceOptions::precompiled`]: crate::DeviceOptions::precompiled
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

    /// All kernels in it.
    pub const fn kernels(&self) -> &'static [PrecompiledKernel] {
        self.kernels
    }

    /// The processors that kernels were compiled for, with the lanes of a subgroup.
    pub const fn processors(&self) -> &'static [(Instructions, u32)] {
        self.processors
    }

    /// The code of the kernel with this fingerprint.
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

/// The kernels that the build script of this crate compiled, as a `static`:
///
/// ```ignore
/// mibri::precompiled!(static KERNELS);
/// ```
///
/// Attributes and a visibility can be written before it, as `pub static KERNELS`. There is
/// also a private module of the same name then, so `#[cfg]` belongs in front of the whole macro, and
/// a crate that forbids names like this one for modules needs the other form.
///
/// Without anything in the parentheses it is a value, a [`Precompiled`](crate::Precompiled). That takes longer
/// to build, because Rust's compiler cannot divide what lies inside of a value among threads:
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
    ($(#[$attribute:meta])* $visibility:vis static $name:ident $(;)?) => {
        // (`warnings` are only those that the crate has not made errors.)
        #[allow(warnings, nonstandard_style, unused, unreachable_pub, unsafe_code, unsafe_op_in_unsafe_fn)]
        #[allow(clippy::all, clippy::pedantic, clippy::restriction)]
        mod $name {
            include!(concat!(env!("OUT_DIR"), "/mibri/kernels.rs"));
        }

        $(#[$attribute])*
        $visibility static $name: $crate::Precompiled = $name::PRECOMPILED;
    };
}
