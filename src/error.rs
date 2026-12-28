//! What can go wrong.

use crate::device::BackendKind;
use std::fmt;

/// What Mibri's functions return.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// What can go wrong.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// The backend or device does not exist on this machine.
    Unavailable(String),
    /// The kernel means nothing: the message says why.
    Kernel(String),
    /// The backend's own compiler refused a kernel. This is a bug of Mibri or
    /// of the driver.
    Compile {
        /// The backend.
        backend: BackendKind,
        /// The name of the kernel.
        kernel: String,
        /// What the compiler said.
        message: String,
    },
    /// The device has no room for so many bytes. Zero if it does not say for how
    /// many, or if it is the number of textures or samplers that is too large.
    OutOfMemory {
        /// What was asked for.
        bytes: u64,
    },
    /// A function was used in a way it does not support.
    Invalid(String),
    /// A file or directory that the program named could not be read or written.
    File(String),
    /// The driver reported a failure.
    Driver {
        /// The backend.
        backend: BackendKind,
        /// What the driver said.
        message: String,
    },
    /// The device stopped working, for example because a kernel took too long
    /// or it was removed. Nothing works with this [`Device`] any more; what is
    /// needed has to be made anew with another one. With CUDA, HIP and Metal that takes
    /// another process: they refuse everything in this one.
    ///
    /// [`Device`]: crate::Device
    DeviceLost {
        /// The backend.
        backend: BackendKind,
        /// What the driver said.
        message: String,
    },
    /// Waiting took longer than allowed.
    Timeout,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(message) => write!(f, "unavailable: {message}"),
            Self::Kernel(message) => write!(f, "invalid kernel: {message}"),
            Self::Compile { backend, kernel, message } => write!(f, "{backend} cannot compile {kernel}: {message}"),
            Self::OutOfMemory { bytes: 0 } => {
                f.write_str("out of device memory, or of room for more textures or samplers")
            }
            Self::OutOfMemory { bytes } => write!(f, "out of device memory while allocating {bytes} bytes"),
            Self::Invalid(message) => write!(f, "invalid use: {message}"),
            Self::File(message) => f.write_str(message),
            Self::Driver { backend, message } => write!(f, "{backend} failed: {message}"),
            Self::DeviceLost { backend, message } => write!(f, "the {backend} device was lost: {message}"),
            Self::Timeout => f.write_str("timed out"),
        }
    }
}

impl std::error::Error for Error {}
