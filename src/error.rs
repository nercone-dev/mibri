use crate::device::BackendKind;
use std::fmt;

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
    Compile { backend: BackendKind, kernel: String, message: String },
    /// The device has no room for so many bytes.
    OutOfMemory { bytes: u64 },
    /// A function was used in a way it does not support.
    Invalid(String),
    /// The driver reported a failure.
    Driver { backend: BackendKind, message: String },
    /// Waiting took longer than allowed.
    Timeout,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(message) => write!(f, "unavailable: {message}"),
            Self::Kernel(message) => write!(f, "invalid kernel: {message}"),
            Self::Compile { backend, kernel, message } => write!(f, "{backend} cannot compile {kernel}: {message}"),
            Self::OutOfMemory { bytes } => write!(f, "out of device memory while allocating {bytes} bytes"),
            Self::Invalid(message) => write!(f, "invalid use: {message}"),
            Self::Driver { backend, message } => write!(f, "{backend} failed: {message}"),
            Self::Timeout => f.write_str("timed out"),
        }
    }
}

impl std::error::Error for Error {}
