use std::fmt;

/// What can go wrong with the arguments, a kernel, or a device.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Error {
    /// What was asked for means nothing: sizes that do not fit, a kernel that
    /// breaks a rule.
    Invalid(String),
    /// The backend or device does not exist on this machine, or cannot do what was
    /// asked for.
    Unavailable(String),
    /// No engine that is allowed could compile the kernel.
    Compile(String),
    /// The device or the host has no room for this.
    OutOfMemory(String),
    /// The device failed, and does nothing any more.
    DeviceLost(String),
    /// A file could not be read or written.
    File(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (kind, message) = match self {
            Self::Invalid(message) => ("invalid", message),
            Self::Unavailable(message) => ("unavailable", message),
            Self::Compile(message) => ("the kernel was not compiled", message),
            Self::OutOfMemory(message) => ("out of memory", message),
            Self::DeviceLost(message) => ("the device is lost", message),
            Self::File(message) => ("file", message),
        };
        write!(f, "{kind}: {message}")
    }
}

impl std::error::Error for Error {}

/// The result of what can fail with an [`Error`].
pub type Result<T> = std::result::Result<T, Error>;
