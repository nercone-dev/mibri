//! Devices that stand in for others when a build script rehearses the work of a program
//! ([`Precompiler`](crate::Precompiler)): what counts there is which kernels the program asks for.

mod idle;
mod recorder;

pub use idle::IdleBackend;
pub use recorder::RecordingBackend;
