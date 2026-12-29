//! What several backends are made with: none of this is a device of its own.

mod failures;
mod host;
mod slots;
mod supply;

pub(crate) use failures::Failures;
pub use host::HostAllocation;
pub(crate) use slots::Slots;
pub use supply::{DriverCode, Supply};
