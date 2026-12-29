//! Failures of work on the device reach the program, and devices that can do little are enough.

#[path = "../common/mod.rs"]
mod common;
mod limits;
mod losses;

use common::Devices;
use mibri::backend::{Allocation, Backend, Backends, Command, Program, QueueObject, TextureObject};
use mibri::ir::{Kernel, Target};
use mibri::prelude::*;
use mibri::{DeviceInfo, DeviceOptions, Error, Fence, MemoryLocation, MemoryStatus, QueueKind, Result};
use std::any::Any;
use std::sync::Arc;

#[kernel]
fn ones(out: &mut [u32]) {
    out[Global::id().x] = 1;
}
