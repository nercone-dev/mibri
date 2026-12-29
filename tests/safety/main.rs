//! Safe code cannot make the device or the host touch memory it should not:
//! mistakes give an error or a defined result.

mod accesses;
mod arguments;
#[path = "../common/mod.rs"]
mod common;
mod limits;
mod operations;
mod scopes;

use common::Devices;
use mibri::ir::{Access, BinaryOp, CompareOp, Scalar, Stage, TileShape, UnaryOp};
use mibri::prelude::*;
use mibri::{Buffer, Device, Error, Invocation, MemoryLocation, QueueKind};

#[kernel]
fn mark(out: &mut [u32]) {
    out[Global::id().x] = 1;
}
