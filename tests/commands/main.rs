//! Recorded work runs as often, in the order and with the results that were asked for.

#[path = "../common/mod.rs"]
mod common;
mod copies;
mod dispatches;
mod plans;
mod queues;
mod waits;

use common::Devices;
use mibri::prelude::*;
use mibri::{BackendKind, Commands, Error, Fence, MemoryLocation, QueueKind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[kernel]
fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let i = Global::id().x;
    y[i] = a * x[i] + y[i];
}

#[kernel]
fn mark(out: &mut [u32]) {
    out[Global::id().x] = 1;
}

#[kernel(workgroup = 16)]
fn count(out: &mut [u32]) {
    out[Global::id().x].atomic_add(1);
}
