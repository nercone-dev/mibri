//! Kernels mean what the same Rust code means.

mod atomics;
mod barriers;
#[path = "../common/mod.rs"]
mod common;
mod constants;
mod control;
mod functions;
mod structures;
mod subgroups;
mod syntax;
mod tallies;

use common::Devices;
use mibri::prelude::*;
use mibri::{Device, Error};
