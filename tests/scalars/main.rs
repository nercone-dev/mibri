//! Operations on every scalar type, against what Rust defines for them.

#[path = "../common/mod.rs"]
mod common;

mod conversions;
mod floats;
mod functions;
mod integers;
mod subgroups;

use common::Devices;
use half::f16;
use mibri::prelude::*;
use std::fmt::Debug;

/// All pairs of some values.
fn pairs<T: Copy>(values: &[T]) -> (Vec<T>, Vec<T>) {
    values.iter().flat_map(|a| values.iter().map(|b| (*a, *b))).unzip()
}

/// Whether two results are the same, or as close as `units` in the last place
/// of a number with `digits` bits after the leading one.
fn close(found: f64, expected: f64, units: f64, digits: i32) -> bool {
    if expected.is_nan() || found.is_nan() {
        return expected.is_nan() && found.is_nan();
    }
    if found == expected {
        return true;
    }
    if expected.is_infinite() || found.is_infinite() {
        return false;
    }
    (found - expected).abs() <= units * expected.abs() * 2f64.powi(-digits)
}

#[kernel]
fn remainders<T: Float>(a: &[T], b: &[T], out: &mut [T]) {
    let i = Global::id().x;
    out[i] = a[i] % b[i];
}

#[kernel]
fn halves(out: &mut [f16]) {
    let i = Global::id().x;
    out[i] = out[i] * (1.5 as f16) + (0.25f32 as f16);
}
