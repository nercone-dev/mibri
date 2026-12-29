//! Indices at and beyond the ends of buffers, in loops of every kind: engines may go
//! through most of a loop without a question, and have to find where that ends.
//!
//! What is expected follows from the documentation: reading outside of a buffer gives zero,
//! writing there does nothing, and integers wrap.

#[path = "../common/mod.rs"]
mod common;
mod indices;
mod nests;
mod proofs;
mod ranges;
mod sums;
mod workgroups;

use common::Devices;
use mibri::prelude::*;
use std::ops::Deref;

/// Buffers and dispatches of all these lengths, around the sizes of rows and workgroups.
const LENGTHS: [u32; 12] = [1, 2, 7, 8, 9, 31, 63, 64, 65, 100, 129, 300];

struct Host;

impl Host {
    fn read<T: Copy + Default>(values: &[T], index: u32) -> T {
        values.get(index as usize).copied().unwrap_or_default()
    }

    fn write<T>(values: &mut [T], index: u32, value: T) {
        if let Some(place) = values.get_mut(index as usize) {
            *place = value;
        }
    }

    fn numbers(count: u32) -> Vec<u32> {
        (1..=count).map(|i| i.wrapping_mul(2654435761) | 1).collect()
    }

    fn bytes(count: u32) -> Vec<u8> {
        Self::numbers(count).into_iter().map(|n| (n >> 11) as u8).collect()
    }
}

/// A buffer with other numbers right before and after it, which show when somebody reads them,
/// and that nobody may change.
struct Walled<T> {
    whole: Buffer<T>,
    inside: Buffer<T>,
}

/// Elements of a wall.
const WALL: usize = 64;

impl<T: Element> Walled<T> {
    /// Of every byte in the wall.
    const BYTE: u8 = 0x5a;

    fn new(device: &Device, values: &[T]) -> Self {
        // SAFETY: elements of buffers may be any bytes.
        let wall = [const { unsafe { std::mem::transmute_copy::<[u8; 64], T>(&[Self::BYTE; 64]) } }; WALL];
        let whole = device.buffer_from(&[&wall, values, &wall].concat()).unwrap();
        let inside = whole.slice(WALL..WALL + values.len());
        Self { whole, inside }
    }

    fn read(&self) -> Vec<T> {
        let mut values = self.whole.read().unwrap();
        let end = values.split_off(values.len() - WALL);
        let inside = values.split_off(WALL);
        for wall in [values, end] {
            // SAFETY: elements of buffers have no padding.
            let bytes = unsafe { std::slice::from_raw_parts(wall.as_ptr().cast::<u8>(), size_of_val(&wall[..])) };
            assert!(bytes.iter().all(|byte| *byte == Self::BYTE), "something was written outside of a buffer");
        }
        inside
    }
}

impl<T> Deref for Walled<T> {
    type Target = Buffer<T>;

    fn deref(&self) -> &Buffer<T> {
        &self.inside
    }
}
