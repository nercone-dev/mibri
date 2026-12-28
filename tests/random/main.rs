//! Random kernels, against a simple reading of what the representation means
//! (`mibri::ir` and `.docs/language.md`).
//!
//! A `Generator` makes a `Program`. A `Writer` describes it to the device, and a `Reference`
//! computes what has to come out. It uses nothing of Mibri's own arithmetic, or both could be
//! wrong in the same way.

#[path = "../common/mod.rs"]
mod common;
mod generator;
mod program;
mod reference;
mod value;
mod writer;

use common::Devices;
use generator::Generator;
use half::f16;
use mibri::ir::*;
use mibri::kernel::{Expr, Group, Integer, Number, Subgroup};
use mibri::{BackendKind, Device, Invocation, bytemuck, kernel};
use program::*;
use reference::*;
use std::sync::Arc;
use value::Value;
use writer::Writer;

/// How a list of values for each type lies in one buffer, with bytes around each that nobody may touch.
struct Memory;

impl Memory {
    /// Bytes before and behind the elements of a type, and what they are.
    const MARGIN: usize = 2048;
    const GUARD: u8 = 0x5A;

    fn zeros(length: u32) -> Vec<Vec<Value>> {
        Program::TYPES.map(|scalar| vec![Value::from_bits(scalar, 0); length as usize]).to_vec()
    }

    /// Bytes from the start of the buffer to the elements of the type.
    fn offset(length: usize, scalar: Scalar) -> usize {
        Program::buffer(scalar) * (length * 8 + 2 * Self::MARGIN) + Self::MARGIN
    }

    fn words(lists: &[Vec<Value>]) -> Vec<u64> {
        let length = lists[0].len();
        let guard = u64::from_ne_bytes([Self::GUARD; 8]);
        let mut words = vec![guard; lists.len() * (length + 2 * Self::MARGIN / 8)];
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
        for (scalar, values) in Program::TYPES.into_iter().zip(lists) {
            let size = scalar.size() as usize;
            for (element, value) in bytes[Self::offset(length, scalar)..].chunks_mut(size).zip(values) {
                element.copy_from_slice(&value.bits(scalar).to_le_bytes()[..size]);
                if cfg!(target_endian = "big") {
                    element.reverse();
                }
            }
        }
        words
    }

    /// The first thing that is not as expected, if there is one.
    fn difference(found: &[u64], lists: &[Vec<Value>]) -> Option<String> {
        let (length, expected) = (lists[0].len(), Self::words(lists));
        let [found, expected] = [found, &expected].map(bytemuck::cast_slice::<u64, u8>);
        let at = found.iter().zip(expected).position(|(a, b)| a != b)?;
        let scalar = Program::TYPES[at / (found.len() / Program::TYPES.len())];
        let size = scalar.size() as usize;
        let start = at / size * size;
        // (Before the first or behind the last element it is a guard.)
        let element = (start as isize - Self::offset(length, scalar) as isize) / size as isize;
        let [found, expected] = [found, expected].map(|bytes| &bytes[start..start + size]);
        Some(format!("element {element} of {length} of {scalar:?} has the bytes {found:x?}, not {expected:x?}"))
    }
}

struct Trial;

impl Trial {
    fn run(device: &Device, seed: u64, is_collective: bool) {
        let info = device.info();
        let is_processor = info.backend == BackendKind::CPU;
        let program = Arc::new(Generator::program(seed, is_collective, is_processor));
        let input = device.buffer_from(&Memory::words(&program.inputs)).unwrap();
        let output = device.buffer_from(&Memory::words(&Memory::zeros(program.output))).unwrap();

        let mut invocation = Invocation::new(Stage::Compute, "random", "tests/random.rs");
        invocation.workgroup(program.workgroup);
        invocation.constant(&(seed, is_collective, is_processor));
        invocation.buffer(&input, Access::Read);
        invocation.buffer(&output, Access::ReadWrite);
        let described = program.clone();
        invocation.body(move || Writer::write(&described));
        let name = format!("seed {seed} on {} with {} lanes", info.name, info.subgroup_size);
        device.run(invocation, program.size).unwrap_or_else(|error| panic!("{name}: {error}"));

        let outputs = Reference::outputs(&program, info.subgroup_size);
        for (buffer, expected) in [(&output, &outputs), (&input, &program.inputs)] {
            if let Some(difference) = Memory::difference(&buffer.read().unwrap(), expected) {
                panic!("{name}: {difference}");
            }
        }
    }

    fn run_all(is_collective: bool) {
        // Kernels that become a part of the tests take much longer to compile.
        let is_ahead = cfg!(mibri_precompiled) || std::env::var_os("MIBRI_TEST_RECORD").is_some();
        Devices::each(|device| {
            let is_fast = device.info().backend == BackendKind::CPU && !is_ahead;
            (0..if is_fast { 200 } else { 20 }).for_each(|seed| Self::run(device, seed, is_collective));
        });
    }
}

#[test]
fn invocations_work_alone() {
    Trial::run_all(false);
}

#[test]
fn workgroups_work_together() {
    Trial::run_all(true);
}
