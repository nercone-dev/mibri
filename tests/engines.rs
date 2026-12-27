//! A device takes the best engine that it may, and no other.

mod common;

use common::Devices;
use mibri::compile::processor::Processor;
use mibri::prelude::*;
use mibri::{DeviceOptions, Engine, Engines, Error, Precompiled, Result};

#[kernel(workgroup = 64)]
fn lanes(out: &mut [u32]) {
    let i = Global::id().x;
    out[i] = Subgroup::add(1u32.constant());
    Group::barrier();
    out[i] = out[i] + i;
}

struct Processors;

impl Processors {
    fn open(options: DeviceOptions) -> Option<Device> {
        let info = Device::list().into_iter().find(|info| info.backend == BackendKind::CPU)?;
        Some(Device::open(&info, options).unwrap())
    }

    /// The lanes of the subgroups that ran.
    fn run(device: &Device) -> Result<u32> {
        let out = device.buffer::<u32>(64)?;
        device.run(lanes(&out), 64)?;
        let out = out.read()?;
        assert!((0..).zip(&out).all(|(i, value)| *value == out[0] + i), "{out:?}");
        Ok(out[0])
    }

    /// As if the program had kernels for this processor, but not the wanted one.
    fn incomplete() -> Vec<&'static Precompiled> {
        let processors = vec![(Processor::of_host().instructions, Processor::LANES)].leak();
        // SAFETY: there is no code in it.
        vec![Box::leak(Box::new(unsafe { Precompiled::new(processors, &[]) }))]
    }
}

#[test]
fn processors_compile_what_they_can() {
    let Some(device) = Processors::open(DeviceOptions::default()) else { return };
    let expected = if Processor::has_jit() { Processor::LANES } else { Processor::interpreted_lanes() };
    assert_eq!(Processors::run(&device).unwrap(), expected);
    // What the list says is what a device without options is.
    let listed = Device::list().into_iter().find(|info| info.backend == BackendKind::CPU).unwrap();
    assert_eq!((listed.subgroup_size, device.info().subgroup_size), (expected, expected));
}

#[test]
fn without_a_compiler_kernels_are_interpreted() {
    for engines in [Engines { jit: false, ..Engines::ALL }, Engines::only(Engine::Interpreter)] {
        let Some(device) = Processors::open(DeviceOptions { engines, ..DeviceOptions::default() }) else { return };
        assert_eq!(Processors::run(&device).unwrap(), Processor::interpreted_lanes());
    }
}

/// A device has one size of subgroups, whatever engine a kernel gets.
#[test]
fn missing_kernels_go_to_the_next_engine() {
    for engines in [Engines::ALL, Engines { jit: false, ..Engines::ALL }] {
        let options = DeviceOptions { engines, precompiled: Processors::incomplete(), ..DeviceOptions::default() };
        let Some(device) = Processors::open(options) else { return };
        assert_eq!(Processors::run(&device).unwrap(), Processor::LANES);
    }
}

/// Kernels of the program do not count where they may not be used.
#[test]
fn precompiled_kernels_can_be_left_out() {
    let engines = Engines::only(Engine::Interpreter);
    let options = DeviceOptions { engines, precompiled: Processors::incomplete(), ..DeviceOptions::default() };
    let Some(device) = Processors::open(options) else { return };
    assert_eq!(Processors::run(&device).unwrap(), Processor::interpreted_lanes());
}

#[test]
fn kernels_without_an_engine_are_refused() {
    for device in Devices::all() {
        for engines in [Engines::NONE, Engines::only(Engine::Precompiled)] {
            let options = DeviceOptions { engines, ..DeviceOptions::default() };
            let device = Device::open(device.info(), options).unwrap();
            let error = Processors::run(&device).unwrap_err();
            assert!(matches!(&error, Error::Compile { kernel, .. } if kernel == "lanes"), "{error}");
            assert!(error.to_string().contains(&engines.to_string()), "{error}");
        }
    }
}

#[test]
fn engines_have_names() {
    assert_eq!(Engines::ALL.to_string(), "precompiled or JIT or interpreter");
    assert_eq!(Engines::only(Engine::JIT).to_string(), "JIT");
    assert_eq!(Engines::NONE.to_string(), "none");
    for engine in Engine::ALL {
        assert!(Engine::ALL.into_iter().all(|other| Engines::only(engine).contains(other) == (other == engine)));
    }
}

/// Values of a kernel that are used later.
#[derive(Default)]
struct Kept(std::cell::RefCell<Vec<Expr<f32>>>);

impl Kept {
    fn push(&self, value: Expr<f32>) {
        self.0.borrow_mut().push(value);
    }

    fn get(&self, index: u32) -> Expr<f32> {
        self.0.borrow()[index as usize]
    }
}

/// Reads many values before it uses the first, twice.
#[kernel(workgroup = 64)]
fn many_values(values: &[f32], out: &mut [f32], #[constant] n: u32) {
    let i = Global::id().x;
    let kept = Kept::default();
    #[unroll]
    for k in 0..n {
        kept.push(values[(i + k) % 64]);
    }
    let mut sum = 0.0f32;
    #[unroll]
    for k in 0..n {
        sum += kept.get(n - 1 - k);
    }
    #[unroll]
    for k in 0..n {
        sum += kept.get(k);
    }
    out[i] = sum;
}

/// Threads of the program run kernels while they wait, and may have small stacks:
/// no kernel takes more than there is.
#[test]
fn large_kernels_do_not_overflow_the_stack() {
    let Some(device) = Processors::open(DeviceOptions::default()) else { return };
    for n in [100, 700, 6000] {
        let device = device.clone();
        let run = move || {
            let values = device.buffer_from(&[1.0f32; 64]).unwrap();
            let out = device.buffer::<f32>(64).unwrap();
            device.run(many_values(&values, &out, n), 64).unwrap();
            assert_eq!(out.read().unwrap(), [2.0 * n as f32; 64]);
        };
        std::thread::Builder::new().stack_size(512 << 10).spawn(run).unwrap().join().unwrap();
    }
}
