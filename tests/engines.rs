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

#[kernel(workgroup = 8)]
fn sum_of(values: &[f32], out: &mut [f32], doubles: &mut [f64], halves: &mut [f16]) {
    let i = Global::id().x;
    out[i] = Subgroup::add(values[i]);
    doubles[i] = Subgroup::add(values[i] as f64 * 1.0e9 + 0.1);
    halves[i] = Subgroup::add((values[i] * 6.0e-5) as f16 + (0.1 as f16));
}

/// Sums of floats depend on their order, which is the same in each engine.
#[test]
fn engines_add_in_the_same_order() {
    let values = [1.0e8f32, 1.0, -1.0e8, 1.0, 0.0, 0.0, 0.0, 0.0];
    for lanes in [4, 8] {
        let sums = [Engine::JIT, Engine::Interpreter].map(|engine| {
            let engines = Engines::only(engine);
            let options = DeviceOptions { engines, cpu_subgroup_size: Some(lanes), ..DeviceOptions::default() };
            let device = Processors::open(options)?;
            let (values, out) = (device.buffer_from(&values).unwrap(), device.buffer::<f32>(8).unwrap());
            let (doubles, halves) = (device.buffer::<f64>(8).unwrap(), device.buffer::<f16>(8).unwrap());
            // (Not every processor has the first.)
            device.run(sum_of(&values, &out, &doubles, &halves), 8).ok()?;
            Some((out.read().unwrap(), doubles.read().unwrap(), halves.read().unwrap()))
        });
        if let [Some(compiled), Some(interpreted)] = sums {
            assert_eq!(compiled, interpreted, "{lanes} lanes");
        }
    }
}

/// What no engine can run is an error for each of them.
#[test]
fn kernels_that_processors_cannot_run_are_errors() {
    use mibri::compile::processor::ProcessorProgram;
    use mibri::compile::processor::precompiled::RustWriter;
    use mibri::ir::{Kernel, Local, Op, Scalar, Shared, Statement, ValueID};
    let kernel = Kernel {
        name: "large".to_owned(),
        stage: mibri::ir::Stage::Compute,
        workgroup: [8, 1, 1],
        parameters: Vec::new(),
        argument_size: Kernel::HEADER,
        values: Vec::new(),
        locals: Vec::new(),
        shared: Vec::new(),
        tiles: Vec::new(),
        interface: mibri::ir::Interface::default(),
        collective: false,
        body: Vec::new(),
    };
    let private = Kernel { locals: vec![Local { scalar: Scalar::U32, length: Some((1 << 27) + 1) }], ..kernel.clone() };
    let shared = Kernel { shared: vec![Shared { scalar: Scalar::U32, length: (1 << 30) + 1 }], ..kernel.clone() };
    let zero = mibri::ir::Constant::integer(Scalar::U64, 0);
    let (place, value) = (ValueID(1), ValueID(2));
    let texture = Kernel {
        values: vec![Scalar::U64, Scalar::U32, Scalar::F32],
        body: vec![
            Statement::Let(ValueID(0), Op::Constant(zero)),
            Statement::Let(place, Op::Constant(mibri::ir::Constant::u32(0))),
            Statement::Let(value, Op::Constant(mibri::ir::Constant::float(Scalar::F32, 0.0))),
            Statement::StoreTexture { texture: ValueID(0), at: [place; 2], value: [value; 4] },
        ],
        ..kernel
    };
    for kernel in [private, shared, texture] {
        assert!(ProcessorProgram::jit(&kernel, 8).is_err());
        assert!(ProcessorProgram::interpreted(&kernel, 8).is_err());
        assert!(RustWriter::write(&kernel, 8, "kernel", "").is_err());
    }
}

/// The best device is one that can run something.
#[test]
fn engines_choose_the_device() {
    let asked = std::env::var("MIBRI_BACKEND").ok().filter(|name| !name.is_empty());
    let asked = asked.and_then(|name| BackendKind::from_name(&name));
    let engines = Engines::only(Engine::Interpreter);
    match Device::with_options(DeviceOptions { engines, ..DeviceOptions::default() }) {
        Ok(device) => {
            assert_eq!(device.info().backend, BackendKind::CPU);
            assert_eq!(Processors::run(&device).unwrap(), Processor::interpreted_lanes());
        }
        Err(error) => {
            assert!(asked.is_some_and(|backend| backend != BackendKind::CPU), "{error}");
            assert!(matches!(error, Error::Unavailable(_)), "{error}");
        }
    }
}

/// Asked for one backend or for all, the devices are the same, and drivers that draw on the
/// processor come last.
#[test]
fn devices_are_listed_by_backend() {
    let all = Device::list();
    for backend in BackendKind::ALL {
        let of_backend: Vec<_> = all.iter().filter(|info| info.backend == backend).map(|info| info.index).collect();
        let asked = Device::list_of(backend);
        assert!(asked.iter().all(|info| info.backend == backend));
        assert_eq!(asked.iter().map(|info| info.index).collect::<Vec<_>>(), of_backend, "{backend}");
    }
    let is_software = |info: &mibri::DeviceInfo| info.kind == mibri::DeviceKind::Software;
    assert!(all.is_sorted_by_key(is_software), "{all:?}");
    assert!(all.iter().filter(|info| !is_software(info)).is_sorted_by_key(|info| info.backend == BackendKind::CPU));
}
