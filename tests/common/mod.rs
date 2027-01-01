//! What the tests share: the devices that they run on, and random kernels.
#![allow(dead_code)]

pub mod algorithms;
pub mod random;

use mibri::{Device, DeviceOptions, Engine, Engines};

/// The devices of a test.
pub struct Devices;

impl Devices {
    /// The device that is tested: the best one of the machine, or the one of the
    /// backend that `MIBRI_BACKEND` names. `MIBRI_ENGINE` allows it one engine
    /// alone: `jit` or `interpreter`.
    pub fn tested() -> Device {
        let engines = match std::env::var("MIBRI_ENGINE").as_deref() {
            Ok("jit") => Engines::only(Engine::JIT),
            Ok("interpreter") => Engines::only(Engine::Interpreter),
            Ok(other) => panic!("MIBRI_ENGINE names no engine: {other}"),
            Err(_) => Engines::ALL,
        };
        Device::with_options(DeviceOptions { engines, ..DeviceOptions::default() }).expect("a device opens")
    }

    /// The processor with one engine alone, or `None` where the engine does not
    /// exist.
    pub fn processor(engine: Engine) -> Device {
        let options = DeviceOptions { engines: Engines::only(engine), ..DeviceOptions::default() };
        Device::with_backend(mibri::BackendKind::CPU, options).expect("the processor opens")
    }

    /// The device whose results are taken for right: the processor, with kernels
    /// that are executed step by step by the definition of every operation.
    pub fn reference() -> Device {
        Self::processor(Engine::Interpreter)
    }
}
