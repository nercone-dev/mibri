//! Which devices there are, what runs their kernels, and what they keep.

#[path = "../common/mod.rs"]
mod common;
mod engines;
mod memory;
mod programs;

use common::{Devices, Directory};
use mibri::compile::processor::Processor;
use mibri::prelude::*;
use mibri::{DeviceInfo, DeviceKind, DeviceOptions, Engine, Engines, Error, FileCache, MemoryStatus, Result};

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
    let is_software = |info: &DeviceInfo| info.kind == DeviceKind::Software;
    assert!(all.is_sorted_by_key(is_software), "{all:?}");
    assert!(all.iter().filter(|info| !is_software(info)).is_sorted_by_key(|info| info.backend == BackendKind::CPU));
}

/// Devices may change their places after they were listed.
#[test]
fn a_device_is_the_one_that_was_asked_for() {
    for device in Devices::all() {
        let other = DeviceInfo { name: "Another".to_owned(), ..device.info().clone() };
        let error = Device::open(&other, DeviceOptions::default()).unwrap_err();
        assert!(matches!(error, Error::Unavailable(_)), "{error}");
    }
}
