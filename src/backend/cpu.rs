//! The processor.
//!
//! A queue (`queue`) runs its submissions one after the other, on a thread of its own or on one that waits
//! for them. Whoever runs a submission goes through its commands (`executor`), and leads the threads
//! of the device (`team`) in those that are worth sharing, mostly the workgroups of a
//! dispatch (`workgroups`).

mod executor;
mod program;
mod queue;
mod team;
mod workgroups;

use super::{Allocation, Backend, HostAllocation, Program, QueueObject, Supply};
use crate::buffer::MemoryLocation;
use crate::compile::processor::{Instructions, Processor};
use crate::device::{BackendKind, DeviceInfo, DeviceKind, DeviceOptions, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use crate::precompile::Profile;
use crate::system::MemoryStatus;
#[cfg(target_vendor = "apple")]
use crate::system::System;
use program::CPUProgram;
use queue::CPUQueue;
use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;
use team::Team;

pub struct CPUBackend {
    info: DeviceInfo,
    target: Target,
    supply: Supply,
    /// What this processor runs as machine code.
    profile: Profile,
    team: Arc<Team>,
}

impl CPUBackend {
    pub fn list() -> Vec<DeviceInfo> {
        vec![Self::describe(if Processor::has_jit() { Processor::LANES } else { Processor::interpreted_lanes() })]
    }

    pub fn open(_index: usize, options: &DeviceOptions, checked: bool) -> Result<Arc<dyn Backend>> {
        let engines = options.engines;
        let lanes = options.cpu_subgroup_size.unwrap_or(Processor::LANES);
        let precompiled = Self::precompiled_for(options, lanes);
        let mut profile = Profile::processor(precompiled.unwrap_or_else(Processor::of_host), lanes)?;
        profile.target.checked = checked;
        // A device has one target for all kernels, since programs see the size of
        // its subgroups. It is that of the best engine. The next ones run what this
        // one cannot: a kernel for machine code can be interpreted, too.
        let is_machine_code = precompiled.is_some() || (engines.jit && Processor::has_jit()) || !engines.interpreter;
        let target = if is_machine_code {
            profile.target.clone()
        } else {
            let lanes = options.cpu_subgroup_size.unwrap_or(Processor::interpreted_lanes());
            Processor::interpreted_target(lanes, checked)
        };
        let team = Team::new(options.threads.unwrap_or_else(DeviceOptions::usual_threads).max(1));
        let supply = Supply::new(profile.format.clone(), options);
        Ok(Arc::new(Self { info: Self::describe(target.subgroup_size), target, supply, profile, team: Arc::new(team) }))
    }

    /// The processor that the kernels of the program were compiled for, if this one
    /// can run them: its own instructions first, and otherwise those that every
    /// processor has.
    fn precompiled_for(options: &DeviceOptions, lanes: u32) -> Option<Processor> {
        let host = Processor::of_host();
        let usual =
            Processor { instructions: Instructions::Usual, fma: Processor::FUSES_USUALLY, tiles: false, ..host };
        let is_known = |processor: &Processor| {
            let wanted = (processor.instructions, lanes);
            options.precompiled.iter().any(|precompiled| precompiled.processors().contains(&wanted))
        };
        [host, usual].into_iter().find(|processor| options.engines.precompiled && is_known(processor))
    }

    fn describe(lanes: u32) -> DeviceInfo {
        DeviceInfo {
            backend: BackendKind::CPU,
            index: 0,
            name: Self::name(),
            kind: DeviceKind::CPU,
            // A careful guess where it is not known.
            memory: MemoryStatus::of_host().map_or(4 << 30, |status| status.total),
            unified_memory: true,
            subgroup_size: lanes,
            max_workgroup_invocations: 1024,
            max_shared_memory: 1 << 20,
            max_allocation: isize::MAX as u64,
            float64: true,
            float16: true,
            atomic64: cfg!(target_has_atomic = "64"),
            float32_filter: true,
            indirect_draws: false,
        }
    }

    fn name() -> String {
        let name = cfg_select! {
            target_vendor = "apple" => { System::text(c"machdep.cpu.brand_string") }
            any(target_os = "linux", target_os = "android") => {
                std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|text| {
                    // (What it is called depends on the architecture.)
                    let is_name = |key: &str| ["model name", "uarch", "Hardware", "cpu"].contains(&key.trim());
                    let (_, name) = text.lines().filter_map(|line| line.split_once(':')).find(|(key, _)| is_name(key))?;
                    Some(name.to_owned())
                })
            }
            _ => { std::env::var("PROCESSOR_IDENTIFIER").ok() }
        };
        name.map(|name| name.trim().to_owned())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| std::env::consts::ARCH.to_owned())
    }
}

impl Backend for CPUBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn profile(&self) -> Option<Profile> {
        Some(self.profile.clone())
    }

    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>> {
        Ok(Arc::new(HostAllocation::new(size, location)?))
    }

    unsafe fn import(&self, pointer: NonNull<u8>, size: u64) -> Result<Arc<dyn Allocation>> {
        /// Pages have at least this size everywhere.
        const PAGE: u64 = 4096;
        if !(pointer.addr().get() as u64).is_multiple_of(PAGE) || !size.is_multiple_of(PAGE) {
            return Err(Error::Invalid("imported memory must start and end at a page".to_owned()));
        }
        // SAFETY: passed on to the caller.
        Ok(Arc::new(unsafe { HostAllocation::import(pointer, size) }))
    }

    fn memory(&self) -> Result<MemoryStatus> {
        MemoryStatus::of_host().ok_or_else(|| self.unsupported("way to tell how much memory is left"))
    }

    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>> {
        Ok(Arc::new(CPUProgram::new(&self.supply, kernel, self.info.subgroup_size)?))
    }

    fn queue(&self, _kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        Ok(Arc::new(CPUQueue::new(self.team.clone())))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
