//! The processor.

mod float;
mod queue;
mod team;
mod work;

use super::host::HostAllocation;
use super::{Allocation, Backend, Program, QueueObject};
use crate::buffer::MemoryLocation;
use crate::compile::processor::{Instructions, Processor, ProcessorProgram};
use crate::device::{BackendKind, DeviceInfo, DeviceKind, DeviceOptions, QueueKind};
use crate::engine::Supply;
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use crate::memory::MemoryStatus;
#[cfg(target_vendor = "apple")]
use crate::memory::System;
use crate::precompile::{PrecompiledCode, Profile};
use queue::CPUQueue;
use std::any::Any;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};
use team::Team;

struct CPUProgram {
    code: ProcessorProgram,
    /// Nanoseconds that a workgroup took last, or 0.
    time: Mutex<f64>,
}

impl Program for CPUProgram {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct CPUBackend {
    info: DeviceInfo,
    target: Target,
    supply: Supply,
    /// What this processor runs as machine code.
    profile: Profile,
    team: Arc<Team>,
}

impl CPUBackend {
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

    pub fn list() -> Vec<DeviceInfo> {
        vec![Self::describe(if Processor::has_jit() { Processor::LANES } else { Processor::interpreted_lanes() })]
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

    /// Hands a kernel to the best engine that runs it.
    fn program(&self, kernel: &Kernel) -> Result<ProcessorProgram> {
        let (lanes, engines) = (self.info.subgroup_size, self.supply.engines());
        if let Some(PrecompiledCode::Processor(code)) = self.supply.precompiled(kernel) {
            // SAFETY: the code was made for this kernel and these lanes, and for
            // instructions that the processor has: all of that is a part of what
            // it was looked up by.
            return Ok(unsafe { ProcessorProgram::precompiled(kernel, lanes, code) });
        }
        let mut reason = None;
        if engines.jit {
            match ProcessorProgram::jit(kernel, lanes) {
                Ok(program) => return Ok(program),
                // Perhaps there is no memory for code.
                Err(Error::Compile { message, .. }) => reason = Some(message),
                Err(error) => return Err(error),
            }
        }
        if engines.interpreter {
            return ProcessorProgram::interpreted(kernel, lanes);
        }
        Err(self.supply.refusal(kernel, reason.as_deref()))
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
        let code = self.program(kernel)?;
        Ok(Arc::new(CPUProgram { code, time: Mutex::default() }))
    }

    fn queue(&self, _kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        Ok(Arc::new(CPUQueue::new(self.team.clone())))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
