//! Kernels, and the engine that runs each of them.

use crate::backend::{Program, Supply};
use crate::compile::processor::ProcessorProgram;
use crate::error::{Error, Result};
use crate::ir::Kernel;
use crate::precompile::PrecompiledCode;
use std::any::Any;
use std::sync::Mutex;

pub(super) struct CPUProgram {
    pub code: ProcessorProgram,
    /// Nanoseconds that a workgroup took last, or 0.
    pub group_time: Mutex<f64>,
}

impl CPUProgram {
    pub fn new(supply: &Supply, kernel: &Kernel, lanes: u32) -> Result<Self> {
        Ok(Self { code: Self::code(supply, kernel, lanes)?, group_time: Mutex::default() })
    }

    /// Hands a kernel to the best engine that runs it.
    fn code(supply: &Supply, kernel: &Kernel, lanes: u32) -> Result<ProcessorProgram> {
        if let Some(PrecompiledCode::Processor(code)) = supply.precompiled(kernel) {
            // SAFETY: the code was made for this kernel and these lanes, and for
            // instructions that the processor has: all of that is a part of what
            // it was looked up by.
            return Ok(unsafe { ProcessorProgram::precompiled(kernel, lanes, code) });
        }
        let engines = supply.engines();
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
        Err(supply.refusal(kernel, reason.as_deref()))
    }
}

impl Program for CPUProgram {
    fn as_any(&self) -> &dyn Any {
        self
    }
}
