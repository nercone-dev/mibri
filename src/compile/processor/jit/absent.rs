//! Where nothing makes machine code: the feature `jit` is off, Cranelift does not
//! know the processor, or the system lets no program do so.

use super::Frame;
use crate::ir::Kernel;

pub(super) enum JITCode {}

impl JITCode {
    pub fn is_supported() -> bool {
        false
    }

    pub fn compile(_kernel: &Kernel, _lanes: u32) -> Result<Self, String> {
        Err("no machine code can be made for this processor or system".to_owned())
    }

    pub fn context_size(&self) -> u32 {
        match *self {}
    }

    pub fn runs_alone(&self) -> bool {
        match *self {}
    }

    pub unsafe fn run_alone(&self, _frame: &Frame) {
        match *self {}
    }

    pub fn groups_together(&self) -> u32 {
        match *self {}
    }

    pub fn joins_groups(&self) -> bool {
        match *self {}
    }

    pub unsafe fn run(&self, _frame: &Frame, _state: u32) -> u32 {
        match *self {}
    }
}
