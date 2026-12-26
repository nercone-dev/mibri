use super::Frame;
use crate::ir::Kernel;

/// Machine code where there is no compiler for the processor, or the system
/// does not let programs make any.
pub(super) enum Native {}

impl Native {
    pub fn is_supported() -> bool {
        false
    }

    pub fn has_fma() -> bool {
        false
    }

    pub fn compile(_kernel: &Kernel, _lanes: u32) -> Result<(Self, u32), String> {
        Err("no machine code can be made for this processor or system".to_owned())
    }

    pub unsafe fn run(&self, _frame: &Frame, _state: u32) -> u32 {
        match *self {}
    }
}
