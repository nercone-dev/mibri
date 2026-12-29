//! Memory for small things that are used at the same time.

use crate::backend::Allocation;
use crate::error::Result;
use std::sync::Arc;

/// Memory that small pieces are taken from, one after the other.
#[derive(Default)]
pub(super) struct Bump(Option<(Arc<dyn Allocation>, u64)>);

impl Bump {
    /// `size` bytes and their offset, a multiple of 256. `make` gives new memory
    /// when there is too little left, of the size it is asked for: twice as
    /// much each time, so that a list with little to take gets little.
    pub(super) fn take(
        &mut self,
        size: u64,
        make: impl FnOnce(u64) -> Result<Arc<dyn Allocation>>,
    ) -> Result<(Arc<dyn Allocation>, u64)> {
        const LARGE: u64 = 1 << 20;
        let (memory, offset) = match self.0.take() {
            Some((memory, used)) if memory.size() - used >= size => (memory, used),
            Some((memory, _)) => (make(size.max(LARGE.min(memory.size().saturating_mul(2))))?, 0),
            None => (make(size)?, 0),
        };
        let used = (offset + size).next_multiple_of(256).min(memory.size());
        self.0 = Some((memory.clone(), used));
        Ok((memory, offset))
    }
}
