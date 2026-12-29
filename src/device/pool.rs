//! Memory that is kept.

use super::Device;
use crate::backend::Allocation;
use crate::buffer::MemoryLocation;
use crate::error::{Error, Result};
use crate::system::Lock;
use std::collections::VecDeque;
use std::sync::atomic::{Ordering, fence};
use std::sync::{Arc, Mutex};

/// Memory that is used again once no work uses it any more.
pub(super) struct Pool {
    location: MemoryLocation,
    /// The smallest size, a power of two.
    least: u64,
    /// Bytes that are kept in all. Larger memory is made for one use.
    most: u64,
    memory: Mutex<VecDeque<Arc<dyn Allocation>>>,
}

impl Pool {
    /// Most allocations that are kept.
    const COUNT: usize = 64;
    /// How many times as large as asked for free memory may be. Something small
    /// must not take what something large will need.
    const WASTE: u64 = 4;

    pub(super) fn new(location: MemoryLocation, least: u64, most: u64) -> Self {
        Self { location, least, most, memory: Mutex::default() }
    }

    /// The next larger of a few sizes, so that memory fits more than one use:
    /// eight between a power of two and the next, which wastes a ninth at most.
    fn rounded(&self, size: u64) -> u64 {
        let size = size.max(self.least);
        size.next_multiple_of(((1 << size.ilog2()) / 8).max(1))
    }

    /// Whether only the pool has it. (Not `Arc::get_mut`: that a failure is
    /// remembered with it, by a `Weak` that nobody upgrades, is no use.)
    fn is_free(memory: &Arc<dyn Allocation>) -> bool {
        let is_free = Arc::strong_count(memory) == 1;
        // Together with the last user's letting go, so that what it did is seen.
        fence(Ordering::Acquire);
        is_free
    }

    /// The smallest free memory that is large enough.
    fn find(&self, size: u64) -> Option<Arc<dyn Allocation>> {
        let most = size.saturating_mul(Self::WASTE);
        let pool = Lock::get(&self.memory);
        let free = pool.iter().filter(|m| (size..=most).contains(&m.size()) && Self::is_free(m));
        free.min_by_key(|memory| memory.size()).cloned()
    }

    /// Keeps memory for later, in place of the oldest if there is too much.
    fn keep(&self, memory: Arc<dyn Allocation>) {
        let mut pool = Lock::get(&self.memory);
        pool.push_back(memory);
        while pool.len() > Self::COUNT || pool.iter().map(|m| m.size()).sum::<u64>() > self.most {
            pool.pop_front();
        }
    }

    pub(super) fn take(&self, device: &Device, size: u64) -> Result<Arc<dyn Allocation>> {
        let rounded = self.rounded(size);
        if rounded > self.most {
            return device.allocate(size, self.location);
        }
        if let Some(memory) = self.find(rounded) {
            return Ok(memory);
        }
        match device.allocate(rounded, self.location) {
            Ok(memory) => {
                self.keep(memory.clone());
                Ok(memory)
            }
            // There may still be room for what is needed.
            Err(Error::OutOfMemory { .. }) if size < rounded => device.allocate(size, self.location),
            Err(error) => Err(error),
        }
    }

    pub(super) fn clear(&self) {
        Lock::get(&self.memory).clear();
    }
}
