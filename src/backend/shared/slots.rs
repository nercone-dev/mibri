//! The free places of a table.

/// Gives out the places of a table that kernels find textures or samplers in by number.
pub(crate) struct Slots {
    /// Places that were given back.
    free: Vec<u32>,
    /// From here on, nobody ever had one.
    next: u32,
    limit: u32,
}

impl Slots {
    pub fn new(limit: u32) -> Self {
        Self { free: Vec::new(), next: 0, limit }
    }

    /// `None` if all places are taken.
    pub fn take(&mut self) -> Option<u32> {
        self.free.pop().or_else(|| {
            let slot = (self.next < self.limit).then_some(self.next)?;
            self.next += 1;
            Some(slot)
        })
    }

    pub fn give(&mut self, slot: u32) {
        self.free.push(slot);
    }
}
