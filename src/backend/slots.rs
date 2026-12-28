//! Places of a table that is given out.

/// The free places of a table that kernels find textures in.
pub(crate) struct Slots {
    free: Vec<u32>,
    next: u32,
    limit: u32,
}

impl Slots {
    pub fn new(limit: u32) -> Self {
        Self { free: Vec::new(), next: 0, limit }
    }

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
