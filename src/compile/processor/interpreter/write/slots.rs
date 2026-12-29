//! Which slots of the context hold something.

use crate::compile::processor::interpreter::{Interpreter, Slot};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// Gives slots to rows, and takes them back.
#[derive(Default)]
pub struct Slots {
    /// Bytes of the context so far.
    size: u32,
    /// Free slots for elements of each size.
    free: HashMap<u32, Vec<Slot>>,
    /// Slots that are free after a position: that, the size of an element, and the slot.
    expiring: BinaryHeap<Reverse<(u32, u32, u32)>>,
}

impl Slots {
    pub fn size(&self) -> u32 {
        self.size
    }

    /// Bytes of the context that are never given to something else. Tells where they are.
    pub fn reserve(&mut self, bytes: u32) -> u32 {
        let offset = self.size;
        self.size = (offset + bytes).next_multiple_of(64);
        offset
    }

    /// A slot that nothing else ever uses, for elements of `size` bytes.
    pub fn reserve_slot(&mut self, size: u32) -> Slot {
        Slot(self.reserve(size * Interpreter::LANES as u32))
    }

    /// A slot until [`give`](Self::give).
    pub fn take(&mut self, size: u32) -> Slot {
        self.free.get_mut(&size).and_then(Vec::pop).unwrap_or_else(|| self.reserve_slot(size))
    }

    /// A slot until [`expire`](Self::expire) comes to the position `last`.
    pub fn take_until(&mut self, size: u32, last: u32) -> Slot {
        let slot = self.take(size);
        self.expiring.push(Reverse((last, size, slot.0)));
        slot
    }

    pub fn give(&mut self, size: u32, slot: Slot) {
        self.free.entry(size).or_default().push(slot);
    }

    /// Takes back the slots that are not needed after `position`.
    pub fn expire(&mut self, position: u32) {
        while let Some(Reverse((last, size, slot))) = self.expiring.peek().copied()
            && last <= position
        {
            self.expiring.pop();
            self.give(size, Slot(slot));
        }
    }
}
