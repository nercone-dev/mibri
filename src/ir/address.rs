//! Where in memory a kernel reads and writes.

use super::*;

/// A place in a buffer: `root + (base + index) * stride + offset` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Address {
    pub root: Root,
    /// Elements skipped before `index`, a `U64` value.
    pub base: Option<ValueID>,
    /// A `U32` value.
    pub index: ValueID,
    pub stride: u32,
    pub offset: u32,
    /// Number of elements `index` must stay below, a `U32` value. Beyond it a
    /// load gives zero and a store does nothing. Element 0 always exists.
    pub bound: Option<ValueID>,
}

impl Address {
    pub fn operands(&mut self, f: &mut dyn FnMut(&mut ValueID)) {
        if let Root::Pointer(pointer) = &mut self.root {
            f(pointer);
        }
        if let Some(base) = &mut self.base {
            f(base);
        }
        f(&mut self.index);
        if let Some(bound) = &mut self.bound {
            f(bound);
        }
    }
}

/// Where a buffer's memory comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Root {
    /// A buffer parameter, by its index in [`Kernel::parameters`].
    Parameter(u32),
    /// A device address, a `U64` value.
    Pointer(ValueID),
}

/// Memory that invocations share.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryPlace {
    Buffer(Address),
    Shared { id: SharedID, index: ValueID },
}

impl MemoryPlace {
    pub fn operands(&mut self, f: &mut dyn FnMut(&mut ValueID)) {
        match self {
            Self::Buffer(address) => address.operands(f),
            Self::Shared { index, .. } => f(index),
        }
    }
}
