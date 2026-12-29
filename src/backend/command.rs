//! The steps of the work that a queue does. (Those of a render pass are in `render`.)

use super::{Allocation, Program, RenderPass};
use crate::error::Result;
use crate::invocation::Arguments;
use crate::ir::Access;
use crate::texture::{SamplerStorage, TextureMemory, TextureRegion};
use std::sync::Arc;

/// Something a command works on.
#[derive(Clone, Debug)]
pub enum Resource {
    /// `range` in bytes; `None` for all of it.
    Memory {
        memory: Arc<dyn Allocation>,
        range: Option<(u64, u64)>,
    },
    Texture(TextureMemory),
    Sampler(SamplerStorage),
}

impl Resource {
    /// Whether both are the same part of the same thing.
    pub fn is_same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Memory { memory, range }, Self::Memory { memory: other, range: others }) => {
                Arc::ptr_eq(memory, other) && range == others
            }
            (Self::Texture(texture), Self::Texture(other)) => texture.is(other),
            (Self::Sampler(SamplerStorage::Object(own)), Self::Sampler(SamplerStorage::Object(other))) => {
                Arc::ptr_eq(own, other)
            }
            (Self::Sampler(SamplerStorage::Memory(own)), Self::Sampler(SamplerStorage::Memory(other))) => {
                Arc::ptr_eq(own, other)
            }
            _ => false,
        }
    }
}

/// How many workgroups run.
#[derive(Clone, Debug)]
pub enum GroupCount {
    Direct([u32; 3]),
    /// Three `u32` in memory, at this byte offset.
    Indirect(Arc<dyn Allocation>, u64),
}

/// What is known about the memory that a dispatch may write to. It says who learns of work
/// that failed; a backend has no use for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Writes {
    /// What the kernel computes. It counts as all of the memory, as nobody can tell.
    Results,
    /// Just what it reads, to all of the memory.
    Copy,
    /// The same, but it leaves out some of the memory.
    CopyWithGaps,
}

/// One step of the work submitted to a queue.
#[derive(Clone, Debug)]
pub enum Command {
    Dispatch {
        program: Arc<dyn Program>,
        arguments: Arguments,
        workgroup: [u32; 3],
        groups: GroupCount,
        resources: Arc<[(Resource, Access)]>,
        writes: Writes,
    },
    /// Offsets and size in bytes.
    Copy {
        from: (Arc<dyn Allocation>, u64),
        to: (Arc<dyn Allocation>, u64),
        size: u64,
    },
    /// Offset and size are multiples of four.
    Fill {
        memory: Arc<dyn Allocation>,
        offset: u64,
        size: u64,
        value: u32,
    },
    /// The texels in memory are packed.
    CopyToTexture {
        from: (Arc<dyn Allocation>, u64),
        texture: TextureMemory,
        region: TextureRegion,
    },
    CopyFromTexture {
        texture: TextureMemory,
        region: TextureRegion,
        to: (Arc<dyn Allocation>, u64),
    },
    Render(RenderPass),
    /// What comes after sees the effects of what came before.
    Barrier,
}

impl Command {
    /// Calls `visit` for each command, with adjoining copies and fills as one.
    #[allow(dead_code)] // (Not in a build without backends.)
    pub(crate) fn for_each_merged(mut commands: &[Self], mut visit: impl FnMut(&Self) -> Result<()>) -> Result<()> {
        while let Some((first, rest)) = commands.split_first() {
            if let Some((merged, count)) = first.merged(rest) {
                visit(&merged)?;
                commands = &rest[count..];
            } else {
                visit(first)?;
                commands = rest;
            }
        }
        Ok(())
    }

    /// This copy or fill together with those at the beginning of `rest` that go on where it
    /// ends, and how many these are. `None` if there are none.
    ///
    /// This is only for giving them to the driver. The schedule keeps the original ranges, also
    /// to report a failed write to just one of them.
    #[allow(dead_code)] // (Not in a build without backends.)
    pub(crate) fn merged(&self, rest: &[Self]) -> Option<(Self, usize)> {
        let (Self::Copy { size, .. } | Self::Fill { size, .. }) = self else { return None };
        let (mut total, mut count) = (*size, 0);
        for command in rest {
            let Some(size) = self.continued_by(total, command) else { break };
            total += size;
            count += 1;
        }
        if count == 0 {
            return None;
        }
        let mut merged = self.clone();
        if let Self::Copy { size, .. } | Self::Fill { size, .. } = &mut merged {
            *size = total;
        }
        Some((merged, count))
    }

    /// The size of `next`, if it goes on where this copy or fill would end if it had `size` bytes.
    fn continued_by(&self, size: u64, next: &Self) -> Option<u64> {
        match (self, next) {
            (Self::Copy { from, to, .. }, Self::Copy { from: next_from, to: next_to, size: more }) => {
                let adjoins = Arc::ptr_eq(&from.0, &next_from.0)
                    && Arc::ptr_eq(&to.0, &next_to.0)
                    && from.1 + size == next_from.1
                    && to.1 + size == next_to.1;
                // Two legal copies within a buffer may overlap when joined.
                let overlaps = Arc::ptr_eq(&from.0, &to.0) && from.1.abs_diff(to.1) < size + more;
                (adjoins && !overlaps).then_some(*more)
            }
            (
                Self::Fill { memory, offset, value, .. },
                Self::Fill { memory: next_memory, offset: next_offset, size: more, value: next_value },
            ) => {
                let adjoins = Arc::ptr_eq(memory, next_memory) && offset + size == *next_offset;
                (adjoins && value == next_value).then_some(*more)
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::HostAllocation;
    use crate::buffer::MemoryLocation;

    #[test]
    fn joining_transfers_preserves_order_and_extent() {
        let memory: Arc<dyn Allocation> = Arc::new(HostAllocation::new(128, MemoryLocation::HostWrite).unwrap());
        let copy = |a, b| Command::Copy { from: (memory.clone(), a), to: (memory.clone(), b), size: 4 };
        let fill = |offset, value| Command::Fill { memory: memory.clone(), offset, size: 4, value };
        let first = copy(0, 8);
        let joined = first.merged(&[copy(4, 12), copy(8, 16)]);
        assert!(matches!(joined, Some((Command::Copy { size: 8, .. }, 1))));
        assert!(first.merged(&[Command::Barrier, copy(4, 12)]).is_none());
        assert!(first.merged(&[copy(4, 16)]).is_none());
        assert!(first.merged(&[copy(16, 12)]).is_none());
        assert!(copy(8, 4).merged(&[copy(12, 8)]).is_none());
        let joined = fill(8, 1).merged(&[fill(12, 1), fill(16, 1), fill(20, 2)]);
        assert!(matches!(joined, Some((Command::Fill { offset: 8, size: 12, value: 1, .. }, 2))));
        assert!(fill(8, 1).merged(&[fill(16, 1)]).is_none());
    }
}
