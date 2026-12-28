//! The steps of the work that a queue does.

use super::{Allocation, Program};
use crate::ir::Access;
use crate::program::Arguments;
use crate::render::RenderPass;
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
    /// A run of adjoining copies or fills may go to the driver together.
    /// Keep the original ranges in the schedule, including for reporting a
    /// failed write to just one of them. Never look past a barrier.
    #[cfg(any(
        test,
        feature = "cpu",
        all(any(feature = "cuda", feature = "hip"), any(target_os = "linux", windows), target_pointer_width = "64"),
        all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")),
        all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple"))))
    ))]
    pub(crate) fn merged(&self, rest: &[Self]) -> Option<(Self, usize)> {
        match self {
            Self::Copy { from, to, size } => {
                let mut total = *size;
                let mut count = 0;
                for command in rest {
                    let Self::Copy { from: next, to: dest, size } = command else { break };
                    if !Arc::ptr_eq(&from.0, &next.0)
                        || !Arc::ptr_eq(&to.0, &dest.0)
                        || from.1 + total != next.1
                        || to.1 + total != dest.1
                    {
                        break;
                    }
                    // Two legal copies within a buffer may overlap when joined.
                    if Arc::ptr_eq(&from.0, &to.0) && from.1.abs_diff(to.1) < total + size {
                        break;
                    }
                    total += size;
                    count += 1;
                }
                (count > 0).then(|| (Self::Copy { from: from.clone(), to: to.clone(), size: total }, count))
            }
            Self::Fill { memory, offset, size, value } => {
                let mut total = *size;
                let mut count = 0;
                for command in rest {
                    let Self::Fill { memory: next, offset: at, size, value: word } = command else { break };
                    if !Arc::ptr_eq(memory, next) || *offset + total != *at || value != word {
                        break;
                    }
                    total += size;
                    count += 1;
                }
                (count > 0).then(|| {
                    (Self::Fill { memory: memory.clone(), offset: *offset, size: total, value: *value }, count)
                })
            }
            _ => None,
        }
    }

    /// What the GPU encoders have to visit, without allocating a second list.
    #[cfg(any(
        all(any(feature = "cuda", feature = "hip"), any(target_os = "linux", windows), target_pointer_width = "64"),
        all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")),
        all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple"))))
    ))]
    pub(crate) fn encode(
        mut commands: &[Self],
        mut visit: impl FnMut(&Self) -> crate::error::Result<()>,
    ) -> crate::error::Result<()> {
        while let Some((first, rest)) = commands.split_first() {
            if matches!(first, Self::Copy { .. } | Self::Fill { .. })
                && let Some((merged, extra)) = first.merged(rest)
            {
                visit(&merged)?;
                commands = &rest[extra..];
            } else {
                visit(first)?;
                commands = rest;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::host::HostAllocation;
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
