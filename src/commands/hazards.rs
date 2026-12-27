//! Which commands have to wait for which.

use crate::backend::{Allocation, Command, Resource, TextureObject};
use crate::ir::Access;
use crate::texels::Texels;
use crate::texture::{TextureMemory, TextureStorage};
use std::ops::Range;
use std::sync::Arc;

/// A part of a resource that a command reads or writes: bytes of memory, or
/// levels of a texture object.
pub(super) struct Place<'a> {
    /// Tells resources apart, as long as they exist.
    pub(super) id: usize,
    pub(super) owner: Owner<'a>,
    pub(super) start: u64,
    pub(super) end: u64,
}

#[derive(Clone, Copy)]
pub(super) enum Owner<'a> {
    Memory(&'a Arc<dyn Allocation>),
    Texture(&'a Arc<dyn TextureObject>),
}

impl<'a> Place<'a> {
    pub(super) fn address<T: ?Sized>(object: &Arc<T>) -> usize {
        Arc::as_ptr(object).cast::<()>() as usize
    }

    pub(super) fn memory(memory: &'a Arc<dyn Allocation>, start: u64, end: u64) -> Self {
        Self { id: Self::address(memory), owner: Owner::Memory(memory), start, end }
    }

    /// Levels of a texture. (Where it is memory, all of it.)
    pub(super) fn texture(texture: &'a TextureMemory, levels: Range<u32>) -> Self {
        match &texture.storage {
            TextureStorage::Object(object) => {
                let (start, end) = (levels.start.into(), levels.end.into());
                Self { id: Self::address(object), owner: Owner::Texture(object), start, end }
            }
            TextureStorage::Memory { texels, .. } => Self::memory(texels, 0, texels.size()),
        }
    }

    /// One level of a texture, also where it is memory.
    pub(super) fn level(texture: &'a TextureMemory, level: u32) -> Self {
        match &texture.storage {
            TextureStorage::Object(_) => Self::texture(texture, level..level + 1),
            TextureStorage::Memory { texels, .. } => {
                let start = Texels::layout(&texture.descriptor).1[level as usize];
                Self::memory(texels, start, start + texture.descriptor.level_size(level))
            }
        }
    }

    /// `None` for what nobody writes to.
    pub(super) fn of(resource: &'a Resource) -> Option<Self> {
        match resource {
            Resource::Memory { memory, range } => {
                let (start, end) = range.unwrap_or((0, memory.size()));
                Some(Self::memory(memory, start, end))
            }
            Resource::Texture(texture) => Some(Self::texture(texture, 0..texture.descriptor.levels)),
            Resource::Sampler(_) => None,
        }
    }
}

/// What a command does to a place.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Usage {
    Read,
    /// Writes there, perhaps not everywhere.
    Change,
    /// Writes all of it anew, as far as anyone can tell.
    Replace,
}

/// What the commands since the last barrier touch.
#[derive(Default)]
pub(super) struct Hazards {
    pub(super) touched: Vec<(usize, u64, u64, Access)>,
}

impl Hazards {
    /// Beyond this many entries a barrier costs less than looking through
    /// them.
    const MOST: usize = 256;

    /// Notes what the next command touches and says whether a barrier has to
    /// come before it.
    pub(super) fn add(&mut self, command: &Command) -> bool {
        let before = self.touched.len();
        command.places(&mut |place, usage| {
            let access = if usage == Usage::Read { Access::Read } else { Access::ReadWrite };
            // Commands for different levels of a texture take turns, too.
            let (start, end) = match place.owner {
                Owner::Memory(_) => (place.start, place.end),
                Owner::Texture(_) => (0, u64::MAX),
            };
            self.touched.push((place.id, start, end, access));
        });
        let (old, new) = self.touched.split_at(before);
        let conflict = before > Self::MOST
            || new.iter().any(|(id, start, end, access)| {
                old.iter().any(|(other, other_start, other_end, other_access)| {
                    id == other
                        && start < other_end
                        && other_start < end
                        && (*access == Access::ReadWrite || *other_access == Access::ReadWrite)
                })
            });
        if conflict {
            self.touched.drain(..before);
        }
        conflict
    }
}
