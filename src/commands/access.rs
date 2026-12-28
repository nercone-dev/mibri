//! One account of the bytes and texture levels a command touches, for
//! scheduling, excluding host access and reporting failed writes.

use crate::backend::{Allocation, Command, Resource, TextureObject, Writes};
use crate::ir::Access;
use crate::render::Load;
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

impl Command {
    /// Calls `visit` for everything the command touches.
    pub(super) fn places<'a>(&'a self, visit: &mut dyn FnMut(Place<'a>, Usage)) {
        let mut resources = |list: &'a [(Resource, Access)], written: Usage| {
            for (resource, access) in list {
                if let Some(place) = Place::of(resource) {
                    visit(place, if *access == Access::ReadWrite { written } else { Usage::Read });
                }
            }
        };
        let replaced = |is_all: bool| if is_all { Usage::Replace } else { Usage::Change };
        match self {
            Self::Dispatch { resources: list, writes, .. } => {
                resources(list, replaced(*writes != Writes::CopyWithGaps));
            }
            Self::Render(pass) => {
                resources(&pass.resources, Usage::Change);
                for color in &pass.colors {
                    let is_all = matches!(color.load, Load::Clear(_)) && color.texture.descriptor.depth == 1;
                    visit(Place::texture(&color.texture, color.level..color.level + 1), replaced(is_all));
                    if let Some(resolve) = &color.resolve {
                        visit(Place::texture(resolve, 0..1), replaced(resolve.descriptor.depth == 1));
                    }
                }
                if let Some((texture, load)) = &pass.depth {
                    let is_all = matches!(load, Load::Clear(_)) && texture.descriptor.depth == 1;
                    visit(Place::texture(texture, 0..1), replaced(is_all));
                }
            }
            Self::Copy { from, to, size } => {
                visit(Place::memory(&from.0, from.1, from.1 + size), Usage::Read);
                visit(Place::memory(&to.0, to.1, to.1 + size), Usage::Replace);
            }
            Self::Fill { memory, offset, size, .. } => {
                visit(Place::memory(memory, *offset, offset + size), Usage::Replace);
            }
            Self::CopyToTexture { from, texture, region } => {
                let is_all = *region == texture.descriptor.level(region.level);
                let size = texture.descriptor.region_size(region);
                visit(Place::memory(&from.0, from.1, from.1 + size), Usage::Read);
                visit(Place::texture(texture, region.level..region.level + 1), replaced(is_all));
            }
            Self::CopyFromTexture { texture, region, to } => {
                let size = texture.descriptor.region_size(region);
                visit(Place::texture(texture, region.level..region.level + 1), Usage::Read);
                visit(Place::memory(&to.0, to.1, to.1 + size), Usage::Replace);
            }
            Self::Barrier => {}
        }
    }

    /// Whether what it writes is just what it reads.
    pub(super) fn is_copy(&self) -> bool {
        match self {
            Self::Copy { .. } | Self::CopyToTexture { .. } | Self::CopyFromTexture { .. } => true,
            Self::Dispatch { writes, .. } => *writes != Writes::Results,
            _ => false,
        }
    }
}
