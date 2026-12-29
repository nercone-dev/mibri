//! From an invocation and its size to commands. A dispatch that is larger than what the
//! device starts at once becomes several of them, which count as one step.

use super::Commands;
use crate::backend::{Command, GroupCount, Resource, Writes};
use crate::buffer::Buffer;
use crate::device::{BackendKind, Compiled, QueueKind};
use crate::error::{Error, Result};
use crate::invocation::{Arguments, Invocation};
use crate::ir::{Access, Gatherer};
use crate::kernel::{UInt3, Vector};
use mibri_macros::kernel;
use std::sync::Arc;

/// How many invocations of a kernel run.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Dispatch {
    /// So many, per axis. A kernel whose invocations work together (it has a
    /// barrier, shared memory, subgroup operations or matrix tiles) needs multiples of
    /// its workgroup size.
    Invocations([u32; 3]),
    /// So many workgroups, per axis.
    Groups([u32; 3]),
    /// As many workgroups as the first three elements say when the kernel
    /// starts. Unlike other dispatches they are not divided: more along an axis
    /// than the device starts at once, 65535 with some, are left out.
    Indirect(Buffer<u32>),
}

impl From<u32> for Dispatch {
    fn from(x: u32) -> Self {
        Self::Invocations([x, 1, 1])
    }
}

impl From<[u32; 1]> for Dispatch {
    fn from([x]: [u32; 1]) -> Self {
        Self::Invocations([x, 1, 1])
    }
}

impl From<[u32; 2]> for Dispatch {
    fn from([x, y]: [u32; 2]) -> Self {
        Self::Invocations([x, y, 1])
    }
}

impl From<[u32; 3]> for Dispatch {
    fn from(size: [u32; 3]) -> Self {
        Self::Invocations(size)
    }
}

/// A size that the host knows, and that was checked.
struct Grid {
    groups: [u32; 3],
    invocations: [u32; 3],
}

impl Grid {
    /// So many invocations. If they work together, they have to be whole workgroups.
    fn of_invocations(name: &str, size: [u32; 3], workgroup: [u32; 3], is_collective: bool) -> Result<Self> {
        if is_collective && size.iter().zip(workgroup).any(|(size, group)| size % group != 0) {
            return Err(Error::Invalid(format!(
                "{name}: its invocations work together, so {size:?} of them must be whole workgroups of {workgroup:?}"
            )));
        }
        let groups = std::array::from_fn(|i| size[i].div_ceil(workgroup[i]));
        // The last workgroup's invocations have numbers too.
        if groups.iter().zip(workgroup).any(|(groups, size)| *groups as u64 * size as u64 > 1 << 32) {
            return Err(Self::too_many(name));
        }
        Ok(Self { groups, invocations: size })
    }

    fn of_groups(name: &str, groups: [u32; 3], workgroup: [u32; 3]) -> Result<Self> {
        let mut invocations = [0; 3];
        for axis in 0..3 {
            invocations[axis] = groups[axis].checked_mul(workgroup[axis]).ok_or_else(|| Self::too_many(name))?;
        }
        Ok(Self { groups, invocations })
    }

    fn too_many(name: &str) -> Error {
        Error::Invalid(format!("{name}: more than 2^32 invocations along an axis"))
    }

    /// The parts of at most `most` workgroups each: the first one, and how many there are.
    fn parts(&self, most: [u32; 3]) -> impl Iterator<Item = ([u32; 3], [u32; 3])> {
        let groups = self.groups;
        let starts = move |axis: usize| (0..groups[axis]).step_by(most[axis] as usize);
        let firsts = starts(2).flat_map(move |z| starts(1).flat_map(move |y| starts(0).map(move |x| [x, y, z])));
        firsts.map(move |first| (first, std::array::from_fn(|axis| (groups[axis] - first[axis]).min(most[axis]))))
    }

    fn part_count(&self, most: [u32; 3]) -> u64 {
        (0..3).fold(1u64, |parts, axis| parts.saturating_mul(self.groups[axis].div_ceil(most[axis]) as u64))
    }
}

impl Commands {
    /// Most parts a dispatch is divided into. All invocations that an axis can
    /// have need half as many, on devices that start 2^16 workgroups at once.
    pub(crate) const MOST_PARTS: u64 = 1 << 17;

    /// Runs a kernel.
    pub fn dispatch(&mut self, invocation: Invocation, size: impl Into<Dispatch>) -> Result<&mut Self> {
        if self.queue.kind == QueueKind::Copy {
            // Some devices could do it, others only fail when it is submitted.
            return Err(Error::Invalid(format!("{}: a copy queue runs no kernels", invocation.name)));
        }
        self.start(invocation, size, Writes::Results)
    }

    /// The same on any queue. Copies are made of kernels only where every queue
    /// runs them.
    pub(super) fn start(
        &mut self,
        mut invocation: Invocation,
        size: impl Into<Dispatch>,
        writes: Writes,
    ) -> Result<&mut Self> {
        let size = size.into();
        let compiled = self.device.compiled(&invocation, !matches!(size, Dispatch::Indirect(_)))?;
        let (name, workgroup) = (invocation.name, invocation.key.workgroup);
        let grid = match size {
            Dispatch::Invocations(size) | Dispatch::Groups(size) if size.contains(&0) => return Ok(self),
            Dispatch::Invocations(size) => Grid::of_invocations(name, size, workgroup, compiled.collective)?,
            Dispatch::Groups(groups) => Grid::of_groups(name, groups, workgroup)?,
            Dispatch::Indirect(counts) => {
                self.start_indirect(&mut invocation, &compiled, &counts, writes)?;
                return Ok(self);
            }
        };
        self.start_grid(&mut invocation, compiled, grid, writes)?;
        Ok(self)
    }

    #[inline]
    fn start_grid(
        &mut self,
        invocation: &mut Invocation,
        mut compiled: Compiled,
        mut grid: Grid,
        writes: Writes,
    ) -> Result<()> {
        if compiled.is_gathered {
            match Gatherer::groups(grid.groups, invocation.key.workgroup.iter().product()) {
                Some(gathered) => grid.groups = gathered,
                None => compiled = self.device.compiled(invocation, false)?,
            }
        }
        let target = self.device.backend().target();
        // (Metal would start none, and say nothing.)
        let is_beyond = |(groups, size): (&u32, u32)| groups.checked_mul(size).is_none();
        if target.backend == BackendKind::Metal && grid.groups.iter().zip(compiled.workgroup).any(is_beyond) {
            let name = invocation.name;
            return Err(Error::Invalid(format!("{name}: Metal starts fewer than 2^32 invocations along an axis")));
        }
        let most = target.groups_at_once(compiled.workgroup);
        let parts = grid.part_count(most);
        if parts > Self::MOST_PARTS {
            return Err(Error::Invalid(format!("{}: a dispatch of {parts} parts is too large", invocation.name)));
        }
        let resources: Arc<[(Resource, Access)]> = std::mem::take(&mut invocation.resources).into();
        let part = |arguments: Arguments, groups: [u32; 3]| Command::Dispatch {
            program: compiled.program.clone(),
            arguments,
            workgroup: compiled.workgroup,
            groups: GroupCount::Direct(groups),
            resources: resources.clone(),
            writes,
        };
        let invocations = Some(grid.invocations);
        if parts == 1 {
            self.push(part(std::mem::take(invocation.arguments(invocations, [0; 3])), grid.groups));
            return Ok(());
        }
        let start = self.recording.len();
        for (first, count) in grid.parts(most) {
            self.push(part(invocation.arguments(invocations, first).clone(), count));
        }
        // The parts belong to one dispatch, so nothing is between them.
        self.recording.group_from(start);
        Ok(())
    }

    /// Starts as many workgroups as the buffer says when the kernel starts.
    fn start_indirect(
        &mut self,
        invocation: &mut Invocation,
        compiled: &Compiled,
        counts: &Buffer<u32>,
        writes: Writes,
    ) -> Result<()> {
        self.check_device(&counts.device)?;
        if counts.len() < 3 {
            return Err(Error::Invalid("an indirect dispatch reads three numbers".to_owned()));
        }
        let counts = self.limited(counts, compiled.workgroup)?;
        let range = Some((counts.offset, counts.offset + 12));
        let mut resources = std::mem::take(&mut invocation.resources);
        resources.push((Resource::Memory { memory: counts.memory.clone(), range }, Access::Read));
        self.push(Command::Dispatch {
            program: compiled.program.clone(),
            arguments: std::mem::take(invocation.arguments(None, [0; 3])),
            workgroup: compiled.workgroup,
            groups: GroupCount::Indirect(counts.memory, counts.offset),
            resources: resources.into(),
            writes,
        });
        Ok(())
    }

    /// The three numbers of an indirect dispatch, held to what the device
    /// starts at once. Nobody else would check them.
    fn limited(&mut self, counts: &Buffer<u32>, workgroup: [u32; 3]) -> Result<Buffer<u32>> {
        let most = self.device.backend().target().groups_at_once(workgroup);
        if most == [u32::MAX; 3] {
            return Ok(counts.clone());
        }
        const MANY: u64 = 1 << 14;
        let (memory, offset) = self.counts.take(12, |size| self.device.scratch(size.max(MANY)))?;
        let start = offset as usize / size_of::<u32>();
        let limited = Buffer::from_memory(&self.device, memory, start + 3).slice(start..);
        self.dispatch(Self::limit(Vector(most), counts, &limited), 1)?;
        Ok(limited)
    }

    #[kernel(workgroup = 1)]
    fn limit(most: UInt3, counts: &[u32], limited: &mut [u32]) {
        limited[0] = counts[0].min(most.x);
        limited[1] = counts[1].min(most.y);
        limited[2] = counts[2].min(most.z);
    }
}
