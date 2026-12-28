//! From an invocation and a grid to one logical dispatch. All parts of a
//! divided grid have the same dependencies.

use super::Commands;
use crate::backend::{Command, GroupCount, Resource, Writes};
use crate::buffer::Buffer;
use crate::device::QueueKind;
use crate::error::{Error, Result};
use crate::ir::{Access, Gatherer};
use crate::kernel::{UInt3, Vector};
use crate::program::{Arguments, Invocation};
use mibri_macros::kernel;
use std::sync::Arc;

/// How many invocations of a kernel run.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Dispatch {
    /// So many, per axis. A kernel whose invocations work together (it has a
    /// barrier, shared memory or subgroup operations) needs multiples of its
    /// workgroup size.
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
        let mut compiled = self.device.compiled(&invocation, !matches!(size, Dispatch::Indirect(_)))?;
        let mut workgroup = invocation.key.workgroup;
        let mut resources = std::mem::take(&mut invocation.resources);
        let too_many = || Error::Invalid(format!("{}: more than 2^32 invocations along an axis", invocation.name));
        let (mut groups, invocations) = match size {
            Dispatch::Invocations(size) => {
                if size.contains(&0) {
                    return Ok(self);
                }
                if compiled.collective && size.iter().zip(workgroup).any(|(size, group)| size % group != 0) {
                    return Err(Error::Invalid(format!(
                        "{}: its invocations work together, so {size:?} of them must be whole workgroups of {workgroup:?}",
                        invocation.name,
                    )));
                }
                let groups = std::array::from_fn(|i| size[i].div_ceil(workgroup[i]));
                // The last workgroup's invocations have numbers too.
                if groups.iter().zip(workgroup).any(|(groups, size)| *groups as u64 * size as u64 > 1 << 32) {
                    return Err(too_many());
                }
                (GroupCount::Direct(groups), Some(size))
            }
            Dispatch::Groups(groups) => {
                if groups.contains(&0) {
                    return Ok(self);
                }
                let mut size = [0; 3];
                for axis in 0..3 {
                    size[axis] = groups[axis].checked_mul(workgroup[axis]).ok_or_else(too_many)?;
                }
                (GroupCount::Direct(groups), Some(size))
            }
            Dispatch::Indirect(buffer) => {
                self.check_device(&buffer.device)?;
                if buffer.len() < 3 {
                    return Err(Error::Invalid("an indirect dispatch reads three numbers".to_owned()));
                }
                let buffer = self.limited(buffer, workgroup)?;
                let range = Some((buffer.offset, buffer.offset + 12));
                resources.push((Resource::Memory { memory: buffer.memory.clone(), range }, Access::Read));
                (GroupCount::Indirect(buffer.memory, buffer.offset), None)
            }
        };
        if compiled.is_gathered
            && let GroupCount::Direct(asked) = &mut groups
        {
            match Gatherer::groups(*asked, workgroup.iter().product()) {
                Some(gathered) => (*asked, workgroup) = (gathered, compiled.workgroup),
                None => compiled = self.device.compiled(&invocation, false)?,
            }
        }
        let program = compiled.program;
        let resources: Arc<[(Resource, Access)]> = resources.into();
        let part = |arguments: Arguments, groups: GroupCount| Command::Dispatch {
            program: program.clone(),
            arguments,
            workgroup,
            groups,
            resources: resources.clone(),
            writes,
        };
        let most = self.device.backend().target().groups_at_once(workgroup);
        let parts = match &groups {
            GroupCount::Direct(groups) => {
                (0..3).fold(1u64, |parts, axis| parts.saturating_mul(groups[axis].div_ceil(most[axis]) as u64))
            }
            GroupCount::Indirect(..) => 1,
        };
        if parts > Self::MOST_PARTS {
            return Err(Error::Invalid(format!("{}: a dispatch of {parts} parts is too large", invocation.name)));
        }
        let groups = match groups {
            GroupCount::Direct(groups) if parts > 1 => groups,
            whole => {
                let arguments = std::mem::take(invocation.arguments(invocations, [0; 3]));
                self.push(part(arguments, whole));
                return Ok(self);
            }
        };
        // The parts belong to one dispatch, so nothing is between them.
        let start = self.recording.len();
        let starts = |axis: usize| (0..groups[axis]).step_by(most[axis] as usize);
        for z in starts(2) {
            for y in starts(1) {
                for x in starts(0) {
                    let first = [x, y, z];
                    let count = std::array::from_fn(|axis| (groups[axis] - first[axis]).min(most[axis]));
                    let arguments = invocation.arguments(invocations, first).clone();
                    self.push(part(arguments, GroupCount::Direct(count)));
                }
            }
        }
        self.recording.group_from(start);
        Ok(self)
    }

    /// The three numbers of an indirect dispatch, held to what the device
    /// starts at once. Nobody else would check them.
    fn limited(&mut self, counts: Buffer<u32>, workgroup: [u32; 3]) -> Result<Buffer<u32>> {
        let most = self.device.backend().target().groups_at_once(workgroup);
        if most == [u32::MAX; 3] {
            return Ok(counts);
        }
        const MANY: u64 = 1 << 14;
        let (memory, offset) = self.counts.take(12, |size| self.device.scratch(size.max(MANY)))?;
        let start = offset as usize / size_of::<u32>();
        let limited = Buffer::from_memory(&self.device, memory, start + 3).slice(start..);
        self.dispatch(Self::limit(Vector(most), &counts, &limited), 1)?;
        Ok(limited)
    }

    #[kernel(workgroup = 1)]
    fn limit(most: UInt3, counts: &[u32], limited: &mut [u32]) {
        limited[0] = counts[0].min(most.x);
        limited[1] = counts[1].min(most.y);
        limited[2] = counts[2].min(most.z);
    }
}
