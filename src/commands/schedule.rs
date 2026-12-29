//! Lower logical commands to a backend list with barriers. One-shot lists
//! keep their order. Plans can pay once to move independent work earlier.

use super::access::{Owner, Usage};
use crate::backend::Command;
use std::collections::BTreeMap;
use std::ops::Range;

#[derive(Default)]
pub(super) struct Recording {
    commands: Vec<Command>,
    /// Only divided dispatches need more than one backend command. Their
    /// parts share the first one's resource list and run in the same batch.
    divided: Vec<Range<usize>>,
}

impl Recording {
    pub fn len(&self) -> usize {
        self.commands.len()
    }

    pub fn push(&mut self, command: Command) {
        self.commands.push(command);
    }

    pub fn group_from(&mut self, start: usize) {
        self.divided.push(start..self.len());
    }

    pub fn truncate(&mut self, length: usize) {
        self.commands.truncate(length);
        while self.divided.last().is_some_and(|range| range.end > length) {
            self.divided.pop();
        }
    }

    fn steps(&self) -> impl Iterator<Item = (Range<usize>, &Command)> {
        let mut divided = self.divided.iter().peekable();
        let mut next = 0;
        std::iter::from_fn(move || {
            let start = next;
            let command = self.commands.get(start)?;
            next = divided.next_if(|range| range.start == start).map_or(start + 1, |range| range.end);
            Some((start..next, command))
        })
    }

    /// Insert barriers in one backwards pass, reusing the recording's storage.
    pub fn in_order(mut self) -> Vec<Command> {
        if self.len() < 2 {
            return self.commands;
        }
        let mut batch = Batch::default();
        let mut barriers = Vec::new();
        for (range, command) in self.steps() {
            if batch.conflicts(command) {
                barriers.push(range.start);
            }
        }
        let mut end = self.len();
        self.commands.resize_with(end + barriers.len(), || Command::Barrier);
        for (index, start) in barriers.into_iter().enumerate().rev() {
            for at in (start..end).rev() {
                self.commands.swap(at, at + index + 1);
            }
            end = start;
        }
        self.commands
    }

    /// Assign each step to its earliest legal batch. A stable order within a
    /// batch keeps adjacent draws and transfers together wherever possible.
    pub fn parallel(mut self) -> (Vec<Command>, usize) {
        let mut dependencies = Dependencies::default();
        let mut order = Vec::with_capacity(self.len());
        let mut batches = 0;
        for (range, command) in self.steps() {
            let batch = dependencies.schedule(command);
            batches = batches.max(batch + 1);
            order.push((batch, range));
        }
        if batches <= 1 {
            return (self.commands, batches);
        }
        order.sort_unstable_by_key(|(batch, range)| (*batch, range.start));
        let mut commands = Vec::with_capacity(self.len() + batches - 1);
        let mut current = 0;
        for (batch, range) in order {
            if current != batch {
                commands.push(Command::Barrier);
                current = batch;
            }
            for command in &mut self.commands[range] {
                commands.push(std::mem::replace(command, Command::Barrier));
            }
        }
        (commands, batches)
    }
}

/// Memory uses byte ranges. Native textures share one synchronization domain
/// across levels, even though failure reporting distinguishes their levels.
#[derive(Clone, Copy)]
struct Access {
    id: usize,
    start: u64,
    end: u64,
    writes: bool,
}

impl Command {
    fn accesses(&self, mut visit: impl FnMut(Access)) {
        self.places(&mut |place, usage| {
            let (start, end) = match place.owner {
                Owner::Memory(_) => (place.start, place.end),
                Owner::Texture(_) => (0, u64::MAX),
            };
            if start < end {
                visit(Access { id: place.id, start, end, writes: usage != Usage::Read });
            }
        });
    }
}

/// A short linear scan for one-shot lists. Keep the cost bounded even when
/// hundreds of independent commands follow one another.
#[derive(Default)]
struct Batch(Vec<Access>);

impl Batch {
    fn conflicts(&mut self, command: &Command) -> bool {
        const MOST: usize = 256;
        let before = self.0.len();
        command.accesses(|access| self.0.push(access));
        let (old, new) = self.0.split_at(before);
        let conflict = before > MOST
            || new.iter().any(|a| {
                old.iter().any(|b| a.id == b.id && a.start < b.end && b.start < a.end && (a.writes || b.writes))
            });
        if conflict {
            self.0.drain(..before);
        } else if !new.is_empty() && before >= new.len() {
            // Adjacent slices of the same resources have a single range
            // each. Keep long streams of copies below the scan limit.
            let start = before - new.len();
            if old[start..].iter().zip(new).all(|(a, b)| a.id == b.id && a.writes == b.writes && a.end == b.start) {
                let (old, new) = self.0.split_at_mut(before);
                for (a, b) in old[start..].iter_mut().zip(new) {
                    a.end = b.end;
                }
                self.0.truncate(before);
            }
        }
        conflict
    }
}

/// The earliest batch in which the next reader or writer may run.
/// Reading only depends on the last writer. Writing depends on both.
#[derive(Clone, Copy, Default, PartialEq)]
struct Ready {
    read: usize,
    write: usize,
}

/// A piecewise constant function over each resource's byte offsets. Every
/// entry holds up to the next boundary of that resource. Before the first
/// boundary both times are zero.
#[derive(Default)]
struct Dependencies(BTreeMap<(usize, u64), Ready>);

impl Dependencies {
    fn split(&mut self, id: usize, at: u64) {
        let key = (id, at);
        let mut ready = Ready::default();
        if let Some(((_, start), previous)) = self.0.range((id, 0)..=key).next_back() {
            if *start == at {
                return;
            }
            ready = *previous;
        }
        self.0.insert(key, ready);
    }

    fn schedule(&mut self, command: &Command) -> usize {
        // Query *all* arguments before publishing any of them. The same bytes
        // can be read and written through several arguments of one kernel.
        let mut batch = 0;
        command.accesses(|a| {
            self.split(a.id, a.start);
            self.split(a.id, a.end);
            for (_, ready) in self.0.range((a.id, a.start)..(a.id, a.end)) {
                batch = batch.max(if a.writes { ready.write } else { ready.read });
            }
        });
        command.accesses(|a| {
            for (_, ready) in self.0.range_mut((a.id, a.start)..(a.id, a.end)) {
                if a.writes {
                    ready.read = batch + 1;
                }
                // A reader may move ahead of an earlier, unrelated reader.
                ready.write = ready.write.max(batch + 1);
            }
        });
        // Only now: arguments that overlap need the boundaries of each other until here.
        command.accesses(|a| self.join(a.id, a.start, a.end));
        batch
    }

    /// Removes the boundaries from `start` to `end` between which nothing differs. What was once
    /// divided finely would otherwise cost every later command on all of it.
    fn join(&mut self, id: usize, start: u64, end: u64) {
        let before = self.0.range((id, 0)..(id, start)).next_back();
        let mut before = before.map_or_else(Ready::default, |(_, ready)| *ready);
        let is_needless = |(key, ready): (&(usize, u64), &Ready)| {
            let is_same = std::mem::replace(&mut before, *ready) == *ready;
            is_same.then_some(*key)
        };
        let needless: Vec<_> = self.0.range((id, start)..=(id, end)).filter_map(is_needless).collect();
        for key in needless {
            self.0.remove(&key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryLocation;
    use crate::backend::Allocation;
    use crate::backend::HostAllocation;
    use std::sync::Arc;

    /// Compare the range index with an explicit search through *every*
    /// earlier copy. Both buffers change roles and slices partially overlap.
    #[test]
    fn batches_match_all_pairwise_dependencies() {
        let memory: [Arc<dyn Allocation>; 2] =
            [(); 2].map(|_| Arc::new(HostAllocation::new(256, MemoryLocation::Device).unwrap()) as Arc<dyn Allocation>);
        let mut seed = 42u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as u64
        };
        let mut recording = Recording::default();
        let mut expected: Vec<(usize, [Range<u64>; 2], usize)> = Vec::new();
        for _ in 0..1000 {
            let to = next() as usize % 2;
            let size = 1 + next() % 64;
            let ranges = [(); 2].map(|_| {
                let start = next() % (257 - size);
                start..start + size
            });
            let mut batch = 0;
            for (other, previous, earlier) in &expected {
                for i in [to, *other] {
                    if ranges[i].start < previous[i].end && previous[i].start < ranges[i].end {
                        batch = batch.max(earlier + 1);
                    }
                }
            }
            let at = |i: usize| (memory[i].clone(), ranges[i].start);
            recording.push(Command::Copy { from: at(1 - to), to: at(to), size });
            expected.push((to, ranges, batch));
        }
        let (scheduled, count) = recording.parallel();
        expected.sort_by_key(|(_, _, batch)| *batch);
        let mut expected = expected.into_iter();
        let mut batch = 0;
        for command in scheduled {
            match command {
                Command::Barrier => batch += 1,
                Command::Copy { from, to, size } => {
                    let (destination, ranges, earliest) = expected.next().unwrap();
                    assert_eq!(batch, earliest);
                    for (i, (allocation, offset)) in [(destination, to), (1 - destination, from)] {
                        assert!(Arc::ptr_eq(&allocation, &memory[i]));
                        assert_eq!(offset..offset + size, ranges[i]);
                    }
                }
                _ => unreachable!(),
            }
        }
        assert!(expected.next().is_none());
        assert_eq!(count, batch + 1);
    }
    /// The same for copies whose two sides can be in the same memory and even overlap, as the
    /// arguments of a kernel can.
    #[test]
    fn overlapping_arguments_keep_their_dependencies() {
        let memory: [Arc<dyn Allocation>; 2] =
            [(); 2].map(|_| Arc::new(HostAllocation::new(256, MemoryLocation::Device).unwrap()) as Arc<dyn Allocation>);
        let mut seed = 7u32;
        let mut next = |most: u64| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as u64 % most
        };
        let mut dependencies = Dependencies::default();
        // Memory, start and end of what was read and of what was written, and the batch.
        let mut earlier: Vec<([(usize, u64, u64); 2], usize)> = Vec::new();
        for _ in 0..3000 {
            // (Large and small ones, so that boundaries come and go.)
            let size = if next(8) == 0 { 256 } else { 1 + next(32) };
            let sides = [(); 2].map(|_| {
                let (id, start) = (next(2) as usize, next(257 - size));
                (id, start, start + size)
            });
            let meets = |a: (usize, u64, u64), b: (usize, u64, u64)| a.0 == b.0 && a.1 < b.2 && b.1 < a.2;
            let [read, written] = sides;
            let must_follow = |other: &&([(usize, u64, u64); 2], usize)| {
                let [others_read, others_written] = other.0;
                meets(read, others_written) || meets(written, others_written) || meets(written, others_read)
            };
            let expected = earlier.iter().filter(must_follow).map(|(_, batch)| batch + 1).max().unwrap_or(0);
            let at = |(id, start, _): (usize, u64, u64)| (memory[id].clone(), start);
            assert_eq!(dependencies.schedule(&Command::Copy { from: at(read), to: at(written), size }), expected);
            earlier.push((sides, expected));
        }
    }

    /// What was divided finely does not stay so after something used all of it.
    #[test]
    fn boundaries_go_when_nothing_differs() {
        const PARTS: u64 = 1000;
        let memory: Arc<dyn Allocation> = Arc::new(HostAllocation::new(PARTS * 4, MemoryLocation::Device).unwrap());
        let fill = |offset, size| Command::Fill { memory: memory.clone(), offset, size, value: 0 };
        let mut dependencies = Dependencies::default();
        for part in 0..PARTS {
            assert_eq!(dependencies.schedule(&fill(part * 4, 4)), 0);
        }
        assert_eq!(dependencies.schedule(&fill(0, PARTS * 4)), 1);
        assert_eq!(dependencies.schedule(&fill(4, 4)), 2);
        assert!(dependencies.0.len() < 8, "{} boundaries", dependencies.0.len());
    }
}
