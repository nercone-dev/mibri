//! What all queues of a device do, for the host to know when it can touch memory itself.

use super::access::{Place, Usage};
use super::backlog::Backlog;
use super::losses::Losses;
use crate::backend::{Allocation, Command};
use crate::error::{Error, Result};
use crate::system::Lock;
use crate::texture::TextureMemory;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

/// Who is about to change what the device works with.
#[derive(Default)]
struct Presence {
    /// How many [`Turn`](super::Turn)s there are.
    submitting: usize,
    /// What the host copies from or to.
    copying: Vec<Touched>,
    /// The memory that somebody waits for, until the host copies nothing that is in the way.
    awaited: Vec<usize>,
}

/// Bytes that the host reads or writes.
#[derive(Clone, Copy, PartialEq)]
struct Touched {
    /// The memory, as in [`Place`].
    id: usize,
    start: u64,
    end: u64,
    writes: bool,
}

impl Touched {
    /// Devices may read and write small elements as a part of a word or vector, so whole ones
    /// of these count.
    const WORD: u64 = 16;

    fn new(memory: &Arc<dyn Allocation>, bytes: Range<u64>, writes: bool) -> Self {
        let (start, end) = (bytes.start - bytes.start % Self::WORD, bytes.end.next_multiple_of(Self::WORD));
        Self { id: Place::address(memory), start, end, writes }
    }

    /// Whether a place must not be used at the same time.
    fn excludes(&self, id: usize, bytes: Range<u64>, writes: bool) -> bool {
        self.id == id && self.start < bytes.end && bytes.start < self.end && (self.writes || writes)
    }
}

impl Presence {
    /// Some memory of these commands that the host copies from or to now, so that they must not
    /// run meanwhile.
    fn in_the_way(&self, commands: &[Command]) -> Option<usize> {
        let mut found = None;
        if !self.copying.is_empty() {
            let mut look = |place: Place<'_>, usage: Usage| {
                let is_excluded =
                    |copy: &Touched| copy.excludes(place.id, place.start..place.end, usage != Usage::Read);
                if found.is_none() && self.copying.iter().any(is_excluded) {
                    found = Some(place.id);
                }
            };
            commands.iter().for_each(|command| command.places(&mut look));
        }
        found
    }
}

/// All queues of a device, for the host to know when it can touch memory
/// itself.
#[derive(Default)]
pub(crate) struct Activity {
    /// The work of all queues. Also that of one which is being dropped and waits for it,
    /// when nobody can get at the queue itself any more.
    backlogs: Mutex<Vec<Arc<Backlog>>>,
    presence: Mutex<Presence>,
    /// Somebody in `presence` is gone.
    changed: Condvar,
    losses: Mutex<Losses>,
}

/// A copy of the host, until this is dropped.
struct Copying<'a> {
    activity: &'a Activity,
    touched: Touched,
}

impl Drop for Copying<'_> {
    fn drop(&mut self) {
        let mut presence = Lock::get(&self.activity.presence);
        // (Just one: several can read the same.)
        if let Some(own) = presence.copying.iter().position(|touched| *touched == self.touched) {
            presence.copying.swap_remove(own);
        }
        drop(presence);
        self.activity.changed.notify_all();
    }
}

/// Somebody who waits for copies of the host. Until this is dropped, the host starts no more of
/// them with the memory that was in the way: several that only read may take turns without an
/// end, and nobody else would ever have theirs.
pub(super) struct Waiter<'a> {
    activity: &'a Activity,
    awaited: Vec<usize>,
}

impl<'a> Waiter<'a> {
    /// Waits as long as `in_the_way` finds memory.
    fn wait(
        &mut self,
        mut presence: MutexGuard<'a, Presence>,
        in_the_way: impl Fn(&Presence) -> Option<usize>,
    ) -> MutexGuard<'a, Presence> {
        while let Some(id) = in_the_way(&presence) {
            if !self.awaited.contains(&id) {
                self.awaited.push(id);
                presence.awaited.push(id);
            }
            presence = self.activity.changed.wait(presence).unwrap_or_else(PoisonError::into_inner);
        }
        presence
    }

    /// Waits until the host copies nothing that these commands use.
    pub(super) fn wait_for(&mut self, commands: &[Command]) {
        let presence = Lock::get(&self.activity.presence);
        drop(self.wait(presence, |presence| presence.in_the_way(commands)));
    }
}

impl Drop for Waiter<'_> {
    fn drop(&mut self) {
        if self.awaited.is_empty() {
            return;
        }
        let mut presence = Lock::get(&self.activity.presence);
        for id in &self.awaited {
            // (Just one: others may wait for the same.)
            if let Some(own) = presence.awaited.iter().position(|awaited| awaited == id) {
                presence.awaited.swap_remove(own);
            }
        }
    }
}

impl Activity {
    /// Runs `copy`, which reads or writes these bytes, if no work runs. Work that is
    /// submitted meanwhile waits for it only if it uses the same ones, and either writes.
    /// `None` if something runs, or is about to: who submits may take long. The same if somebody
    /// waits for this memory already.
    pub fn while_idle<R>(
        &self,
        memory: &Arc<dyn Allocation>,
        bytes: Range<u64>,
        writes: bool,
        copy: impl FnOnce() -> R,
    ) -> Option<R> {
        let touched = Touched::new(memory, bytes, writes);
        let _copying = {
            // (Dropped after the lock is free again.)
            let mut waiter = self.waiter();
            let presence = Lock::get(&self.presence);
            if presence.awaited.contains(&touched.id) {
                return None;
            }
            let is_excluded = |other: &Touched| other.excludes(touched.id, touched.start..touched.end, touched.writes);
            let mut presence =
                waiter.wait(presence, |presence| presence.copying.iter().any(is_excluded).then_some(touched.id));
            if presence.submitting > 0 {
                return None;
            }
            if !Lock::get(&self.backlogs).iter().all(|backlog| backlog.is_idle()) {
                return None;
            }
            presence.copying.push(touched);
            Copying { activity: self, touched }
        };
        Some(copy())
    }

    pub(super) fn waiter(&self) -> Waiter<'_> {
        Waiter { activity: self, awaited: Vec::new() }
    }

    /// Whether the host copies something now that these commands use.
    pub(super) fn is_host_using(&self, commands: &[Command]) -> bool {
        Lock::get(&self.presence).in_the_way(commands).is_some()
    }

    /// Lets go of what finished work used.
    pub fn release_finished(&self) {
        // (Without the lock: what is let go may take long to free.)
        let backlogs = Lock::get(&self.backlogs).clone();
        backlogs.iter().for_each(|backlog| backlog.release_until(u64::MAX));
    }

    /// The error of the work that should have written these bytes, if it failed
    /// and nobody who read them was told.
    pub fn check(&self, memory: &Arc<dyn Allocation>, start: u64, end: u64) -> Result<()> {
        self.release_finished();
        let error = Lock::get(&self.losses).take(&Place::memory(memory, start, end));
        error.map_or(Ok(()), Err)
    }

    /// Notes that somebody was told that a level of a texture is lost.
    pub fn told(&self, texture: &TextureMemory, level: u32) {
        self.release_finished();
        Lock::get(&self.losses).heal(&Place::level(texture, level));
    }

    /// Says that the host wrote these bytes, after all work that is done.
    pub fn written(&self, memory: &Arc<dyn Allocation>, start: u64, end: u64) {
        self.release_finished();
        Lock::get(&self.losses).heal(&Place::memory(memory, start, end));
    }

    /// Takes the work of a queue into account until [`leave`](Self::leave).
    pub(super) fn enter(&self, backlog: Arc<Backlog>) {
        Lock::get(&self.backlogs).push(backlog);
    }

    pub(super) fn leave(&self, backlog: &Arc<Backlog>) {
        Lock::get(&self.backlogs).retain(|other| !Arc::ptr_eq(other, backlog));
    }

    /// Says that somebody is about to submit. The host starts no copy until as many have
    /// [ended](Self::end_submitting).
    pub(super) fn start_submitting(&self) {
        Lock::get(&self.presence).submitting += 1;
    }

    pub(super) fn end_submitting(&self) {
        Lock::get(&self.presence).submitting -= 1;
    }

    /// Takes the end of some work into account, in the order that work ends.
    pub(super) fn settle(&self, commands: &[Command], failure: Option<&Error>) {
        Lock::get(&self.losses).settle(commands, failure);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::HostAllocation;
    use crate::buffer::MemoryLocation;

    fn memory() -> Arc<dyn Allocation> {
        Arc::new(HostAllocation::new(256, MemoryLocation::HostWrite).unwrap())
    }

    /// (Everything happens on one thread, which would wait for itself for ever.)
    #[test]
    fn copies_of_the_host_that_do_not_disturb_each_other_overlap_in_time() {
        let (activity, memory) = (Activity::default(), memory());
        let during = |bytes, writes, inner: &dyn Fn()| activity.while_idle(&memory, bytes, writes, inner).unwrap();
        during(0..64, false, &|| during(0..64, false, &|| during(32..256, false, &|| ())));
        during(0..64, true, &|| during(64..128, true, &|| ()));
        assert!(Lock::get(&activity.presence).copying.is_empty());
    }

    #[test]
    fn work_only_waits_for_copies_of_the_same_bytes() {
        let (activity, own, other) = (Activity::default(), memory(), memory());
        let copy =
            |from: u64, to: u64| [Command::Copy { from: (own.clone(), from), to: (other.clone(), to), size: 64 }];
        let is_using = |bytes, writes, commands: &[Command]| {
            activity.while_idle(&own, bytes, writes, || activity.is_host_using(commands)).unwrap()
        };
        assert!(!is_using(0..64, false, &copy(0, 0)), "both only read");
        assert!(is_using(0..64, true, &copy(0, 0)));
        assert!(is_using(60..61, true, &copy(0, 0)));
        assert!(!is_using(64..128, true, &copy(0, 0)), "other bytes");
        let write = [Command::Fill { memory: own.clone(), offset: 0, size: 64, value: 0 }];
        assert!(is_using(0..64, false, &write));
        assert!(!activity.is_host_using(&write));
        // Devices may write a whole word where a kernel writes a byte.
        let byte = [Command::Copy { from: (other.clone(), 0), to: (own.clone(), 1), size: 1 }];
        assert!(is_using(2..3, true, &byte));
    }
}
