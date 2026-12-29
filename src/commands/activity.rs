//! What all queues of a device do, for the host to know when it can touch memory itself.

use super::access::Place;
use super::backlog::Backlog;
use super::losses::Losses;
use crate::backend::{Allocation, Command};
use crate::error::{Error, Result};
use crate::system::Lock;
use crate::texture::TextureMemory;
use std::sync::{Arc, Condvar, Mutex, PoisonError};

/// Who is about to change what the device works with.
#[derive(Default)]
struct Presence {
    /// How many [`Turn`](super::Turn)s there are.
    submitting: usize,
    /// The memory that the host copies from or to.
    copying: Vec<usize>,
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

/// Memory that the host copies from or to, until this is dropped.
struct Copying<'a> {
    activity: &'a Activity,
    id: usize,
}

impl Drop for Copying<'_> {
    fn drop(&mut self) {
        Lock::get(&self.activity.presence).copying.retain(|id| *id != self.id);
        self.activity.changed.notify_all();
    }
}

impl Activity {
    /// Runs `copy`, which touches this memory, if no work runs. Work that is
    /// submitted meanwhile waits for it only if it uses the same memory.
    /// `None` if something runs, or is about to: who submits may take long.
    pub fn while_idle<R>(&self, memory: &Arc<dyn Allocation>, copy: impl FnOnce() -> R) -> Option<R> {
        let id = Place::address(memory);
        let _copying = {
            let mut presence = Lock::get(&self.presence);
            while presence.copying.contains(&id) {
                presence = self.changed.wait(presence).unwrap_or_else(PoisonError::into_inner);
            }
            if presence.submitting > 0 {
                return None;
            }
            if !Lock::get(&self.backlogs).iter().all(|backlog| backlog.is_idle()) {
                return None;
            }
            presence.copying.push(id);
            Copying { activity: self, id }
        };
        Some(copy())
    }

    /// Waits until the host copies nothing that these commands use.
    pub(super) fn wait_for_host(&self, commands: &[Command]) {
        let mut presence = Lock::get(&self.presence);
        while !presence.copying.is_empty() && Self::uses_any(commands, &presence.copying) {
            presence = self.changed.wait(presence).unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn uses_any(commands: &[Command], memory: &[usize]) -> bool {
        let mut any = false;
        commands.iter().for_each(|command| command.places(&mut |place, _| any |= memory.contains(&place.id)));
        any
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
