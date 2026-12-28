//! Work under way, and the host beside it.

use super::access::Place;
use super::losses::Losses;
use crate::backend::{Allocation, Command, QueueObject};
use crate::device::{Device, Lock, QueueKind};
use crate::error::{Error, Result};
use crate::texture::TextureMemory;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

/// Who is about to change what the device works with.
#[derive(Default)]
struct Presence {
    /// How many [`Turn`]s there are.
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
    loads: Mutex<Vec<Arc<Load>>>,
    presence: Mutex<Presence>,
    /// Somebody in `presence` is gone.
    changed: Condvar,
    losses: Mutex<Losses>,
}

/// Memory that the host copies from or to, until this is dropped.
struct Copying<'a> {
    activity: &'a Activity,
    pub(super) id: usize,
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
            if !Lock::get(&self.loads).iter().all(|load| load.is_idle()) {
                return None;
            }
            presence.copying.push(id);
            Copying { activity: self, id }
        };
        Some(copy())
    }

    /// Waits until the host copies nothing that these commands use.
    fn wait_for_host(&self, commands: &[Command]) {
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
        let loads = Lock::get(&self.loads).clone();
        loads.iter().for_each(|load| load.release_until(u64::MAX));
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
}

/// Work that was not over when somebody last asked.
pub(super) struct Running {
    submission: u64,
    commands: Arc<Vec<Command>>,
    /// The work of other queues that it began after.
    waits: Vec<Fence>,
}

/// The unfinished work of a queue.
pub(super) struct Load {
    /// That of its device, which holds this. (A fence can belong to another device.)
    activity: Weak<Activity>,
    object: Arc<dyn QueueObject>,
    running: Mutex<VecDeque<Running>>,
    /// The first failure of submitted work that [`Queue::wait_all`] has not reported.
    failure: Mutex<Option<Error>>,
    /// Finished work whose resources some thread is about to free.
    leaving: Mutex<Vec<u64>>,
    /// One of `leaving` is gone.
    left: Condvar,
}

impl Load {
    fn is_idle(&self) -> bool {
        let last = Lock::get(&self.running).back().map(|last| last.submission);
        // An error says that it is over, too.
        last.is_none_or(|submission| self.object.is_done(submission).unwrap_or(true))
    }

    /// Lets go of what finished work used, up to a submission, and remembers if any of it
    /// failed.
    fn release_until(&self, last: u64) {
        let Some(activity) = self.activity.upgrade() else { return };
        while let Some((submission, waits)) = self.first_finished(last) {
            // Their failures come first. Not with the lock: the queue of a fence
            // may look at this one at the same time. It cannot go on for ever, as
            // each looks only at what began earlier.
            for fence in waits {
                if let Some(load) = fence.owner.upgrade() {
                    load.release_until(fence.submission);
                }
            }
            if let Some(finished) = self.finish(&activity, submission) {
                // Resources are freed here, without the lock.
                drop(finished);
                Lock::get(&self.leaving).retain(|leaving| *leaving != submission);
                self.left.notify_all();
            }
        }
    }

    /// The same, and waits for other threads that let go of such work at this moment.
    fn release_all_until(&self, last: u64) {
        self.release_until(last);
        let mut leaving = Lock::get(&self.leaving);
        while leaving.iter().any(|submission| *submission <= last) {
            leaving = self.left.wait(leaving).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// The oldest work, if it is over, and what it waited for.
    fn first_finished(&self, last: u64) -> Option<(u64, Vec<Fence>)> {
        let running = Lock::get(&self.running);
        let first = running.front().filter(|first| first.submission <= last)?;
        // An error says that it is over, too.
        self.object.is_done(first.submission).unwrap_or(true).then(|| (first.submission, first.waits.clone()))
    }

    /// Takes out the oldest work, unless another thread was faster.
    fn finish(&self, activity: &Activity, submission: u64) -> Option<Running> {
        let mut running = Lock::get(&self.running);
        let first = running.pop_front_if(|first| first.submission == submission)?;
        Lock::get(&self.leaving).push(submission);
        let failure = self.object.is_done(submission).err();
        Lock::get(&activity.losses).settle(&first.commands, failure.as_ref());
        if let Some(failure) = failure {
            Lock::get(&self.failure).get_or_insert(failure);
        }
        Some(first)
    }
}

/// A queue and what its unfinished work uses.
pub(crate) struct Queue {
    activity: Arc<Activity>,
    pub(crate) kind: QueueKind,
    /// Held while something is submitted, or several things that nothing may
    /// come between.
    turn: Mutex<()>,
    object: Arc<dyn QueueObject>,
    load: Arc<Load>,
}

impl Queue {
    pub fn new(object: Arc<dyn QueueObject>, kind: QueueKind, activity: &Arc<Activity>) -> Arc<Self> {
        let activity = activity.clone();
        let load = Arc::new(Load {
            activity: Arc::downgrade(&activity),
            object: object.clone(),
            running: Mutex::default(),
            failure: Mutex::default(),
            leaving: Mutex::default(),
            left: Condvar::new(),
        });
        Lock::get(&activity.loads).push(load.clone());
        Arc::new(Self { activity, kind, turn: Mutex::default(), object, load })
    }

    pub fn object(&self) -> &Arc<dyn QueueObject> {
        &self.object
    }

    /// A queue already follows itself. Of several fences on one timeline,
    /// only the last is needed, even when it failed.
    pub(super) fn follow(&self, waits: &mut Vec<Fence>, fence: &Fence) {
        if Arc::ptr_eq(&self.object, &fence.queue) {
            return;
        }
        if let Some(previous) = waits.iter_mut().find(|old| Arc::ptr_eq(&old.queue, &fence.queue)) {
            if previous.submission < fence.submission {
                *previous = fence.clone();
            }
        } else {
            waits.push(fence.clone());
        }
    }

    /// Both one-shot work and plans pick up the latest upload at submission
    /// time. Host waits happen before taking the turn, so others can submit.
    pub(super) fn submit(&self, device: &Device, commands: Arc<Vec<Command>>, mut waits: Vec<Fence>) -> Result<Fence> {
        if !std::ptr::eq(self, &**device.own_queue()) {
            let mut last = Lock::get(device.last_upload());
            if let Some(upload) = last.as_ref() {
                if upload.is_done().unwrap_or(true) {
                    *last = None;
                } else {
                    self.follow(&mut waits, upload);
                }
            }
        }
        for fence in &waits {
            if !self.object.can_follow(&*fence.queue) {
                // A failed write is reported to those who read its result.
                drop(fence.wait());
            }
        }
        self.turn().submit(commands, waits)
    }

    /// Keeps everyone else from submitting until it is dropped.
    pub fn turn(&self) -> Turn<'_> {
        let alone = Lock::get(&self.turn);
        Lock::get(&self.activity.presence).submitting += 1;
        Turn { queue: self, _alone: alone }
    }

    /// Lets go of what finished work used, and remembers if any of it failed.
    pub fn release_finished(&self) {
        self.load.release_until(u64::MAX);
    }

    pub fn is_idle(&self) -> bool {
        self.load.is_idle()
    }

    /// Waits for everything submitted so far, and gives the result of the last
    /// work. Failures stay for those they concern.
    pub fn settle(&self) -> Result<()> {
        let last = Lock::get(&self.load.running).back().map(|last| last.submission);
        let waited = last.map_or(Ok(()), |last| self.object.wait(last, None));
        self.release_finished();
        waited
    }

    /// Waits for everything submitted so far, and reports the first failure
    /// since the last call.
    pub fn wait_all(&self) -> Result<()> {
        let waited = self.settle();
        self.load.release_all_until(u64::MAX);
        match Lock::get(&self.load.failure).take() {
            Some(failure) => Err(failure),
            None => waited,
        }
    }
}

/// The right to submit to a queue. What is submitted with one of them is done
/// without anything in between.
pub(crate) struct Turn<'a> {
    pub(super) queue: &'a Queue,
    _alone: MutexGuard<'a, ()>,
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        Lock::get(&self.queue.activity.presence).submitting -= 1;
    }
}

impl Turn<'_> {
    pub(super) fn submit(&self, commands: Arc<Vec<Command>>, waits: Vec<Fence>) -> Result<Fence> {
        let queue = self.queue;
        queue.activity.wait_for_host(&commands);
        // What others did before this counts as done before it.
        queue.activity.release_finished();
        // Without the lock of `running`: some backends wait here, and others
        // may ask how far the work is. The turn keeps the order.
        // SAFETY: `Commands` only makes commands that were checked, and they
        // are kept until they are done.
        let submission = unsafe { queue.object.submit(commands.clone(), &waits) }?;
        Lock::get(&queue.load.running).push_back(Running { submission, commands, waits });
        queue.release_finished();
        Ok(Fence { queue: queue.object.clone(), owner: Arc::downgrade(&queue.load), submission })
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // The work uses memory that is about to be freed.
        let _ = self.wait_all();
        Lock::get(&self.activity.loads).retain(|load| !Arc::ptr_eq(load, &self.load));
    }
}

/// Tells when submitted work is done.
#[derive(Clone)]
pub struct Fence {
    pub(crate) queue: Arc<dyn QueueObject>,
    pub(super) owner: Weak<Load>,
    pub(crate) submission: u64,
}

impl std::fmt::Debug for Fence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fence").field("submission", &self.submission).finish_non_exhaustive()
    }
}

impl Fence {
    /// Waits, and reports if the work failed. After this nothing that the work used is
    /// kept for its sake: buffers without a handle are freed.
    pub fn wait(&self) -> Result<()> {
        let result = self.queue.wait(self.submission, None);
        if let Some(load) = self.owner.upgrade() {
            load.release_all_until(self.submission);
        }
        result
    }

    /// Waits no longer than that, and gives [`Error::Timeout`] if the work is not over then.
    /// What it used is freed later, as that can take time of its own.
    pub fn wait_timeout(&self, timeout: Duration) -> Result<()> {
        self.queue.wait(self.submission, Some(timeout))
    }

    /// Whether the work is over, without waiting. An error says that it failed.
    pub fn is_done(&self) -> Result<bool> {
        self.queue.is_done(self.submission)
    }
}
