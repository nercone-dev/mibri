//! Work of a queue that is under way, and what it holds.

use super::Fence;
use super::activity::Activity;
use crate::backend::{Command, QueueObject};
use crate::error::Error;
use crate::system::Lock;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};

/// Work that was not over when somebody last asked.
pub(super) struct Running {
    pub(super) submission: u64,
    pub(super) commands: Arc<Vec<Command>>,
    /// The work of other queues that it began after.
    pub(super) waits: Vec<Fence>,
}

/// Finished work until its resources are freed. Others may wait for the end of that.
struct Leaving<'a> {
    backlog: &'a Backlog,
    submission: u64,
}

impl Drop for Leaving<'_> {
    fn drop(&mut self) {
        Lock::get(&self.backlog.leaving).retain(|leaving| *leaving != self.submission);
        self.backlog.left.notify_all();
    }
}

/// The unfinished work of a queue.
pub(super) struct Backlog {
    /// That of its device, which holds this. (A fence can belong to another device.)
    activity: Weak<Activity>,
    object: Arc<dyn QueueObject>,
    running: Mutex<VecDeque<Running>>,
    /// The first failure of submitted work that [`Queue::wait_all`](super::Queue::wait_all) has not reported.
    failure: Mutex<Option<Error>>,
    /// Finished work whose resources some thread is about to free.
    leaving: Mutex<Vec<u64>>,
    /// One of `leaving` is gone.
    left: Condvar,
}

impl Backlog {
    pub(super) fn new(activity: &Arc<Activity>, object: Arc<dyn QueueObject>) -> Self {
        Self {
            activity: Arc::downgrade(activity),
            object,
            running: Mutex::default(),
            failure: Mutex::default(),
            leaving: Mutex::default(),
            left: Condvar::new(),
        }
    }

    pub(super) fn add(&self, work: Running) {
        Lock::get(&self.running).push_back(work);
    }

    /// The number of the last submission that nobody saw the end of.
    pub(super) fn last(&self) -> Option<u64> {
        Lock::get(&self.running).back().map(|last| last.submission)
    }

    /// The first failure since the last call.
    pub(super) fn take_failure(&self) -> Option<Error> {
        Lock::get(&self.failure).take()
    }

    pub(super) fn is_idle(&self) -> bool {
        // An error says that it is over, too.
        self.last().is_none_or(|submission| self.object.is_done(submission).unwrap_or(true))
    }

    /// Lets go of what finished work used, up to a submission, and remembers if any of it
    /// failed.
    pub(super) fn release_until(&self, last: u64) {
        let Some(activity) = self.activity.upgrade() else { return };
        while let Some((submission, waits)) = self.first_finished(last) {
            // Their failures come first. Not with the lock: the queue of a fence
            // may look at this one at the same time. It cannot go on for ever, as
            // each looks only at what began earlier.
            for fence in waits {
                if let Some(backlog) = fence.owner.upgrade() {
                    backlog.release_until(fence.submission);
                }
            }
            if let Some(finished) = self.finish(&activity, submission) {
                // (Declared first, so that it ends last, also if a panic comes from what is freed.)
                let _leaving = Leaving { backlog: self, submission };
                // Resources are freed here, without the lock.
                drop(finished);
            }
        }
    }

    /// The same, and waits for other threads that let go of such work at this moment.
    pub(super) fn release_all_until(&self, last: u64) {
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
        activity.settle(&first.commands, failure.as_ref());
        if let Some(failure) = failure {
            Lock::get(&self.failure).get_or_insert(failure);
        }
        Some(first)
    }
}
