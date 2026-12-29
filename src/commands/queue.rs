//! Queues, and the right to submit to them.

use super::Fence;
use super::activity::Activity;
use super::backlog::{Backlog, Running};
use crate::backend::{Command, QueueObject};
use crate::device::{Device, QueueKind};
use crate::error::Result;
use crate::system::Lock;
use std::sync::{Arc, Mutex, MutexGuard};

/// A queue and what its unfinished work uses.
pub(crate) struct Queue {
    activity: Arc<Activity>,
    pub(crate) kind: QueueKind,
    /// Held while something is submitted, or several things that nothing may
    /// come between.
    turn: Mutex<()>,
    object: Arc<dyn QueueObject>,
    backlog: Arc<Backlog>,
}

impl Queue {
    pub fn new(object: Arc<dyn QueueObject>, kind: QueueKind, activity: &Arc<Activity>) -> Arc<Self> {
        let backlog = Arc::new(Backlog::new(activity, object.clone()));
        activity.enter(backlog.clone());
        Arc::new(Self { activity: activity.clone(), kind, turn: Mutex::default(), object, backlog })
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
        self.turn_for(&commands).submit(commands, waits)
    }

    /// A turn that begins when the host copies nothing that these commands use. Waiting for that
    /// during the turn would keep back all others, too, whose work has nothing to do with it.
    fn turn_for(&self, commands: &[Command]) -> Turn<'_> {
        /// Who never gets one like that waits during the turn ([`Turn::submit`]).
        const TRIES: usize = 16;
        let mut waiter = self.activity.waiter();
        for _ in 0..TRIES {
            waiter.wait_for(commands);
            // (The host starts no copy during a turn, so this stays true.)
            let turn = self.turn();
            if !self.activity.is_host_using(commands) {
                return turn;
            }
        }
        self.turn()
    }

    /// Keeps everyone else from submitting until it is dropped.
    pub fn turn(&self) -> Turn<'_> {
        let alone = Lock::get(&self.turn);
        self.activity.start_submitting();
        Turn { queue: self, _alone: alone }
    }

    /// Lets go of what finished work used, and remembers if any of it failed.
    pub fn release_finished(&self) {
        self.backlog.release_until(u64::MAX);
    }

    pub fn is_idle(&self) -> bool {
        self.backlog.is_idle()
    }

    /// Waits for everything submitted so far, and gives the result of the last
    /// work. Failures stay for those they concern.
    pub fn settle(&self) -> Result<()> {
        let waited = self.backlog.last().map_or(Ok(()), |last| self.object.wait(last, None));
        self.release_finished();
        waited
    }

    /// Waits for everything submitted so far, and reports the first failure
    /// since the last call.
    pub fn wait_all(&self) -> Result<()> {
        let waited = self.settle();
        self.backlog.release_all_until(u64::MAX);
        match self.backlog.take_failure() {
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
        self.queue.activity.end_submitting();
    }
}

impl Turn<'_> {
    pub(super) fn submit(&self, commands: Arc<Vec<Command>>, waits: Vec<Fence>) -> Result<Fence> {
        let queue = self.queue;
        queue.activity.waiter().wait_for(&commands);
        // What others did before this counts as done before it.
        queue.activity.release_finished();
        // Without the lock of `running`: some backends wait here, and others
        // may ask how far the work is. The turn keeps the order.
        // SAFETY: `Commands` only makes commands that were checked, and they
        // are kept until they are done.
        let submission = unsafe { queue.object.submit(commands.clone(), &waits) }?;
        queue.backlog.add(Running { submission, commands, waits });
        queue.release_finished();
        Ok(Fence { queue: queue.object.clone(), owner: Arc::downgrade(&queue.backlog), submission })
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // The work uses memory that is about to be freed.
        let _ = self.wait_all();
        self.activity.leave(&self.backlog);
    }
}

#[cfg(all(test, feature = "cpu", not(target_family = "wasm")))]
mod tests {
    use crate::device::{BackendKind, Device};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::channel;
    use std::time::Duration;

    /// Work that has to wait for the host keeps nobody back who has nothing to do with it.
    #[test]
    fn a_long_copy_of_the_host_only_stops_who_uses_the_same_memory() {
        let device = &Device::with_backend(BackendKind::CPU).unwrap();
        let [busy, free] = [(); 2].map(|_| device.buffer_from(&[1u32; 64]).unwrap());
        let fill = |buffer: &crate::Buffer<u32>| {
            let mut commands = device.commands();
            commands.fill(buffer, 7).unwrap();
            commands.submit().unwrap().wait().unwrap();
        };
        std::thread::scope(|scope| {
            let (told, waited) = channel();
            let blocked = device.activity().while_idle(&busy.memory, 0..busy.size(), false, || {
                let blocked = scope.spawn(|| fill(&busy));
                // (Long enough that the other one waits, and a slow machine only sees less.)
                std::thread::sleep(Duration::from_millis(50));
                scope.spawn(move || {
                    fill(&free);
                    told.send(free.read().unwrap()).unwrap();
                });
                let seen = waited.recv_timeout(Duration::from_secs(20)).expect("others had to wait, too");
                assert_eq!(seen, [7; 64]);
                assert!(!blocked.is_finished());
                blocked
            });
            blocked.unwrap().join().unwrap();
        });
        assert_eq!(busy.read().unwrap(), [7; 64]);
    }

    /// Reads of the host may overlap in time, so that there is always one.
    #[test]
    fn those_who_read_all_the_time_keep_nobody_from_writing() {
        let device = &Device::with_backend(BackendKind::CPU).unwrap();
        let buffer = &device.buffer_from(&vec![0u32; 1 << 20]).unwrap();
        let is_over = &AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    let mut out = vec![0; buffer.len()];
                    while !is_over.load(Ordering::Relaxed) {
                        buffer.read_into(&mut out).unwrap();
                        assert!(out.iter().all(|number| *number == out[0]), "a read while others write");
                    }
                });
            }
            let (told, done) = channel();
            scope.spawn(move || {
                for round in 1..=20u32 {
                    let mut commands = device.commands();
                    commands.fill(buffer, round).unwrap();
                    commands.submit().unwrap();
                    buffer.write(&vec![round + 100; buffer.len()]).unwrap();
                }
                told.send(()).unwrap();
            });
            let in_time = done.recv_timeout(Duration::from_secs(60));
            is_over.store(true, Ordering::Relaxed);
            in_time.expect("the reads never made room");
        });
        assert_eq!(buffer.read().unwrap()[0], 120);
    }
}
