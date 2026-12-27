//! Submissions, and who runs them.

use super::CPUProgram;
use super::team::Team;
use super::work::Worker;
use crate::backend::{Command, Failures, QueueObject};
use crate::commands::Fence;
use crate::device::Lock;
use crate::error::{Error, Result};
use crate::float::FloatMode;
use std::any::Any;
use std::collections::VecDeque;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

struct Job {
    submission: u64,
    commands: Arc<Vec<Command>>,
    waits: Vec<Fence>,
    /// Whether a thread of the program may not have the stack for it.
    is_large: bool,
}

impl Job {
    /// What is taken from the stack of a thread that waits. Threads of a program have
    /// 512 KiB on some systems, of which it uses some itself.
    const MOST_STACK: usize = 256 << 10;

    fn new(submission: u64, commands: Arc<Vec<Command>>, waits: &[Fence]) -> Self {
        let is_large = commands.iter().any(|command| match command {
            Command::Dispatch { program, .. } => {
                let program = program.as_any().downcast_ref::<CPUProgram>();
                program.is_some_and(|program| program.code.stack() > Self::MOST_STACK)
            }
            _ => false,
        });
        Self { submission, commands, waits: waits.to_vec(), is_large }
    }
}

/// What was submitted, and how far it got.
#[derive(Default)]
struct Progress {
    /// Submissions that nobody started, in their order.
    pending: VecDeque<Job>,
    /// The last submission.
    last: u64,
    is_running: bool,
    /// The last submission that is done, and those that failed.
    done: u64,
    failures: Failures,
    is_closed: bool,
}

/// Runs submissions one after the other, on a thread of its own or on one that
/// waits for them: who asks for a result often does so right after the
/// submission, and to wake two threads would take longer than many a kernel.
struct Jobs {
    team: Arc<Team>,
    progress: Mutex<Progress>,
    /// For the queue's thread: there is something to run, or the queue is closed.
    arrived: Condvar,
    /// For those who wait: a submission is done.
    changed: Condvar,
}

impl Jobs {
    /// Runs the first submission that is pending, unless there is none or
    /// another one is running: then the progress comes back at once. So it does if the
    /// submission is large, and this thread `has_stack` for small ones only.
    fn run_next<'a>(
        &'a self,
        mut progress: MutexGuard<'a, Progress>,
        has_stack: bool,
    ) -> (bool, MutexGuard<'a, Progress>) {
        if progress.is_running || progress.pending.front().is_some_and(|job| job.is_large && !has_stack) {
            return (false, progress);
        }
        let Some(job) = progress.pending.pop_front() else { return (false, progress) };
        progress.is_running = true;
        drop(progress);
        let run = || {
            // The thread may be one of the program's.
            let _mode = FloatMode::usual();
            // Only for the order. If one failed, those who read what it should have
            // written get to know, and this may have nothing to do with it.
            job.waits.iter().for_each(|fence| drop(fence.wait()));
            job.commands.iter().try_for_each(|command| Worker::run(&self.team, command))
        };
        // Who waits for the job would do so for ever if a panic ended this.
        let result = std::panic::catch_unwind(AssertUnwindSafe(run))
            .unwrap_or_else(|_| Err(Worker::failed("a panic ended the work")));
        // Before anyone is told: their queues may only wait for this.
        drop((job.commands, job.waits));
        let mut progress = Lock::get(&self.progress);
        progress.is_running = false;
        progress.done = job.submission;
        if let Err(error) = result {
            progress.failures.add(job.submission, error);
        }
        self.changed.notify_all();
        if !progress.pending.is_empty() {
            self.arrived.notify_one();
        }
        (true, progress)
    }

    /// What the queue's thread does until the queue is closed and empty.
    fn work(&self) {
        let mut progress = Lock::get(&self.progress);
        loop {
            let has_run;
            (has_run, progress) = self.run_next(progress, true);
            if has_run {
                continue;
            }
            if progress.is_closed && progress.pending.is_empty() {
                return;
            }
            progress = self.arrived.wait(progress).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

pub(super) struct CPUQueue {
    jobs: Arc<Jobs>,
    /// `None` where no thread could be started. Then whoever submits does the
    /// work.
    worker: Option<JoinHandle<()>>,
}

impl CPUQueue {
    pub fn new(team: Arc<Team>) -> Self {
        let jobs = Jobs { team, progress: Mutex::default(), arrived: Condvar::new(), changed: Condvar::new() };
        let jobs = Arc::new(jobs);
        let shared = jobs.clone();
        let worker = Team::thread("mibri-queue".to_owned()).spawn(move || shared.work()).ok();
        Self { jobs, worker }
    }
}

impl Drop for CPUQueue {
    fn drop(&mut self) {
        Lock::get(&self.jobs.progress).is_closed = true;
        self.jobs.arrived.notify_one();
        if let Some(worker) = self.worker.take() {
            // The last reference may go away on the worker itself.
            if worker.thread().id() != std::thread::current().id() {
                let _ = worker.join();
            }
        }
    }
}

impl QueueObject for CPUQueue {
    unsafe fn submit(&self, commands: Arc<Vec<Command>>, waits: &[Fence]) -> Result<u64> {
        let mut progress = Lock::get(&self.jobs.progress);
        progress.last += 1;
        let submission = progress.last;
        progress.pending.push_back(Job::new(submission, commands, waits));
        if self.worker.is_some() {
            drop(progress);
            self.jobs.arrived.notify_one();
        } else {
            let mut has_run = true;
            while has_run {
                // (Nobody else could.)
                (has_run, progress) = self.jobs.run_next(progress, true);
            }
        }
        Ok(submission)
    }

    fn is_done(&self, submission: u64) -> Result<bool> {
        let progress = Lock::get(&self.jobs.progress);
        progress.failures.check(submission)?;
        Ok(progress.done >= submission)
    }

    fn wait(&self, submission: u64, timeout: Option<Duration>) -> Result<()> {
        let mut progress = Lock::get(&self.jobs.progress);
        if progress.done >= submission {
            // (Without asking for the time, which not every system knows.)
            return progress.failures.check(submission);
        }
        let deadline = timeout.and_then(|timeout| Instant::now().checked_add(timeout));
        while progress.done < submission {
            let Some(deadline) = deadline else {
                let has_run;
                (has_run, progress) = self.jobs.run_next(progress, false);
                if !has_run {
                    progress = self.jobs.changed.wait(progress).unwrap_or_else(PoisonError::into_inner);
                }
                continue;
            };
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(Error::Timeout);
            }
            progress = self.jobs.changed.wait_timeout(progress, left).unwrap_or_else(PoisonError::into_inner).0;
        }
        progress.failures.check(submission)
    }

    fn can_follow(&self, _other: &dyn QueueObject) -> bool {
        // The thread that runs the work waits, if there is one.
        self.worker.is_some()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
