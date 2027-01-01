use std::any::Any;
use std::cell::Cell;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Threads that share the pieces of one piece of work.
///
/// ```
/// use mibri::Pool;
/// use std::sync::atomic::{AtomicU64, Ordering};
///
/// let pool = Pool::new(4);
/// let sum = AtomicU64::new(0);
/// pool.run(1000, |i| {
///     sum.fetch_add(i as u64, Ordering::Relaxed);
/// });
/// assert_eq!(sum.into_inner(), 499_500);
/// ```
#[derive(Debug)]
pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// Held by the thread whose work the pool is doing.
    turn: Mutex<()>,
}

#[derive(Debug)]
struct Shared {
    state: Mutex<State>,
    /// The number of the last job, to look at without the lock.
    posted: AtomicUsize,
    /// Tells the workers that there is work, or that the pool is closed.
    wake: Condvar,
    /// Tells the caller that the last worker has left its work.
    left: Condvar,
}

#[derive(Debug)]
struct State {
    job: Option<Job>,
    /// Counts the jobs, so that a worker takes each once.
    number: usize,
    /// The workers that are inside of the job.
    busy: usize,
    closed: bool,
    panic: Option<Box<dyn Any + Send>>,
}

/// Work of the thread that waits in [`Pool::run`]: the pointers are good until
/// that thread has seen `busy` at zero.
#[derive(Clone, Copy, Debug)]
struct Job {
    work: *const (dyn Fn(usize) + Sync),
    next: *const AtomicUsize,
    tasks: usize,
}

// SAFETY: what the pointers lead to is `Sync`, and outlives the job (see `Job`).
unsafe impl Send for Job {}

thread_local! {
    /// Whether this thread is inside of the work of a pool.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

impl Job {
    /// Takes tasks until none is left.
    ///
    /// # Safety
    ///
    /// The job has not ended.
    unsafe fn work(self) {
        // SAFETY: see above.
        let (work, next) = unsafe { (&*self.work, &*self.next) };
        loop {
            let task = next.fetch_add(1, Ordering::Relaxed);
            if task >= self.tasks {
                return;
            }
            work(task);
        }
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// How long a worker looks out for the next job before it goes to sleep. Work
    /// often comes in runs of small pieces, and waking a thread takes longer than
    /// such a piece.
    const WATCH: Duration = Duration::from_micros(100);

    /// Waits a short while for a job after the one with the number `seen`.
    fn watch(&self, seen: usize) {
        let start = Instant::now();
        while self.posted.load(Ordering::Relaxed) == seen && start.elapsed() < Self::WATCH {
            std::hint::spin_loop();
        }
    }

    fn worker(&self) {
        INSIDE.set(true);
        let mut seen = 0;
        let mut state = self.lock();
        loop {
            match state.job {
                _ if state.closed => return,
                Some(job) if state.number != seen => {
                    seen = state.number;
                    state.busy += 1;
                    drop(state);
                    // SAFETY: the job does not end while `busy` counts this thread.
                    let outcome = panic::catch_unwind(AssertUnwindSafe(|| unsafe { job.work() }));
                    state = self.lock();
                    state.busy -= 1;
                    if let Err(payload) = outcome {
                        state.panic.get_or_insert(payload);
                    }
                    if state.busy == 0 {
                        self.left.notify_all();
                    }
                    drop(state);
                    self.watch(seen);
                    state = self.lock();
                }
                _ => state = self.wake.wait(state).unwrap_or_else(PoisonError::into_inner),
            }
        }
    }
}

impl Pool {
    /// A pool that works with `threads` threads, the calling one included. Where a
    /// system starts no threads, the calling one works alone.
    pub fn new(threads: usize) -> Self {
        let state = State { job: None, number: 0, busy: 0, closed: false, panic: None };
        let posted = AtomicUsize::new(0);
        let shared = Arc::new(Shared { state: Mutex::new(state), posted, wake: Condvar::new(), left: Condvar::new() });
        let workers = (1..threads.max(1)).map_while(|number| {
            let shared = shared.clone();
            let builder = thread::Builder::new().name(format!("mibri {number}"));
            builder.spawn(move || shared.worker()).ok()
        });
        Self { workers: workers.collect(), shared, turn: Mutex::new(()) }
    }

    /// A pool with one thread for each core that the program may use.
    pub fn with_all_cores() -> Self {
        Self::new(thread::available_parallelism().map_or(1, usize::from))
    }

    /// The threads that work, the calling one included.
    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Calls `work` once with each number below `tasks`, on the threads of the
    /// pool, and returns when all calls have. The order is undefined.
    ///
    /// Work that is started from inside of `work` runs on the thread that starts it.
    ///
    /// # Panics
    ///
    /// If `work` panics, with what it panicked with.
    pub fn run(&self, tasks: usize, work: impl Fn(usize) + Sync) {
        if tasks <= 1 || self.workers.is_empty() || INSIDE.get() {
            return (0..tasks).for_each(work);
        }
        let _turn = self.turn.lock().unwrap_or_else(PoisonError::into_inner);
        let next = AtomicUsize::new(0);
        let work: &(dyn Fn(usize) + Sync) = &work;
        // SAFETY: only the lifetime changes. Nothing uses the pointer after this
        // function, which waits for every worker that took the job.
        let work = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), *const (dyn Fn(usize) + Sync)>(work) };
        let job = Job { work, next: &next, tasks };
        {
            let mut state = self.shared.lock();
            state.job = Some(job);
            state.number += 1;
            self.shared.posted.store(state.number, Ordering::Relaxed);
        }
        self.shared.wake.notify_all();

        INSIDE.set(true);
        // SAFETY: the job ends below.
        let outcome = panic::catch_unwind(AssertUnwindSafe(|| unsafe { job.work() }));
        INSIDE.set(false);

        let mut state = self.shared.lock();
        state.job = None;
        while state.busy > 0 {
            state = self.shared.left.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        let panic = state.panic.take();
        drop(state);
        if let Some(payload) = outcome.err().or(panic) {
            panic::resume_unwind(payload);
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.lock().closed = true;
        self.shared.wake.notify_all();
        for worker in self.workers.drain(..) {
            // A worker only panics with what `run` has passed on already.
            let _ = worker.join();
        }
    }
}
