//! The threads that run kernels.

use crate::device::Lock;
use crate::system::{AtomicU64, FloatMode};
use std::any::Any;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Threads that help others with their work.
///
/// A thread that does something starts alone ([`Team::lead`]) and invites as
/// many of the team as it finds useful. For a moment after some work the
/// threads stay awake and look for more: the steps of a program follow each other
/// closely, and to wake a thread takes longer than many a step.
pub(super) struct Team {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

#[derive(Default)]
struct Shared {
    calls: [Call; Self::CALLS],
    /// Threads that sleep, or are about to.
    sleeping: AtomicUsize,
    closed: AtomicBool,
    lock: Mutex<()>,
    invited: Condvar,
}

/// A place for the work of one leader.
#[derive(Default)]
struct Call {
    taken: AtomicBool,
    /// Those invited who have not come yet, and, from [`Call::HELPER`] on, those
    /// who are there.
    state: AtomicU64,
    /// Points to the leader's `&(dyn Fn() + Sync)`.
    help: AtomicPtr<()>,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    /// Whether the leader sleeps until all have left, or is about to.
    is_waiting: AtomicBool,
    gate: Mutex<()>,
    left: Condvar,
}

impl Call {
    const HELPER: u64 = 1 << 32;

    /// Whether somebody is invited who has not come yet.
    fn has_invitations(&self) -> bool {
        !self.state.load(Ordering::SeqCst).is_multiple_of(Self::HELPER)
    }

    /// Accepts an invitation, if there is one, and helps.
    fn join(&self) -> bool {
        let mut state = self.state.load(Ordering::Relaxed);
        loop {
            if state.is_multiple_of(Self::HELPER) {
                return false;
            }
            let joined = state - 1 + Self::HELPER;
            match self.state.compare_exchange_weak(state, joined, Ordering::Acquire, Ordering::Relaxed) {
                Ok(_) => break,
                Err(now) => state = now,
            }
        }
        let help = self.help.load(Ordering::Relaxed).cast::<&(dyn Fn() + Sync)>();
        // SAFETY: the pointer was written before the invitation, and the
        // leader does not return before this thread has left.
        let help = unsafe { *help };
        if let Err(panic) = std::panic::catch_unwind(AssertUnwindSafe(help)) {
            Lock::get(&self.panic).get_or_insert(panic);
        }
        // (The leader's memory may be gone from here on, but not this.)
        self.state.fetch_sub(Self::HELPER, Ordering::SeqCst);
        if self.is_waiting.load(Ordering::SeqCst) {
            drop(Lock::get(&self.gate));
            self.left.notify_all();
        }
        true
    }

    /// Takes back the invitations that nobody accepted, and waits for those
    /// who are still helping.
    fn finish(&self) {
        let mut state = self.state.load(Ordering::Relaxed);
        while let Err(now) =
            self.state.compare_exchange_weak(state, state & !(Self::HELPER - 1), Ordering::Relaxed, Ordering::Relaxed)
        {
            state = now;
        }
        // They are at their last piece of work, which mostly is a short one.
        let (mut rounds, mut since) = (0u32, None);
        while self.state.load(Ordering::Acquire) != 0 {
            rounds = rounds.wrapping_add(1);
            if rounds.is_multiple_of(Shared::ROUNDS)
                && since.get_or_insert_with(Instant::now).elapsed() >= Shared::AWAKE
            {
                return self.sleep();
            }
            std::hint::spin_loop();
        }
    }

    /// Sleeps until all helpers have left.
    fn sleep(&self) {
        let mut guard = Lock::get(&self.gate);
        // Either this sees that the last one left, or that one sees this: both
        // write before they read.
        self.is_waiting.store(true, Ordering::SeqCst);
        while self.state.load(Ordering::SeqCst) != 0 {
            guard = self.left.wait(guard).unwrap_or_else(PoisonError::into_inner);
        }
        self.is_waiting.store(false, Ordering::SeqCst);
    }
}

/// How long a thread that has nothing to do looks for work before it sleeps.
///
/// That pays where work follows soon, and only heats the processor where it does not: a
/// program that does a little sixty times a second would spend most of its time on looking. So
/// this is learned from how long it took until work came.
struct Patience(Duration);

impl Default for Patience {
    fn default() -> Self {
        Self(Shared::AWAKE)
    }
}

impl Patience {
    /// Work came after this time, whether the thread was awake or not. It stays awake for a
    /// few times as long, if it would sleep for less than that is worth.
    fn found_after(&mut self, time: Duration) {
        if time < Shared::AWAKE {
            self.0 = self.0.max(time * 4).min(Shared::AWAKE);
        }
    }

    /// It looked in vain.
    fn found_nothing(&mut self) {
        self.0 /= 2;
    }
}

impl Shared {
    /// Leaders that can have help at the same time. One more works alone.
    const CALLS: usize = 8;
    /// How long a thread looks for work before it sleeps, at most ([`Patience`]).
    const AWAKE: Duration = Duration::from_micros(100);
    /// How often it looks before it looks at the clock.
    const ROUNDS: u32 = 64;

    fn join_any(&self) -> bool {
        // (All of them, so that no leader is left out for ever.)
        self.calls.iter().filter(|call| call.join()).count() > 0
    }

    fn work(&self) {
        let _mode = FloatMode::usual();
        let mut patience = Patience::default();
        // Since when there was no work, until some came, and since when it looks for some.
        let mut idle_since = None;
        let mut awake_since = Instant::now();
        let mut rounds = 0u32;
        while !self.closed.load(Ordering::Relaxed) {
            // (The clock is only asked where something changes.)
            if self.calls.iter().any(Call::has_invitations) {
                if let Some(since) = idle_since.take() {
                    patience.found_after(Instant::now() - since);
                }
                if self.join_any() {
                    awake_since = Instant::now();
                    idle_since = Some(awake_since);
                    continue;
                }
            }
            rounds = rounds.wrapping_add(1);
            if !rounds.is_multiple_of(Self::ROUNDS) || awake_since.elapsed() < patience.0 {
                std::hint::spin_loop();
                continue;
            }
            patience.found_nothing();
            self.sleep();
            awake_since = Instant::now();
        }
    }

    fn sleep(&self) {
        let guard = Lock::get(&self.lock);
        // Either this sees an invitation, or who invites sees this thread: both
        // write before they read.
        self.sleeping.fetch_add(1, Ordering::SeqCst);
        let is_invited = || self.calls.iter().any(Call::has_invitations);
        if !is_invited() && !self.closed.load(Ordering::SeqCst) {
            drop(self.invited.wait(guard).unwrap_or_else(PoisonError::into_inner));
        }
        self.sleeping.fetch_sub(1, Ordering::SeqCst);
    }

    fn wake(&self, most: usize) {
        if self.sleeping.load(Ordering::SeqCst) == 0 {
            return;
        }
        // (Whoever is about to sleep holds the lock until it can be woken.)
        drop(Lock::get(&self.lock));
        if most >= self.sleeping.load(Ordering::SeqCst) {
            self.invited.notify_all();
        } else {
            (0..most).for_each(|_| self.invited.notify_one());
        }
    }
}

impl Team {
    /// A team in which `size` threads work together, one of which is the one
    /// that leads. If the system does not give that many, or none, they are
    /// fewer.
    pub fn new(size: usize) -> Self {
        let shared: Arc<Shared> = Arc::default();
        let start = |index| {
            let shared = shared.clone();
            Self::thread(format!("mibri-{index}")).spawn(move || shared.work()).ok()
        };
        let threads = (1..size).map_while(start).collect();
        Self { shared, threads }
    }

    /// A thread that runs kernels. Without optimization, those that are compiled
    /// with the program can take megabytes of stack. (The system gives the memory
    /// when it is used. With 32 bits there may be no addresses for so much.)
    pub fn thread(name: String) -> std::thread::Builder {
        const STACK: usize = 16 << 20;
        let thread = std::thread::Builder::new().name(name);
        if cfg!(target_pointer_width = "64") { thread.stack_size(STACK) } else { thread }
    }

    /// How many threads work together at most.
    pub fn size(&self) -> usize {
        self.threads.len() + 1
    }

    /// Calls `lead`, which can ask others to call `help` meanwhile, and
    /// returns when all of them are done. A panic of one of them goes on here.
    pub fn lead(&self, help: &(dyn Fn() + Sync), lead: impl FnOnce(&Invitations<'_>)) {
        let free = |call: &&Call| !call.taken.swap(true, Ordering::Acquire);
        let call = self.shared.calls.iter().find(free);
        if let Some(call) = call {
            call.help.store((&raw const help).cast_mut().cast(), Ordering::Relaxed);
        }
        let invitations = Invitations { team: self, call };
        lead(&invitations);
        let panic = call.and_then(|call| {
            call.finish();
            Lock::get(&call.panic).take()
        });
        drop(invitations);
        if let Some(panic) = panic {
            std::panic::resume_unwind(panic);
        }
    }
}

impl Drop for Team {
    fn drop(&mut self) {
        self.shared.closed.store(true, Ordering::SeqCst);
        drop(Lock::get(&self.shared.lock));
        self.shared.invited.notify_all();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

/// How a leader asks for help.
pub(super) struct Invitations<'a> {
    team: &'a Team,
    call: Option<&'a Call>,
}

impl Invitations<'_> {
    /// Asks `count` more threads to help. They may come late, or, if they are
    /// busy, not at all.
    pub fn send(&self, count: usize) {
        if let Some(call) = self.call
            && count > 0
        {
            // (Release: whoever comes sees what the leader wrote before.)
            call.state.fetch_add(count as u64, Ordering::SeqCst);
            self.team.shared.wake(count);
        }
    }
}

impl Drop for Invitations<'_> {
    fn drop(&mut self) {
        // Also if the leader panics, nobody may use what it borrowed any more.
        if let Some(call) = self.call {
            call.finish();
            // Its own panic goes on, and nobody else's work has to do with another.
            drop(Lock::get(&call.panic).take());
            call.taken.store(false, Ordering::Release);
        }
    }
}

// (WebAssembly may have no threads.)
#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    #[test]
    fn everything_is_done_once_by_as_many_as_are_invited() {
        let team = Team::new(4);
        for round in 0..2000usize {
            let next = AtomicUsize::new(0);
            let done: Vec<AtomicUsize> = (0..100).map(|_| AtomicUsize::new(0)).collect();
            let work = || {
                while let Some(place) = done.get(next.fetch_add(1, Ordering::Relaxed)) {
                    place.fetch_add(1, Ordering::Relaxed);
                }
            };
            team.lead(&work, |others| {
                others.send(round % 4);
                work();
            });
            assert!(done.iter().all(|count| count.load(Ordering::Relaxed) == 1), "round {round}");
            if round % 500 == 0 {
                // Long enough for all to fall asleep.
                std::thread::sleep(Shared::AWAKE * 20);
            }
        }
    }

    #[test]
    fn threads_stay_awake_only_where_work_follows() {
        let mut patience = Patience::default();
        // Nothing comes soon, again and again: hardly any time is spent on looking.
        for _ in 0..10 {
            patience.found_nothing();
            patience.found_after(Shared::AWAKE * 50);
        }
        assert!(patience.0 < Shared::AWAKE / 100, "{:?}", patience.0);
        // Once work follows closely, they look for longer than it takes to come, also if one
        // of them looked in vain in between.
        let gap = Shared::AWAKE / 10;
        patience.found_after(gap);
        patience.found_nothing();
        assert!(patience.0 > gap && patience.0 <= Shared::AWAKE, "{:?}", patience.0);
        patience.found_after(Shared::AWAKE * 9 / 10);
        assert_eq!(patience.0, Shared::AWAKE);
    }

    #[test]
    fn many_can_lead_at_the_same_time() {
        let team = Team::new(3);
        std::thread::scope(|scope| {
            for _ in 0..2 * Shared::CALLS {
                scope.spawn(|| {
                    for _ in 0..200 {
                        let sum = AtomicUsize::new(0);
                        let next = AtomicUsize::new(0);
                        let work = || {
                            loop {
                                let i = next.fetch_add(1, Ordering::Relaxed);
                                if i >= 50 {
                                    return;
                                }
                                sum.fetch_add(i, Ordering::Relaxed);
                            }
                        };
                        team.lead(&work, |others| {
                            others.send(2);
                            work();
                        });
                        assert_eq!(sum.into_inner(), 49 * 50 / 2);
                    }
                });
            }
        });
    }

    #[test]
    fn a_leader_sleeps_while_others_work_and_leaves_no_panic_behind() {
        let team = Team::new(2);
        for _ in 0..20 {
            let (came, done) = (AtomicBool::new(false), AtomicBool::new(false));
            let help = || {
                came.store(true, Ordering::SeqCst);
                std::thread::sleep(Shared::AWAKE * 10);
                done.store(true, Ordering::SeqCst);
                panic!("for the test");
            };
            let lead = || {
                team.lead(&help, |others| {
                    others.send(1);
                    while !came.load(Ordering::SeqCst) {
                        std::thread::yield_now();
                    }
                    panic!("the leader's");
                });
            };
            let panic = std::panic::catch_unwind(AssertUnwindSafe(lead)).unwrap_err();
            assert_eq!(panic.downcast_ref(), Some(&"the leader's"));
            assert!(done.load(Ordering::SeqCst));
            team.lead(&|| {}, |others| others.send(1));
        }
    }

    #[test]
    fn a_panic_reaches_the_leader_and_the_team_goes_on() {
        let team = Team::new(2);
        let came = AtomicBool::new(false);
        let help = || {
            came.store(true, Ordering::SeqCst);
            panic!("for the test");
        };
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            team.lead(&help, |others| {
                others.send(1);
                while !came.load(Ordering::SeqCst) {
                    std::thread::yield_now();
                }
            });
        }));
        assert!(result.is_err());
        let helped = AtomicBool::new(false);
        team.lead(&|| helped.store(true, Ordering::SeqCst), |others| {
            others.send(1);
            while !helped.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
        });
    }
}
