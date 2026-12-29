//! Gives dropped memory back to the driver when no stream works.
//!
//! The drivers wait for all streams before they free anything, and keep other threads from allocating
//! meanwhile, so that dropping a small buffer could cost a frame. So memory that is dropped goes to the
//! [`Reclaimer`], and serves new buffers of about the same size until it is freed:
//!
//! - at once, if no stream has anything to do when it is dropped;
//! - otherwise by a thread that looks for such a moment again and again, as long as there is something
//!   to free;
//! - however long that takes, if too much of it waits or the driver has no memory left.
//!
//! To know whether a stream works, there is the last [`Event`] of each. Whoever gives work to a
//! stream holds [`Reclaimer::submitting`], so that none starts while memory is freed.

use super::device::StreamDevice;
use super::event::Event;
use crate::buffer::MemoryLocation;
use crate::system::Lock;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, TryLockError};
use std::thread::JoinHandle;
use std::time::Duration;

/// Takes the memory that is dropped, and frees it.
pub(super) struct Reclaimer {
    state: Arc<ReclaimerState>,
    /// `None` if it could not be started. Then memory is freed at once.
    thread: Option<JoinHandle<()>>,
}

impl Reclaimer {
    /// `most` bytes may wait to be freed.
    pub(super) fn new(device: StreamDevice, most: u64) -> Self {
        let state = Arc::new(ReclaimerState {
            device,
            most,
            dropped: Mutex::default(),
            changed: Condvar::new(),
            submitting: RwLock::default(),
            freeing: Mutex::default(),
            last_events: Mutex::default(),
        });
        let shared = state.clone();
        let thread = std::thread::Builder::new().name("mibri-free".to_owned()).spawn(move || shared.work()).ok();
        Self { state, thread }
    }

    pub(super) fn device(&self) -> StreamDevice {
        self.state.device
    }

    /// To be held while work is given to a stream, until [`note_work`](Self::note_work).
    pub(super) fn submitting(&self) -> RwLockReadGuard<'_, ()> {
        self.state.submitting.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// Notes the end of what a stream has to do.
    pub(super) fn note_work(&self, stream: *mut c_void, end: Arc<Event>) {
        Lock::get(&self.state.last_events).insert(stream as usize, end);
    }

    /// Lets go of the event of a stream that is about to be destroyed.
    pub(super) fn forget_stream(&self, stream: *mut c_void) {
        Lock::get(&self.state.last_events).remove(&(stream as usize));
    }

    /// Takes memory that nobody uses any more.
    pub(super) fn free(&self, memory: DroppedMemory) {
        let state = &self.state;
        if self.thread.is_none() {
            return state.device.free(memory);
        }
        let mut dropped = Lock::get(&state.dropped);
        // (Otherwise the thread looks already.)
        let is_first = dropped.memory.is_empty();
        dropped.push(memory);
        let is_much = dropped.size > state.most;
        drop(dropped);
        // At once if that keeps nobody waiting, not this thread either: another one that
        // frees may have to wait for all work. The thread is for the rest only: a program
        // that ended meanwhile would take the driver away under it.
        let is_freed = match state.freeing.try_lock() {
            Ok(turn) => state.free_if_idle(turn),
            Err(TryLockError::Poisoned(turn)) => state.free_if_idle(turn.into_inner()),
            Err(TryLockError::WouldBlock) => false,
        };
        if !is_freed {
            if is_much {
                state.free_now();
            } else if is_first {
                state.changed.notify_all();
            }
        }
    }

    /// Dropped memory of at least this size, and hardly more.
    pub(super) fn reuse(&self, size: u64, location: MemoryLocation) -> Option<DroppedMemory> {
        let mut dropped = Lock::get(&self.state.dropped);
        let sizes = size..=size.saturating_add(size / 8);
        let fits = |memory: &DroppedMemory| memory.location == location && sizes.contains(&memory.size);
        let index = dropped.memory.iter().position(fits)?;
        Some(dropped.take(index))
    }

    /// Bytes on the device that are about to be free.
    pub(super) fn waiting(&self) -> u64 {
        let dropped = Lock::get(&self.state.dropped);
        dropped.memory.iter().filter(|memory| memory.host.is_null()).map(|memory| memory.size).sum()
    }

    /// Frees everything if no stream works. What another thread began to free is freed when
    /// this returns.
    pub(super) fn free_if_idle(&self) {
        self.state.wait_and_free_if_idle();
    }

    /// Frees everything, however long the driver waits for that.
    pub(super) fn free_now(&self) {
        self.state.free_now();
    }
}

impl Drop for Reclaimer {
    fn drop(&mut self) {
        Lock::get(&self.state.dropped).closed = true;
        self.state.changed.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// What a [`Reclaimer`] shares with its thread.
struct ReclaimerState {
    device: StreamDevice,
    /// Bytes that may wait to be freed.
    most: u64,
    dropped: Mutex<DroppedList>,
    /// Memory was dropped, or no more will be.
    changed: Condvar,
    /// Held shared while work is given to a stream, and alone while memory is
    /// freed because none works.
    submitting: RwLock<()>,
    /// Held by the one who frees.
    freeing: Mutex<()>,
    /// The end of the last work of each stream.
    last_events: Mutex<HashMap<usize, Arc<Event>>>,
}

impl ReclaimerState {
    /// What the thread does: waits for dropped memory, and then for a moment without work.
    fn work(&self) {
        const SHORTEST: Duration = Duration::from_millis(1);
        const LONGEST: Duration = Duration::from_millis(64);
        loop {
            let mut dropped = Lock::get(&self.dropped);
            while dropped.memory.is_empty() && !dropped.closed {
                dropped = self.changed.wait(dropped).unwrap_or_else(PoisonError::into_inner);
            }
            let closed = dropped.closed;
            drop(dropped);
            if closed {
                // Nobody has the device any more, so nothing waits for this.
                self.free_now();
                return;
            }
            let mut pause = SHORTEST;
            while !self.wait_and_free_if_idle() {
                let dropped = Lock::get(&self.dropped);
                if dropped.closed {
                    break;
                }
                drop(self.changed.wait_timeout(dropped, pause));
                pause = (pause * 2).min(LONGEST);
            }
        }
    }

    /// The same as [`free_if_idle`](Self::free_if_idle), after another thread that frees now.
    fn wait_and_free_if_idle(&self) -> bool {
        self.free_if_idle(Lock::get(&self.freeing))
    }

    /// Frees everything if no stream works, and tells whether it did. `_turn` is that of
    /// [`freeing`](Self::freeing).
    fn free_if_idle(&self, _turn: MutexGuard<'_, ()>) -> bool {
        let Ok(_alone) = self.submitting.try_write() else { return false };
        if !self.is_idle() {
            return false;
        }
        self.free_all();
        true
    }

    /// Frees everything, however long the driver waits for that.
    fn free_now(&self) {
        // (Also what another thread frees now is there then.)
        let _turn = Lock::get(&self.freeing);
        self.free_all();
    }

    fn free_all(&self) {
        let memory = Lock::get(&self.dropped).take_all();
        memory.into_iter().for_each(|memory| self.device.free(memory));
    }

    /// Whether no stream has anything to do. A stream that failed has nothing.
    fn is_idle(&self) -> bool {
        let mut last_events = Lock::get(&self.last_events);
        last_events.retain(|_, end| !end.is_done().unwrap_or(true));
        last_events.is_empty()
    }
}

/// Memory of the driver that nobody uses any more.
pub(super) struct DroppedMemory {
    pub(super) address: u64,
    /// Where the host sees it, if it is memory of the host.
    pub(super) host: *mut c_void,
    pub(super) size: u64,
    pub(super) location: MemoryLocation,
}

// SAFETY: it has no other owner, and the drivers free it from any thread.
unsafe impl Send for DroppedMemory {}

/// What waits to be freed.
#[derive(Default)]
struct DroppedList {
    memory: Vec<DroppedMemory>,
    /// Bytes of all of it.
    size: u64,
    /// Whether no more will come.
    closed: bool,
}

impl DroppedList {
    fn push(&mut self, memory: DroppedMemory) {
        self.size += memory.size;
        self.memory.push(memory);
    }

    fn take(&mut self, index: usize) -> DroppedMemory {
        let memory = self.memory.swap_remove(index);
        self.size -= memory.size;
        memory
    }

    fn take_all(&mut self) -> Vec<DroppedMemory> {
        self.size = 0;
        std::mem::take(&mut self.memory)
    }
}
