//! Memory, and when it is given back.

use super::driver::{StreamDevice, StreamDriver};
use super::queue::Event;
use crate::backend::Allocation;
use crate::buffer::MemoryLocation;
use crate::device::Lock;
use crate::error::{Error, Result};
use std::any::Any;
use std::collections::HashMap;
use std::ffi::{c_int, c_uint, c_void};
use std::ptr::{NonNull, null_mut};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, RwLock, TryLockError};
use std::thread::JoinHandle;
use std::time::Duration;

/// Memory of the driver that nobody uses any more.
pub(super) struct Freed {
    pub(super) address: u64,
    /// Where the host sees it, if it is memory of the host.
    pub(super) host: *mut c_void,
    size: u64,
    location: MemoryLocation,
}

// SAFETY: it has no other owner, and the drivers free it from any thread.
unsafe impl Send for Freed {}

#[derive(Default)]
struct Waste {
    memory: Vec<Freed>,
    /// Bytes of all of it.
    size: u64,
    closed: bool,
}

impl Waste {
    fn push(&mut self, freed: Freed) {
        self.size += freed.size;
        self.memory.push(freed);
    }

    fn take(&mut self, index: usize) -> Freed {
        let freed = self.memory.swap_remove(index);
        self.size -= freed.size;
        freed
    }

    fn take_all(&mut self) -> Vec<Freed> {
        self.size = 0;
        std::mem::take(&mut self.memory)
    }
}

/// What the threads of a [`Reclaimer`] share.
pub(super) struct Yard {
    pub(super) device: StreamDevice,
    /// Bytes that may wait to be freed.
    most: u64,
    waste: Mutex<Waste>,
    /// There is waste, or no more will come.
    changed: Condvar,
    /// Held shared while work is given to a stream, and alone while memory is
    /// freed.
    pub(super) gate: RwLock<()>,
    /// Held while memory is freed when nothing works.
    freeing: Mutex<()>,
    /// The end of the last work of each stream.
    pub(super) ends: Mutex<HashMap<usize, Arc<Event>>>,
}

/// Frees memory when no stream works. The drivers wait for all of them before
/// they free anything, and keep other threads from allocating meanwhile, so
/// that dropping a small buffer could cost a frame. Until then, the memory
/// serves new buffers of about the same size.
pub(super) struct Reclaimer {
    pub(super) yard: Arc<Yard>,
    /// `None` if it could not be started. Then memory is freed at once.
    thread: Option<JoinHandle<()>>,
}

impl Yard {
    /// Whether no stream has anything to do. A stream that failed has nothing.
    fn is_idle(&self) -> bool {
        let mut ends = Lock::get(&self.ends);
        ends.retain(|_, end| !end.is_done().unwrap_or(true));
        ends.is_empty()
    }

    /// Frees everything if no stream works, and tells whether it did. What
    /// another thread began to free is freed when this returns.
    pub(super) fn try_free(&self) -> bool {
        self.free_alone(Lock::get(&self.freeing))
    }

    /// The same, for the one who frees.
    fn free_alone(&self, _one: MutexGuard<'_, ()>) -> bool {
        let Ok(_alone) = self.gate.try_write() else { return false };
        if !self.is_idle() {
            return false;
        }
        let memory = Lock::get(&self.waste).take_all();
        memory.into_iter().for_each(|freed| self.device.free(freed));
        true
    }

    /// Frees everything, however long the driver waits for that.
    fn free_now(&self) {
        // (Also what another thread frees now is there then.)
        let _one = Lock::get(&self.freeing);
        let memory = Lock::get(&self.waste).take_all();
        memory.into_iter().for_each(|freed| self.device.free(freed));
    }

    /// Waits for waste, and then for a moment without work.
    fn work(&self) {
        const SHORTEST: Duration = Duration::from_millis(1);
        const LONGEST: Duration = Duration::from_millis(64);
        loop {
            let mut waste = Lock::get(&self.waste);
            while waste.memory.is_empty() && !waste.closed {
                waste = self.changed.wait(waste).unwrap_or_else(PoisonError::into_inner);
            }
            let closed = waste.closed;
            drop(waste);
            if closed {
                // Nobody has the device any more, so nothing waits for this.
                self.free_now();
                return;
            }
            let mut pause = SHORTEST;
            while !self.try_free() {
                let waste = Lock::get(&self.waste);
                if waste.closed {
                    break;
                }
                drop(self.changed.wait_timeout(waste, pause));
                pause = (pause * 2).min(LONGEST);
            }
        }
    }
}

impl Reclaimer {
    pub(super) fn new(device: StreamDevice, most: u64) -> Self {
        let yard = Arc::new(Yard {
            device,
            most,
            waste: Mutex::default(),
            changed: Condvar::new(),
            gate: RwLock::default(),
            freeing: Mutex::default(),
            ends: Mutex::default(),
        });
        let shared = yard.clone();
        let thread = std::thread::Builder::new().name("mibri-free".to_owned()).spawn(move || shared.work()).ok();
        Self { yard, thread }
    }

    fn free(&self, freed: Freed) {
        if self.thread.is_none() {
            return self.yard.device.free(freed);
        }
        let mut waste = Lock::get(&self.yard.waste);
        // (Otherwise the thread looks already.)
        let is_first = waste.memory.is_empty();
        waste.push(freed);
        let is_much = waste.size > self.yard.most;
        drop(waste);
        // At once if that keeps nobody waiting, not this thread either: another one that
        // frees may have to wait for all work. The thread is for the rest only: a program
        // that ended meanwhile would take the driver away under it.
        let is_freed = match self.yard.freeing.try_lock() {
            Ok(one) => self.yard.free_alone(one),
            Err(TryLockError::Poisoned(one)) => self.yard.free_alone(one.into_inner()),
            Err(TryLockError::WouldBlock) => false,
        };
        if !is_freed {
            if is_much {
                self.yard.free_now();
            } else if is_first {
                self.yard.changed.notify_all();
            }
        }
    }

    /// Memory of at least this size that waits to be freed, and hardly more.
    fn reuse(&self, size: u64, location: MemoryLocation) -> Option<Freed> {
        let mut waste = Lock::get(&self.yard.waste);
        let fits =
            |freed: &Freed| freed.location == location && (size..=size.saturating_add(size / 8)).contains(&freed.size);
        let index = waste.memory.iter().position(fits)?;
        Some(waste.take(index))
    }

    /// Bytes on the device that are about to be free.
    pub(super) fn waiting(&self) -> u64 {
        let waste = Lock::get(&self.yard.waste);
        waste.memory.iter().filter(|freed| freed.host.is_null()).map(|freed| freed.size).sum()
    }
}

impl Drop for Reclaimer {
    fn drop(&mut self) {
        Lock::get(&self.yard.waste).closed = true;
        self.yard.changed.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub(super) struct StreamAllocation {
    pub(super) device: StreamDevice,
    /// Who frees it. `None` for memory that belongs to someone else.
    pub(super) reclaimer: Option<Arc<Reclaimer>>,
    pub(super) address: u64,
    pub(super) mapped: Option<NonNull<u8>>,
    pub(super) size: u64,
    /// What the driver gave, which may be a little more.
    pub(super) room: u64,
    pub(super) location: MemoryLocation,
}

// SAFETY: plain memory; who may touch it when is up to the frontend.
unsafe impl Send for StreamAllocation {}
// SAFETY: as above.
unsafe impl Sync for StreamAllocation {}

impl StreamAllocation {
    pub(super) fn new(reclaimer: &Arc<Reclaimer>, size: u64, location: MemoryLocation) -> Result<Self> {
        const MAPPED: c_uint = 2;
        const WRITE_COMBINED: c_uint = 4;
        let device = reclaimer.yard.device;
        let functions = device.functions()?;
        let allocate = |make: &mut dyn FnMut() -> c_int| {
            match make() {
                // Dropped memory may still be on its way back, or another thread
                // have freed some just now.
                StreamDriver::OUT_OF_MEMORY => {
                    reclaimer.yard.free_now();
                    device.check(make())
                }
                code => device.check(code),
            }
            .map_err(|error| match error {
                Error::OutOfMemory { .. } => Error::OutOfMemory { bytes: size },
                error => error,
            })
        };
        if let Some(Freed { address, host, size: room, .. }) = reclaimer.reuse(size, location) {
            let (reclaimer, mapped) = (Some(reclaimer.clone()), NonNull::new(host.cast()));
            return Ok(Self { device, reclaimer, address, mapped, size, room, location });
        }
        let bytes = usize::try_from(size).map_err(|_| Error::OutOfMemory { bytes: size })?;
        let mut address = 0;
        let mut mapped = None;
        // SAFETY: the functions write one address each.
        unsafe {
            if location == MemoryLocation::Device {
                allocate(&mut || (functions.allocate)(&mut address, bytes))?;
            } else {
                let flags = if location == MemoryLocation::HostRead { MAPPED } else { MAPPED | WRITE_COMBINED };
                let mut host = null_mut();
                allocate(&mut || (functions.allocate_host)(&mut host, bytes, flags))?;
                mapped = NonNull::new(host.cast());
                let found = device.check((functions.host_address)(&mut address, host, 0));
                if let Err(error) = found {
                    (functions.free_host)(host);
                    return Err(error);
                }
            }
        }
        let reclaimer = Some(reclaimer.clone());
        Ok(Self { device, reclaimer, address, mapped, size, room: size, location })
    }
}

impl Allocation for StreamAllocation {
    fn address(&self) -> u64 {
        self.address
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn mapped(&self) -> Option<NonNull<u8>> {
        self.mapped
    }

    fn location(&self) -> MemoryLocation {
        self.location
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for StreamAllocation {
    fn drop(&mut self) {
        let host = self.mapped.map_or(null_mut(), |p| p.as_ptr().cast());
        match &self.reclaimer {
            Some(reclaimer) => {
                let (address, size, location) = (self.address, self.room, self.location);
                reclaimer.free(Freed { address, host, size, location });
            }
            // At once: its owner may free it as soon as this returns.
            None => {
                if let Ok(functions) = self.device.functions() {
                    // SAFETY: this is the only owner, and the frontend dropped
                    // it after all work that uses it.
                    unsafe { (functions.unregister_host)(host) };
                }
            }
        }
    }
}
