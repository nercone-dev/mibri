//! Mutexes after a panic.

use std::sync::{Mutex, MutexGuard, PoisonError};

/// How Mibri takes mutexes.
pub(crate) struct Lock;

impl Lock {
    /// The data of a mutex, also after a panic of another thread: everything
    /// Mibri locks is consistent between statements.
    pub fn get<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
