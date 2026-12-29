//! Tells when work is done.

use super::backlog::Backlog;
use crate::backend::QueueObject;
use crate::error::Result;
use std::fmt;
use std::sync::{Arc, Weak};
use std::time::Duration;

/// Tells when submitted work is done.
#[derive(Clone)]
pub struct Fence {
    pub(crate) queue: Arc<dyn QueueObject>,
    pub(super) owner: Weak<Backlog>,
    pub(crate) submission: u64,
}

impl fmt::Debug for Fence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fence").field("submission", &self.submission).finish_non_exhaustive()
    }
}

impl Fence {
    /// Waits, and reports if the work failed. After this nothing that the work used is
    /// kept for its sake: buffers without a handle are freed.
    pub fn wait(&self) -> Result<()> {
        let result = self.queue.wait(self.submission, None);
        if let Some(backlog) = self.owner.upgrade() {
            backlog.release_all_until(self.submission);
        }
        result
    }

    /// Waits no longer than that, and gives [`Error::Timeout`](crate::Error::Timeout) if the work is not over then.
    /// What it used is freed later, as that can take time of its own.
    pub fn wait_timeout(&self, timeout: Duration) -> Result<()> {
        self.queue.wait(self.submission, Some(timeout))
    }

    /// Whether the work is over, without waiting. An error says that it failed.
    pub fn is_done(&self) -> Result<bool> {
        self.queue.is_done(self.submission)
    }
}
