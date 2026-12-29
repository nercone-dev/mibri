//! Queues that a program opens.

use super::Device;
use crate::backend::QueueObject;
use crate::commands::{Commands, Queue};
use crate::error::Result;
use std::fmt;
use std::sync::Arc;

/// A queue beside the device's own.
#[derive(Clone)]
pub struct DeviceQueue {
    pub(super) device: Device,
    pub(super) queue: Arc<Queue>,
}

impl fmt::Debug for DeviceQueue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceQueue").field("device", &self.device).field("kind", &self.queue.kind).finish()
    }
}

impl DeviceQueue {
    /// Starts a list of commands for this queue.
    pub fn commands(&self) -> Commands {
        Commands::new(&self.device, self.queue.clone())
    }

    /// Waits for everything submitted to this queue, and reports its failures as
    /// [`Device::wait`] does those of the device's own queue.
    pub fn wait(&self) -> Result<()> {
        let result = self.queue.wait_all();
        self.device.0.backend.settle();
        result
    }

    /// The queue of the backend.
    pub fn object(&self) -> &Arc<dyn QueueObject> {
        self.queue.object()
    }
}
