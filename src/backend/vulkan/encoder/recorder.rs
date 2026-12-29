//! Command buffers, and what they need while their work runs.

use crate::backend::Allocation;
use crate::backend::vulkan::context::Context;
use crate::backend::vulkan::memory::VulkanAllocation;
use crate::backend::vulkan::timeline::Timeline;
use crate::buffer::MemoryLocation;
use crate::error::Result;
use ash::vk;
use std::sync::Arc;

/// A command buffer, and memory for arguments that are too long for it.
pub struct Recorder {
    context: Arc<Context>,
    pool: vk::CommandPool,
    pub buffer: vk::CommandBuffer,
    pages: Vec<VulkanAllocation>,
    /// The page that is being filled, and how many bytes of it are.
    page: usize,
    used: u64,
    /// What the commands wait for.
    pub waits: Vec<Arc<Timeline>>,
}

impl Recorder {
    /// The least bytes of a page.
    const PAGE: u64 = 1 << 16;
    /// Pages that are kept for later commands.
    const PAGES: usize = 16;

    /// For the queues of a family.
    pub fn new(context: &Arc<Context>, family: u32) -> Result<Self> {
        let device = &context.device;
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(family);
        // SAFETY: the structure lives until after the call.
        let pool = unsafe { device.create_command_pool(&info, None) }.map_err(Context::error)?;
        let mut recorder = Self {
            context: context.clone(),
            pool,
            buffer: vk::CommandBuffer::null(),
            pages: Vec::new(),
            page: 0,
            used: 0,
            waits: Vec::new(),
        };
        let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
        // SAFETY: the structure lives until after the call, and the pool is new.
        let buffers = unsafe { device.allocate_command_buffers(&info) }.map_err(Context::error)?;
        recorder.buffer = buffers.first().copied().ok_or_else(|| Context::failed("no command buffer"))?;
        Ok(recorder)
    }

    /// Lets go of what the commands used, once they are done.
    pub fn release(&mut self) {
        self.waits.clear();
        // One large submission must not keep its memory for good.
        self.pages.truncate(Self::PAGES);
    }

    /// Makes room for new commands, once the last ones are done.
    pub fn reset(&mut self) -> Result<()> {
        // SAFETY: the pool's commands are done, and it is used by one thread.
        unsafe { self.context.device.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty()) }
            .map_err(Context::error)?;
        (self.page, self.used) = (0, 0);
        Ok(())
    }

    /// Copies arguments to memory that lives as long as the work, and gives
    /// their address.
    pub fn store_arguments(&mut self, arguments: &[u8]) -> Result<u64> {
        let size = arguments.len() as u64;
        while self.pages.get(self.page).is_some_and(|page| self.used + size > page.size()) {
            (self.page, self.used) = (self.page + 1, 0);
        }
        if self.page == self.pages.len() {
            let page = VulkanAllocation::new(&self.context, size.max(Self::PAGE), MemoryLocation::DeviceWrite)?;
            self.pages.push(page);
        }
        let page = &self.pages[self.page];
        let mapped = page.mapped().ok_or_else(|| Context::failed("host memory is not mapped"))?;
        // SAFETY: the bytes fit, and no running work uses this part.
        unsafe {
            let to = mapped.add(self.used as usize).as_ptr();
            std::ptr::copy_nonoverlapping(arguments.as_ptr(), to, arguments.len());
        }
        let address = page.address() + self.used;
        self.used += size.next_multiple_of(64);
        Ok(address)
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        // SAFETY: the queue drops recorders only when their work is done.
        unsafe { self.context.device.destroy_command_pool(self.pool, None) };
    }
}
