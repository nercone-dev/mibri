//! The open device, and what all parts of the backend share.
//!
//! How a device is opened: [`Instance`] is the connection to the loader. [`Abilities`] are what a device can do, made of its
//! [`extensions`], [`features`] and limits ([`properties`]). [`Context::new`] opens it with those of them that
//! Mibri uses.

mod abilities;
mod descriptors;
mod extensions;
mod families;
mod features;
mod instance;
mod properties;
mod structures;

pub use abilities::Abilities;
pub use instance::Instance;

use super::allocator::{Allocator, Failure, Part, Purpose, Resident, Sizes};
use crate::backend::Supply;
use crate::compile::spirv::SPIRVWriter;
use crate::device::{BackendKind, DeviceOptions};
use crate::error::{Error, Result};
use crate::precompile::Format;
use crate::system::{Lock, MemoryStatus};
use ash::vk;
use descriptors::Descriptors;
use extensions::Extensions;
use families::Families;
use features::Features;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// An open device.
pub struct Context {
    pub abilities: Abilities,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub families: Families,
    pub descriptors: Descriptors,
    /// The layout of all pipelines: the descriptor set, and room for arguments.
    pub layout: vk::PipelineLayout,
    /// `None` before the device is ready, and once it is closed.
    allocator: Mutex<Option<Allocator>>,
    /// Whether the device was found to be lost. The driver need not say so to
    /// everyone who asks.
    lost: AtomicBool,
    /// Where the code of kernels comes from.
    pub supply: Supply,
    /// Held shared while commands are submitted, and alone while a window
    /// takes its images back.
    pub images: RwLock<()>,
    /// Fences that a window system was given, and did not signal in time.
    late: Mutex<Vec<vk::Fence>>,
    pub instance: Arc<Instance>,
}

impl Context {
    /// The stages that see descriptors and arguments.
    pub const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
        vk::ShaderStageFlags::COMPUTE.as_raw()
            | vk::ShaderStageFlags::VERTEX.as_raw()
            | vk::ShaderStageFlags::FRAGMENT.as_raw(),
    );

    pub fn new(
        instance: Arc<Instance>,
        physical: vk::PhysicalDevice,
        abilities: Abilities,
        asked: &DeviceOptions,
    ) -> Result<Arc<Self>> {
        let functions = &instance.instance;
        // SAFETY: the device is one of the instance.
        let properties = unsafe { functions.get_physical_device_queue_family_properties(physical) };
        let mut families = Families::choose(&properties)
            .ok_or_else(|| Error::Unavailable("the device has no queue for graphics and compute".to_owned()))?;
        let queues = families.create_infos();
        // SAFETY: only queues, features and extensions that the device has are asked for.
        let device = unsafe { Features::used(&abilities).open(functions, physical, &abilities, &queues) }?;
        // SAFETY: the device was just opened with these queues.
        unsafe { families.fill(&device) };
        // From here on dropping the context cleans up.
        let mut context = Self {
            physical,
            device,
            families,
            descriptors: Descriptors::empty(),
            layout: vk::PipelineLayout::null(),
            allocator: Mutex::new(None),
            lost: AtomicBool::new(false),
            supply: Supply::new(Format::SPIRV(abilities.options.clone()), asked),
            images: RwLock::default(),
            late: Mutex::default(),
            abilities,
            instance,
        };
        // SAFETY: the instance and the device are alive, and this is called once.
        unsafe {
            context.descriptors.fill(&context.device, context.abilities.descriptors)?;
            context.layout = context.pipeline_layout()?;
            let sizes = Sizes::up_to(asked.memory_block);
            context.allocator = Mutex::new(Some(Allocator::new(&context.instance.instance, physical, sizes)));
        }
        Ok(Arc::new(context))
    }

    /// Destroys a fence as soon as it is signalled, which may already be so.
    #[cfg(feature = "surface")]
    pub fn destroy_later(&self, fence: vk::Fence) {
        let mut late = Lock::get(&self.late);
        late.push(fence);
        late.retain(|fence| {
            // SAFETY: the fence belongs to this device, and is destroyed only once.
            let is_signalled = unsafe { self.device.get_fence_status(*fence) } == Ok(true);
            if is_signalled {
                // SAFETY: nothing uses a fence that is signalled.
                unsafe { self.device.destroy_fence(*fence, None) };
            }
            !is_signalled
        });
    }

    fn pipeline_layout(&self) -> Result<vk::PipelineLayout> {
        let layouts = [self.descriptors.layout];
        let ranges = [vk::PushConstantRange {
            stage_flags: Self::STAGES,
            offset: 0,
            size: self.abilities.options.push_constants,
        }];
        let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges);
        // SAFETY: the pointers in the structures live until after the call.
        unsafe { self.device.create_pipeline_layout(&info, None) }.map_err(Self::error)
    }

    /// The error for what the driver answered.
    pub fn error(result: vk::Result) -> Error {
        match result {
            // The frontend makes room, and tries again.
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
            | vk::Result::ERROR_OUT_OF_HOST_MEMORY
            | vk::Result::ERROR_TOO_MANY_OBJECTS => Error::OutOfMemory { bytes: 0 },
            vk::Result::ERROR_DEVICE_LOST => {
                Error::DeviceLost { backend: BackendKind::Vulkan, message: result.to_string() }
            }
            _ => Self::failed(result.to_string()),
        }
    }

    pub fn failed(message: impl Into<String>) -> Error {
        Error::Driver { backend: BackendKind::Vulkan, message: message.into() }
    }

    /// Notes that the device is lost, and gives the error.
    pub fn lose(&self) -> Error {
        self.lost.store(true, Ordering::Release);
        Self::error(vk::Result::ERROR_DEVICE_LOST)
    }

    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }

    /// Memory for a buffer or an image.
    pub fn allocate(&self, requirements: vk::MemoryRequirements, purpose: Purpose, resident: Resident) -> Result<Part> {
        let mut allocator = Lock::get(&self.allocator);
        let allocator = allocator.as_mut().ok_or_else(|| Self::failed("the device is closed"))?;
        // SAFETY: the resident was made with this device.
        let result = unsafe { allocator.allocate(&self.device, requirements, purpose, resident) };
        result.map_err(|failure| match failure {
            Failure::OutOfMemory => Error::OutOfMemory { bytes: requirements.size },
            Failure::NoSuchMemory => Self::failed("the device has no memory of the kind that is needed"),
            Failure::Driver(error) => Self::error(error),
        })
    }

    /// Gives memory that is kept for later back to the driver.
    pub fn trim(&self) {
        if let Some(allocator) = Lock::get(&self.allocator).as_mut() {
            // SAFETY: it is the device that all of the memory is from.
            unsafe { allocator.trim(&self.device) };
        }
    }

    /// Gives back what [`allocate`](Self::allocate) gave.
    pub fn free(&self, part: Part) {
        if let Some(allocator) = Lock::get(&self.allocator).as_mut() {
            // SAFETY: whoever held the memory does not use it any more.
            unsafe { allocator.free(&self.device, part) };
        }
    }

    /// Makes an allocation of the driver that is not for dividing.
    pub fn import(&self, info: &vk::MemoryAllocateInfo<'_>) -> Result<vk::DeviceMemory> {
        let full = Error::OutOfMemory { bytes: info.allocation_size };
        let mut allocator = Lock::get(&self.allocator);
        let allocator = allocator.as_mut().ok_or_else(|| Self::failed("the device is closed"))?;
        allocator.enter().map_err(|_| full)?;
        // SAFETY: the caller's structures are valid.
        unsafe { self.device.allocate_memory(info, None) }.map_err(|error| {
            allocator.leave();
            Self::error(error)
        })
    }

    /// Gives back what [`import`](Self::import) gave.
    ///
    /// # Safety
    ///
    /// Nothing uses the memory any more.
    pub unsafe fn release(&self, memory: vk::DeviceMemory) {
        // SAFETY: passed on to the caller.
        unsafe { self.device.free_memory(memory, None) };
        if let Some(allocator) = Lock::get(&self.allocator).as_mut() {
            allocator.leave();
        }
    }

    /// The device's own memory. Without the driver's word on what is left, all
    /// is that this program does not hold.
    pub fn memory(&self) -> MemoryStatus {
        let has_budget = self.abilities.extensions.has(Extensions::BUDGET);
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default();
        if has_budget {
            properties = properties.push_next(&mut budget);
        }
        // SAFETY: the structures live until after the call, and the device
        // knows both.
        unsafe { self.instance.instance.get_physical_device_memory_properties2(self.physical, &mut properties) };
        let heaps = properties.memory_properties;
        let own = |i: &usize| heaps.memory_heaps[*i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let own: Vec<usize> = (0..heaps.memory_heap_count as usize).filter(own).collect();
        let total = own.iter().map(|i| heaps.memory_heaps[*i].size).sum();
        let available = if has_budget {
            // (Some drivers allow more than they have.)
            let budget_of = |i: &usize| budget.heap_budget[*i].min(heaps.memory_heaps[*i].size);
            own.iter().map(|i| budget_of(i).saturating_sub(budget.heap_usage[*i])).sum()
        } else {
            // (With the blocks of the host's memory, which are few and not told
            // apart.)
            let held = Lock::get(&self.allocator).as_ref().map_or(0, Allocator::capacity);
            total - held.min(total)
        };
        MemoryStatus { total, available }
    }

    /// Puts an image into the descriptor set and gives its number there.
    pub fn bind_image(&self, binding: u32, view: vk::ImageView, layout: vk::ImageLayout) -> Result<u32> {
        let info = vk::DescriptorImageInfo::default().image_view(view).image_layout(layout);
        self.descriptors.bind(&self.device, binding, info)
    }

    /// Puts a sampler into the descriptor set and gives its number there.
    pub fn bind_sampler(&self, sampler: vk::Sampler) -> Result<u32> {
        let info = vk::DescriptorImageInfo::default().sampler(sampler);
        self.descriptors.bind(&self.device, SPIRVWriter::SAMPLERS, info)
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: everything made with the device keeps the context, so
        // nothing else is left. Null handles are ignored.
        unsafe {
            // (Which waits for the fences of what windows showed, too.)
            let _ = self.device.device_wait_idle();
            Lock::get(&self.late).drain(..).for_each(|fence| self.device.destroy_fence(fence, None));
            if let Some(allocator) = Lock::get(&self.allocator).take() {
                allocator.close(&self.device);
            }
            self.device.destroy_pipeline_layout(self.layout, None);
            self.descriptors.destroy(&self.device);
            self.device.destroy_device(None);
        }
    }
}
