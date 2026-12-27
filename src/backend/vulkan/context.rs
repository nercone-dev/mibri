mod abilities;
mod instance;

pub use abilities::Abilities;
pub use instance::Instance;

use super::allocator::{Allocator, Failure, Part, Purpose, Sizes};
use crate::backend::Slots;
use crate::compile::spirv::SPIRVWriter;
use crate::device::{BackendKind, DeviceOptions, Lock, QueueKind};
use crate::engine::Supply;
use crate::error::{Error, Result};
use crate::memory::MemoryStatus;
use crate::precompile::Format;
use abilities::{Family, Later, ShaderFMAFeatures, UnifiedLayoutsFeatures};
use ash::vk;
use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// What memory is allocated for.
#[derive(Clone, Copy)]
pub enum Resident {
    Buffer(vk::Buffer),
    Image(vk::Image),
}

/// An open device.
pub struct Context {
    pub abilities: Abilities,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub layout: vk::PipelineLayout,
    pub set: vk::DescriptorSet,
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    allocator: Mutex<Option<Allocator>>,
    /// Bytes the allocator takes from the driver at once.
    memory_block: u64,
    slots: Mutex<[Slots; 3]>,
    /// Whether the device was found to be lost. The driver need not say so to
    /// everyone who asks.
    lost: AtomicBool,
    /// Where the code of kernels comes from.
    pub supply: Supply,
    /// Held shared while commands are submitted, and alone while a window
    /// takes its images back.
    pub images: RwLock<()>,
    /// For the kinds of queues, in order; kinds may share one.
    families: Vec<Family>,
    kinds: [usize; 3],
    /// The families' numbers.
    pub sharing: Vec<u32>,
    pub instance: Arc<Instance>,
}

impl Context {
    pub const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
        vk::ShaderStageFlags::COMPUTE.as_raw()
            | vk::ShaderStageFlags::VERTEX.as_raw()
            | vk::ShaderStageFlags::FRAGMENT.as_raw(),
    );

    /// Bytes of the first block of memory. What is larger than the next block
    /// gets an allocation of its own, of which drivers allow some thousands: of
    /// this size, they are enough for any card.
    const FIRST_BLOCK: u64 = 16 << 20;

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

    /// Notes that the device is lost, and gives the error.
    pub fn lose(&self) -> Error {
        self.lost.store(true, Ordering::Release);
        Self::error(vk::Result::ERROR_DEVICE_LOST)
    }

    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }

    pub fn failed(message: impl Into<String>) -> Error {
        Error::Driver { backend: BackendKind::Vulkan, message: message.into() }
    }

    /// Finds queues for each kind: beside each other if there are any.
    fn choose_families(families: &[vk::QueueFamilyProperties]) -> Option<([usize; 3], Vec<u32>)> {
        use vk::QueueFlags as Flags;
        let find = |has: Flags, lacks: Flags| {
            let fits = |f: &vk::QueueFamilyProperties| f.queue_flags.contains(has) && !f.queue_flags.intersects(lacks);
            families.iter().position(|f| f.queue_count > 0 && fits(f)).map(|i| i as u32)
        };
        let general = find(Flags::GRAPHICS | Flags::COMPUTE, Flags::empty())?;
        let compute = find(Flags::COMPUTE, Flags::GRAPHICS).unwrap_or(general);
        let unfit = Flags::GRAPHICS | Flags::COMPUTE | Flags::VIDEO_DECODE_KHR | Flags::VIDEO_ENCODE_KHR;
        let copy = find(Flags::TRANSFER, unfit).unwrap_or(compute);
        let mut distinct: Vec<u32> = Vec::new();
        let kinds = [general, compute, copy].map(|family| {
            distinct.iter().position(|f| *f == family).unwrap_or_else(|| {
                distinct.push(family);
                distinct.len() - 1
            })
        });
        Some((kinds, distinct))
    }

    pub fn new(
        instance: Arc<Instance>,
        physical: vk::PhysicalDevice,
        abilities: Abilities,
        asked: &DeviceOptions,
    ) -> Result<Arc<Self>> {
        /// Queues of a family that are used at the same time.
        const QUEUES: u32 = 4;
        const TEXEL: vk::Extent3D = vk::Extent3D { width: 1, height: 1, depth: 1 };
        let functions = &instance.instance;
        // SAFETY: the pointers in the structures live until after each call,
        // and only features and extensions the device has are asked for.
        unsafe {
            let properties = functions.get_physical_device_queue_family_properties(physical);
            let (kinds, families) = Self::choose_families(&properties)
                .ok_or_else(|| Error::Unavailable("the device has no queue for graphics and compute".to_owned()))?;
            let priorities = [1.0; QUEUES as usize];
            let count = |family: u32| properties[family as usize].queue_count.min(QUEUES);
            let queues: Vec<_> = families
                .iter()
                .map(|family| {
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(*family)
                        .queue_priorities(&priorities[..count(*family) as usize])
                })
                .collect();
            let (info, options) = (&abilities.info, &abilities.options);
            let core = vk::PhysicalDeviceFeatures::default()
                .shader_int64(true)
                .shader_int16(true)
                .shader_float64(info.float64)
                .shader_storage_image_read_without_format(true)
                .shader_storage_image_write_without_format(true)
                .shader_sampled_image_array_dynamic_indexing(true)
                .shader_storage_image_array_dynamic_indexing(true)
                .draw_indirect_first_instance(info.indirect_draws)
                .multi_draw_indirect(abilities.draws_at_once > 1)
                .full_draw_index_uint32(abilities.full_indices);
            let mut v11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
                .shader_int8(true)
                .shader_float16(info.float16)
                .storage_buffer8_bit_access(true)
                .buffer_device_address(true)
                .timeline_semaphore(true)
                .runtime_descriptor_array(true)
                .shader_sampled_image_array_non_uniform_indexing(true)
                .shader_storage_image_array_non_uniform_indexing(true)
                .descriptor_binding_partially_bound(true)
                .descriptor_binding_update_unused_while_pending(true)
                .descriptor_binding_sampled_image_update_after_bind(true)
                .descriptor_binding_storage_image_update_after_bind(true)
                .shader_subgroup_extended_types(true)
                .shader_buffer_int64_atomics(info.atomic64)
                .shader_shared_int64_atomics(info.atomic64)
                .vulkan_memory_model(!abilities.target.tiles.is_empty())
                .vulkan_memory_model_device_scope(!abilities.target.tiles.is_empty());
            let mut later = Later::default();
            later.synchronization = later.synchronization.synchronization2(true);
            later.rendering = later.rendering.dynamic_rendering(true);
            later.subgroups = later.subgroups.subgroup_size_control(true).compute_full_subgroups(true);
            later.dot_products = later.dot_products.shader_integer_dot_product(true);
            later.demotion = later.demotion.shader_demote_to_helper_invocation(true);
            later.maintenance = later.maintenance.maintenance4(true);
            let mut atomics = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default()
                .shader_buffer_float32_atomic_add(abilities.float_atomics[0])
                .shader_shared_float32_atomics(abilities.float_atomics[1])
                .shader_shared_float32_atomic_add(abilities.float_atomics[1]);
            let mut matrix = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let mut reconvergence =
                vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default().shader_maximal_reconvergence(true);
            let mut fma = ShaderFMAFeatures::default();
            [fma.float16, fma.float32, fma.float64] = options.fma.map(vk::Bool32::from);
            let mut unified = UnifiedLayoutsFeatures::default();
            unified.layouts = vk::TRUE;
            #[cfg(feature = "surface")]
            let mut fences = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default().swapchain_maintenance1(true);
            let mut extensions = abilities.extensions.clone();
            if abilities.target.tiles.is_empty() {
                extensions.remove(Abilities::MATRIX);
            }
            if !options.maximal_reconvergence {
                extensions.remove(Abilities::RECONVERGENCE);
            }
            let names: Vec<_> = extensions.iter().map(|name| name.as_ptr()).collect();
            let mut create = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&names)
                .enabled_features(&core)
                .push_next(&mut v11)
                .push_next(&mut v12)
                .push_next(&mut later.synchronization)
                .push_next(&mut later.rendering)
                .push_next(&mut later.subgroups)
                .push_next(&mut later.demotion);
            if options.dot_products {
                create = create.push_next(&mut later.dot_products);
            }
            if abilities.has_maintenance {
                create = create.push_next(&mut later.maintenance);
            }
            if extensions.contains(Abilities::FLOAT_ATOMICS) {
                create = create.push_next(&mut atomics);
            }
            if extensions.contains(Abilities::MATRIX) {
                create = create.push_next(&mut matrix);
            }
            if extensions.contains(Abilities::RECONVERGENCE) {
                create = create.push_next(&mut reconvergence);
            }
            if extensions.contains(Abilities::FMA) {
                create = create.push_next(&mut fma);
            }
            if abilities.unifies_layouts {
                create = create.push_next(&mut unified);
            }
            #[cfg(feature = "surface")]
            if abilities.tells_shown {
                create = create.push_next(&mut fences);
            }
            let mut device = functions.create_device(physical, &create, None).map_err(Self::error)?;
            if !abilities.is_1_3 {
                device = Self::with_extensions(functions, &device);
            }
            let families = families.iter().map(|family| Family {
                index: *family,
                queues: (0..count(*family))
                    .map(|i| Arc::new(Mutex::new(device.get_device_queue(*family, i))))
                    .collect(),
                next: AtomicUsize::new(0),
                copies_texels: properties[*family as usize].min_image_transfer_granularity == TEXEL,
            });
            let families: Vec<_> = families.collect();
            // From here on dropping the context cleans up.
            let mut context = Self {
                physical,
                layout: vk::PipelineLayout::null(),
                set: vk::DescriptorSet::null(),
                pool: vk::DescriptorPool::null(),
                set_layout: vk::DescriptorSetLayout::null(),
                allocator: Mutex::new(None),
                supply: Supply::new(Format::SPIRV(abilities.options.clone()), asked),
                memory_block: asked.memory_block.clamp(4 << 20, 256 << 20).next_multiple_of(4 << 20),
                slots: Mutex::new(abilities.descriptors.map(Slots::new)),
                images: RwLock::default(),
                lost: AtomicBool::new(false),
                kinds,
                sharing: families.iter().map(|f| f.index).collect(),
                families,
                device,
                abilities,
                instance,
            };
            context.fill()?;
            Ok(Arc::new(context))
        }
    }

    /// The functions of a device of Vulkan 1.2, with those that only extensions
    /// have under the names that 1.3 gave them.
    ///
    /// # Safety
    ///
    /// The device has the extensions.
    unsafe fn with_extensions(functions: &ash::Instance, device: &ash::Device) -> ash::Device {
        let find = |name: &CStr| {
            let renamed = Later::FUNCTIONS.iter().find(|(new, _)| *new == name);
            let name = renamed.map_or(name, |(_, old)| *old);
            // SAFETY: the device is valid.
            let function = unsafe { functions.get_device_proc_addr(device.handle(), name.as_ptr()) };
            function.map_or(std::ptr::null(), |function| function as *const c_void)
        };
        // SAFETY: these are functions of the device.
        unsafe { ash::Device::load_with(find, device.handle()) }
    }

    /// Descriptors change while work runs that uses others of the set.
    const BINDING_FLAGS: [vk::DescriptorBindingFlags; 3] = [vk::DescriptorBindingFlags::from_raw(
        vk::DescriptorBindingFlags::PARTIALLY_BOUND.as_raw()
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND.as_raw()
            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING.as_raw(),
    ); 3];

    /// As many descriptors as one set can have on this device, up to `counts`.
    fn supported_descriptors(&self, types: [(u32, vk::DescriptorType); 3], mut counts: [u32; 3]) -> [u32; 3] {
        let flags = Self::BINDING_FLAGS;
        loop {
            let bindings = Self::bindings(types, counts);
            let mut flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let info = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .bindings(&bindings)
                .push_next(&mut flags);
            let mut support = vk::DescriptorSetLayoutSupport::default();
            // SAFETY: the structures live until after the call.
            unsafe { self.device.get_descriptor_set_layout_support(&info, &mut support) };
            if support.supported == vk::TRUE || counts.iter().all(|count| *count <= 1) {
                return counts;
            }
            counts = counts.map(|count| (count / 2).max(1));
        }
    }

    fn bindings(
        types: [(u32, vk::DescriptorType); 3],
        counts: [u32; 3],
    ) -> [vk::DescriptorSetLayoutBinding<'static>; 3] {
        std::array::from_fn(|i| {
            let (binding, ty) = types[i];
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(ty)
                .descriptor_count(counts[i])
                .stage_flags(Self::STAGES)
        })
    }

    /// Makes what every program and texture uses.
    ///
    /// # Safety
    ///
    /// To be called once, by `new`.
    unsafe fn fill(&mut self) -> Result<()> {
        let types = [
            (SPIRVWriter::TEXTURES, vk::DescriptorType::SAMPLED_IMAGE),
            (SPIRVWriter::SAMPLERS, vk::DescriptorType::SAMPLER),
            (SPIRVWriter::STORAGE, vk::DescriptorType::STORAGE_IMAGE),
        ];
        let counts = self.supported_descriptors(types, self.abilities.descriptors);
        self.slots = Mutex::new(counts.map(Slots::new));
        let bindings = Self::bindings(types, counts);
        let flags = Self::BINDING_FLAGS;
        let device = &self.device;
        let sizes: Vec<_> = types
            .iter()
            .zip(counts)
            .map(|((_, ty), count)| vk::DescriptorPoolSize { ty: *ty, descriptor_count: count })
            .collect();
        // SAFETY: the pointers in the structures live until after each call.
        unsafe {
            let mut flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let info = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .bindings(&bindings)
                .push_next(&mut flags);
            self.set_layout = device.create_descriptor_set_layout(&info, None).map_err(Self::error)?;
            let info = vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                .max_sets(1)
                .pool_sizes(&sizes);
            self.pool = device.create_descriptor_pool(&info, None).map_err(Self::error)?;
            let layouts = [self.set_layout];
            let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&layouts);
            let sets = device.allocate_descriptor_sets(&info).map_err(Self::error)?;
            self.set = sets.first().copied().ok_or_else(|| Self::failed("no descriptor set"))?;
            let range = vk::PushConstantRange {
                stage_flags: Self::STAGES,
                offset: 0,
                size: self.abilities.options.push_constants,
            };
            let ranges = [range];
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges);
            self.layout = device.create_pipeline_layout(&info, None).map_err(Self::error)?;
        }
        let first = Self::FIRST_BLOCK.min(self.memory_block);
        // Each block is twice as large as the one before. Memory of the host is
        // used for less, so its blocks stay smaller.
        let most_of_host = (self.memory_block / 4).next_multiple_of(4 << 20).max(first);
        let sizes = Sizes { first, most: self.memory_block, most_of_host };
        // SAFETY: the instance and the device are alive.
        self.allocator = Mutex::new(Some(unsafe { Allocator::new(&self.instance.instance, self.physical, sizes) }));
        Ok(())
    }

    fn family(&self, kind: QueueKind) -> &Family {
        let kind = match kind {
            QueueKind::General => 0,
            QueueKind::Compute => 1,
            QueueKind::Copy => 2,
        };
        &self.families[self.kinds[kind]]
    }

    /// The number of the family whose queues do work of a kind.
    #[cfg(feature = "surface")]
    pub fn family_index(&self, kind: QueueKind) -> u32 {
        self.family(kind).index
    }

    /// A queue for work of a kind, and the number of its family.
    pub fn queue(&self, kind: QueueKind) -> (Arc<Mutex<vk::Queue>>, u32) {
        let family = self.family(kind);
        let next = family.next.fetch_add(1, Ordering::Relaxed);
        (family.queues[next % family.queues.len()].clone(), family.index)
    }

    /// Whether work of the general kind is all that queues of a family do.
    pub fn is_general(&self, family: u32) -> bool {
        self.families[self.kinds[0]].index == family
    }

    /// Whether queues of a family run kernels.
    pub fn computes(&self, family: u32) -> bool {
        self.is_general(family) || self.families[self.kinds[1]].index == family
    }

    /// Whether queues of a family copy any part of a texture.
    pub fn copies_texels(&self, family: u32) -> bool {
        self.families.iter().any(|f| f.index == family && f.copies_texels)
    }

    pub fn allocate(&self, requirements: vk::MemoryRequirements, purpose: Purpose, resident: Resident) -> Result<Part> {
        let mut allocator = Lock::get(&self.allocator);
        let allocator = allocator.as_mut().ok_or_else(|| Self::failed("the device is closed"))?;
        // In a block, something large would leave most of the rest to nobody.
        let is_own = requirements.size > self.memory_block / 2;
        // SAFETY: the resident was made with this device.
        let result = unsafe {
            match allocator.allocate(&self.device, requirements, purpose, resident, is_own) {
                // There may be room for this, but not for a whole new block.
                // Nor may others go without what is kept for later.
                Err(Failure::OutOfMemory) if allocator.trim(&self.device) || !is_own => {
                    allocator.allocate(&self.device, requirements, purpose, resident, true)
                }
                result => result,
            }
        };
        result.map_err(|failure| match failure {
            Failure::OutOfMemory => Error::OutOfMemory { bytes: requirements.size },
            Failure::NoSuchMemory => Self::failed("the device has no memory of the kind that is needed"),
            Failure::Driver(error) => Self::error(error),
        })
    }

    /// The device's own memory. Without the driver's word on what is left, all
    /// is that this program does not hold.
    pub fn memory(&self) -> MemoryStatus {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default();
        if self.abilities.extensions.contains(Abilities::BUDGET) {
            properties = properties.push_next(&mut budget);
        }
        // SAFETY: the structures live until after the call, and the device
        // knows both.
        unsafe { self.instance.instance.get_physical_device_memory_properties2(self.physical, &mut properties) };
        let heaps = properties.memory_properties;
        let own = |i: &usize| heaps.memory_heaps[*i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let own: Vec<usize> = (0..heaps.memory_heap_count as usize).filter(own).collect();
        let total = own.iter().map(|i| heaps.memory_heaps[*i].size).sum();
        let available = if self.abilities.extensions.contains(Abilities::BUDGET) {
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

    /// Puts an image into the descriptor set and gives its number there.
    pub fn bind_image(&self, binding: u32, view: vk::ImageView, layout: vk::ImageLayout) -> Result<u32> {
        let ty = if binding == SPIRVWriter::STORAGE {
            vk::DescriptorType::STORAGE_IMAGE
        } else {
            vk::DescriptorType::SAMPLED_IMAGE
        };
        let info = vk::DescriptorImageInfo::default().image_view(view).image_layout(layout);
        self.bind(binding, ty, info)
    }

    pub fn bind_sampler(&self, sampler: vk::Sampler) -> Result<u32> {
        let info = vk::DescriptorImageInfo::default().sampler(sampler);
        self.bind(SPIRVWriter::SAMPLERS, vk::DescriptorType::SAMPLER, info)
    }

    fn bind(&self, binding: u32, ty: vk::DescriptorType, info: vk::DescriptorImageInfo) -> Result<u32> {
        let mut slots = Lock::get(&self.slots);
        // (Finished work may still hold some, which the frontend lets go of.)
        let slot = slots[binding as usize].take().ok_or(Error::OutOfMemory { bytes: 0 })?;
        let infos = [info];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(binding)
            .dst_array_element(slot)
            .descriptor_type(ty)
            .image_info(&infos);
        // SAFETY: the bindings may be updated while the set is in use, and no
        // work uses this descriptor.
        unsafe { self.device.update_descriptor_sets(&[write], &[]) };
        Ok(slot)
    }

    pub fn unbind(&self, binding: u32, slot: u32) {
        Lock::get(&self.slots)[binding as usize].give(slot);
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: everything made with the device keeps the context, so
        // nothing else is left. Null handles are ignored.
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(allocator) = Lock::get(&self.allocator).take() {
                allocator.close(&self.device);
            }
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_pool(self.pool, None);
            self.device.destroy_descriptor_set_layout(self.set_layout, None);
            self.device.destroy_device(None);
        }
    }
}
