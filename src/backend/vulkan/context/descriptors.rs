//! The descriptor set, in which kernels find textures and samplers by their number.
//!
//! There is one for the life of the device. It changes while work runs that uses others of its descriptors.

use super::Context;
use crate::backend::Slots;
use crate::compile::spirv::SPIRVWriter;
use crate::error::{Error, Result};
use crate::system::Lock;
use ash::vk;
use std::sync::Mutex;

/// The descriptors of all textures and samplers.
pub struct Descriptors {
    pub set: vk::DescriptorSet,
    pub(super) layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    /// What is free of each binding.
    slots: Mutex<[Slots; 3]>,
}

impl Descriptors {
    /// The bindings, whose numbers are their places here.
    const BINDINGS: [(u32, vk::DescriptorType); 3] = [
        (SPIRVWriter::TEXTURES, vk::DescriptorType::SAMPLED_IMAGE),
        (SPIRVWriter::SAMPLERS, vk::DescriptorType::SAMPLER),
        (SPIRVWriter::STORAGE, vk::DescriptorType::STORAGE_IMAGE),
    ];

    const FLAGS: [vk::DescriptorBindingFlags; 3] = [vk::DescriptorBindingFlags::from_raw(
        vk::DescriptorBindingFlags::PARTIALLY_BOUND.as_raw()
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND.as_raw()
            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING.as_raw(),
    ); 3];

    /// Without a set yet.
    pub(super) fn empty() -> Self {
        Self {
            set: vk::DescriptorSet::null(),
            layout: vk::DescriptorSetLayout::null(),
            pool: vk::DescriptorPool::null(),
            slots: Mutex::new([0; 3].map(Slots::new)),
        }
    }

    /// Makes the set, with up to `wanted` descriptors for each binding. What was made before an error is
    /// destroyed by [`destroy`](Self::destroy).
    ///
    /// # Safety
    ///
    /// To be called once.
    pub(super) unsafe fn fill(&mut self, device: &ash::Device, wanted: [u32; 3]) -> Result<()> {
        let counts = Self::supported(device, wanted);
        self.slots = Mutex::new(counts.map(Slots::new));
        let (bindings, mut flags) = (Self::bindings(counts), Self::flags());
        let sizes: [_; 3] =
            std::array::from_fn(|i| vk::DescriptorPoolSize { ty: Self::BINDINGS[i].1, descriptor_count: counts[i] });
        // SAFETY: the pointers in the structures live until after each call.
        unsafe {
            let info = Self::layout_info(&bindings, &mut flags);
            self.layout = device.create_descriptor_set_layout(&info, None).map_err(Context::error)?;
            let info = vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                .max_sets(1)
                .pool_sizes(&sizes);
            self.pool = device.create_descriptor_pool(&info, None).map_err(Context::error)?;
            let layouts = [self.layout];
            let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&layouts);
            let sets = device.allocate_descriptor_sets(&info).map_err(Context::error)?;
            self.set = sets.first().copied().ok_or_else(|| Context::failed("no descriptor set"))?;
        }
        Ok(())
    }

    /// # Safety
    ///
    /// Nothing uses the set any more.
    pub(super) unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: passed on to the caller. Null handles are ignored.
        unsafe {
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_descriptor_set_layout(self.layout, None);
        }
    }

    /// As many descriptors as one set can have on this device, up to `counts`.
    fn supported(device: &ash::Device, mut counts: [u32; 3]) -> [u32; 3] {
        loop {
            let (bindings, mut flags) = (Self::bindings(counts), Self::flags());
            let info = Self::layout_info(&bindings, &mut flags);
            let mut support = vk::DescriptorSetLayoutSupport::default();
            // SAFETY: the structures live until after the call.
            unsafe { device.get_descriptor_set_layout_support(&info, &mut support) };
            if support.supported == vk::TRUE || counts.iter().all(|count| *count <= 1) {
                return counts;
            }
            counts = counts.map(|count| (count / 2).max(1));
        }
    }

    fn bindings(counts: [u32; 3]) -> [vk::DescriptorSetLayoutBinding<'static>; 3] {
        std::array::from_fn(|i| {
            let (binding, ty) = Self::BINDINGS[i];
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(ty)
                .descriptor_count(counts[i])
                .stage_flags(Context::STAGES)
        })
    }

    fn flags() -> vk::DescriptorSetLayoutBindingFlagsCreateInfo<'static> {
        vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&Self::FLAGS)
    }

    fn layout_info<'a>(
        bindings: &'a [vk::DescriptorSetLayoutBinding<'a>],
        flags: &'a mut vk::DescriptorSetLayoutBindingFlagsCreateInfo<'_>,
    ) -> vk::DescriptorSetLayoutCreateInfo<'a> {
        vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(bindings)
            .push_next(flags)
    }

    /// Puts an image or a sampler into the set and gives its number there.
    pub(super) fn bind(&self, device: &ash::Device, binding: u32, info: vk::DescriptorImageInfo) -> Result<u32> {
        let mut slots = Lock::get(&self.slots);
        // (Finished work may still hold some, which the frontend lets go of.)
        let slot = slots[binding as usize].take().ok_or(Error::OutOfMemory { bytes: 0 })?;
        let infos = [info];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(binding)
            .dst_array_element(slot)
            .descriptor_type(Self::BINDINGS[binding as usize].1)
            .image_info(&infos);
        // SAFETY: the bindings may be updated while the set is in use, and no
        // work uses this descriptor.
        unsafe { device.update_descriptor_sets(&[write], &[]) };
        Ok(slot)
    }

    /// Takes back a number that [`bind`](Self::bind) gave.
    pub fn unbind(&self, binding: u32, slot: u32) {
        Lock::get(&self.slots)[binding as usize].give(slot);
    }
}
