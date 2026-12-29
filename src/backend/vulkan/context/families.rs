//! The queues of a device, and which of them do which work.

use crate::device::QueueKind;
use ash::vk;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Queues that can do the same.
struct Family {
    /// Its number for the driver.
    index: u32,
    /// How many queues Mibri uses.
    count: u32,
    /// Empty until the device is open.
    queues: Vec<Arc<Mutex<vk::Queue>>>,
    /// Programs that ask for queues get them in turn.
    next: AtomicUsize,
    copies_texels: bool,
}

/// The families that a device is used through. Kinds of work may share one.
pub struct Families {
    families: Vec<Family>,
    /// The numbers of the families, for what all of them use.
    indices: Vec<u32>,
    /// Places in `families`.
    general: usize,
    compute: usize,
    copy: usize,
}

impl Families {
    /// One for each queue of a family that is used at the same time as others.
    const PRIORITIES: &[f32] = &[1.0; 4];

    /// Finds queues for each kind: beside each other if there are any.
    pub(super) fn choose(properties: &[vk::QueueFamilyProperties]) -> Option<Self> {
        use vk::QueueFlags as Flags;
        const TEXEL: vk::Extent3D = vk::Extent3D { width: 1, height: 1, depth: 1 };
        let find = |has: Flags, lacks: Flags| {
            let fits = |f: &vk::QueueFamilyProperties| f.queue_flags.contains(has) && !f.queue_flags.intersects(lacks);
            properties.iter().position(|f| f.queue_count > 0 && fits(f))
        };
        let general = find(Flags::GRAPHICS | Flags::COMPUTE, Flags::empty())?;
        let compute = find(Flags::COMPUTE, Flags::GRAPHICS).unwrap_or(general);
        let unfit = Flags::GRAPHICS | Flags::COMPUTE | Flags::VIDEO_DECODE_KHR | Flags::VIDEO_ENCODE_KHR;
        let copy = find(Flags::TRANSFER, unfit).unwrap_or(compute);
        let mut indices: Vec<u32> = Vec::new();
        let [general, compute, copy] = [general, compute, copy].map(|family| {
            let index = family as u32;
            indices.iter().position(|known| *known == index).unwrap_or_else(|| {
                indices.push(index);
                indices.len() - 1
            })
        });
        let families = indices.iter().map(|index| {
            let family = &properties[*index as usize];
            Family {
                index: *index,
                count: family.queue_count.min(Self::PRIORITIES.len() as u32),
                queues: Vec::new(),
                next: AtomicUsize::new(0),
                copies_texels: family.min_image_transfer_granularity == TEXEL,
            }
        });
        Some(Self { families: families.collect(), indices, general, compute, copy })
    }

    /// What the device has to be opened with.
    pub(super) fn create_infos(&self) -> Vec<vk::DeviceQueueCreateInfo<'static>> {
        let infos = self.families.iter().map(|family| {
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family.index)
                .queue_priorities(&Self::PRIORITIES[..family.count as usize])
        });
        infos.collect()
    }

    /// Gets the queues of the open device.
    ///
    /// # Safety
    ///
    /// The device was opened with [`create_infos`](Self::create_infos).
    pub(super) unsafe fn fill(&mut self, device: &ash::Device) {
        for family in &mut self.families {
            // SAFETY: the device was opened with as many queues.
            let queue = |i| unsafe { device.get_device_queue(family.index, i) };
            family.queues = (0..family.count).map(|i| Arc::new(Mutex::new(queue(i)))).collect();
        }
    }

    fn family(&self, kind: QueueKind) -> &Family {
        &self.families[match kind {
            QueueKind::General => self.general,
            QueueKind::Compute => self.compute,
            QueueKind::Copy => self.copy,
        }]
    }

    /// The number of the family whose queues do work of a kind.
    pub fn index(&self, kind: QueueKind) -> u32 {
        self.family(kind).index
    }

    /// A queue for work of a kind.
    pub fn queue(&self, kind: QueueKind) -> Arc<Mutex<vk::Queue>> {
        let family = self.family(kind);
        let next = family.next.fetch_add(1, Ordering::Relaxed);
        family.queues[next % family.queues.len()].clone()
    }

    /// Whether work of the general kind is all that queues of a family do.
    pub fn is_general(&self, family: u32) -> bool {
        self.index(QueueKind::General) == family
    }

    /// Whether queues of a family run kernels.
    pub fn computes(&self, family: u32) -> bool {
        self.is_general(family) || self.index(QueueKind::Compute) == family
    }

    /// Whether queues of a family copy any part of a texture.
    pub fn copies_texels(&self, family: u32) -> bool {
        self.families.iter().any(|f| f.index == family && f.copies_texels)
    }

    /// How buffers and images are shared, so that queues of every kind can use them.
    pub fn sharing(&self) -> (vk::SharingMode, &[u32]) {
        if self.indices.len() > 1 {
            (vk::SharingMode::CONCURRENT, &self.indices)
        } else {
            (vk::SharingMode::EXCLUSIVE, &[])
        }
    }
}
