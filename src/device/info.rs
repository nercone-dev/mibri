//! What a device is.

use std::fmt;
use std::hash::Hash;

/// What runs the kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BackendKind {
    /// The processor, through code generated for it.
    CPU,
    /// GPUs through Vulkan.
    Vulkan,
    /// GPUs of NVIDIA through CUDA.
    CUDA,
    /// GPUs of AMD through HIP, which is a part of ROCm.
    HIP,
    /// GPUs of Apple.
    Metal,
}

impl BackendKind {
    /// All of them, in the order that [`Device::new`](crate::Device::new) prefers.
    pub const ALL: [Self; 5] = [Self::Metal, Self::Vulkan, Self::CUDA, Self::HIP, Self::CPU];

    /// The backend with this name, in any case.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.to_string().eq_ignore_ascii_case(name))
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::CPU => "CPU",
            Self::Vulkan => "Vulkan",
            Self::CUDA => "CUDA",
            Self::HIP => "HIP",
            Self::Metal => "Metal",
        })
    }
}

/// What sort of hardware a device is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum DeviceKind {
    /// A graphics card with its own memory.
    Discrete,
    /// A GPU that shares the memory of the processor.
    Integrated,
    /// The processor itself.
    CPU,
    /// A graphics driver that runs on the processor.
    Software,
}

/// What a device is and can do.
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceInfo {
    /// What runs its kernels.
    pub backend: BackendKind,
    /// The position among the devices of the backend.
    pub index: usize,
    /// What its driver calls it.
    pub name: String,
    /// What sort of hardware it is.
    pub kind: DeviceKind,
    /// Bytes of memory the device has.
    pub memory: u64,
    /// Whether the host and the device use the same memory, so that
    /// [`Buffer::mapped`](crate::Buffer::mapped) works everywhere and copies gain nothing.
    pub unified_memory: bool,
    /// Lanes of a subgroup. On the CPU backend [`DeviceOptions`](super::DeviceOptions) decide:
    /// [`Device::info`](super::Device::info) says how many there are, and [`Device::list`](super::Device::list) how many
    /// there are with [`DeviceOptions::default`](super::DeviceOptions::default).
    pub subgroup_size: u32,
    /// Most invocations in a workgroup.
    pub max_workgroup_invocations: u32,
    /// Bytes a workgroup can share.
    pub max_shared_memory: u32,
    /// Largest allocation in bytes.
    pub max_allocation: u64,
    /// Whether kernels can compute with `f64`.
    pub float64: bool,
    /// Whether kernels can compute with `f16`. Every device can read and write
    /// it.
    pub float16: bool,
    /// Whether 64-bit atomic operations exist.
    pub atomic64: bool,
    /// Whether textures of 32-bit floats can be sampled with [`Filter::Linear`]
    /// and resolved. Where they cannot, such samples are undefined.
    ///
    /// [`Filter::Linear`]: crate::Filter::Linear
    pub float32_filter: bool,
    /// Whether a buffer can say what is drawn ([`Pass::draw_indirect`]), which
    /// takes rendering hardware.
    ///
    /// [`Pass::draw_indirect`]: crate::render::Pass::draw_indirect
    pub indirect_draws: bool,
}

/// A line of work of a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum QueueKind {
    /// Everything: compute, rendering and copies.
    General,
    /// Compute and copies, beside the general queue where the hardware can.
    Compute,
    /// Copies, beside the others where the hardware can.
    Copy,
}
