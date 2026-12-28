//! What decides how kernels are built for a device.

use super::Format;
use crate::compile::processor::{Processor, ProcessorProgram};
use crate::compile::ptx::PTXWriter;
use crate::device::{BackendKind, DeviceInfo, DeviceKind};
use crate::error::{Error, Result};
use crate::ir::{HalfCast, Scalar, Target, TextureModel, TileShape};

/// Everything about a device that decides what kernels become on it.
///
/// [`Device::profile`](crate::Device::profile) gives the one of a device, which
/// can be printed. The functions here give those of well-known devices, for
/// machines that have none.
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    /// What kernels and algorithms ask the device for. Of the limits only the
    /// size of workgroups and of shared memory matter.
    pub info: DeviceInfo,
    /// What kernels are built for.
    pub target: Target,
    /// What the device takes kernels as.
    pub format: Format,
}

impl Profile {
    fn info(backend: BackendKind, name: String, subgroup_size: u32) -> DeviceInfo {
        DeviceInfo {
            backend,
            index: 0,
            name,
            kind: DeviceKind::Discrete,
            memory: 8 << 30,
            unified_memory: false,
            subgroup_size,
            max_workgroup_invocations: 1024,
            max_shared_memory: 1 << 16,
            max_allocation: 8 << 30,
            float64: true,
            float16: true,
            atomic64: true,
            float32_filter: true,
            indirect_draws: false,
        }
    }

    /// Kernels that are compiled for a processor. Subgroups have
    /// [`Processor::LANES`], unless [`DeviceOptions::cpu_subgroup_size`] says
    /// otherwise when the program runs: then it has to be the same number here.
    ///
    /// [`DeviceOptions::cpu_subgroup_size`]: crate::DeviceOptions::cpu_subgroup_size
    pub fn processor(processor: Processor, lanes: u32) -> Result<Self> {
        if !ProcessorProgram::LANES.contains(&lanes) {
            let known = ProcessorProgram::LANES;
            return Err(Error::Invalid(format!("subgroups on the CPU have one of {known:?} lanes, not {lanes}")));
        }
        let mut info = Self::info(BackendKind::CPU, format!("{:?}", processor.instructions), lanes);
        info.kind = DeviceKind::CPU;
        info.unified_memory = true;
        info.max_shared_memory = 1 << 20;
        info.atomic64 = processor.atomic64;
        Ok(Self {
            info,
            target: processor.target(lanes, true),
            format: Format::Processor { instructions: processor.instructions, lanes },
        })
    }

    /// Apple's GPUs. Those from the M5 and A19 on have `matrix_units`, which
    /// programs for macOS can use.
    pub fn metal(matrix_units: bool) -> Self {
        let mut info = Self::info(BackendKind::Metal, "Apple".to_owned(), Self::METAL_LANES);
        info.kind = DeviceKind::Integrated;
        info.unified_memory = true;
        info.max_shared_memory = 1 << 15;
        info.float64 = false;
        info.atomic64 = false;
        info.indirect_draws = true;
        let target = Target {
            backend: BackendKind::Metal,
            checked: true,
            subgroup_size: Self::METAL_LANES,
            textures: TextureModel::Hardware,
            own_math: false,
            fma: true,
            exact_fma: true,
            reductions: Target::UP_TO_WORDS,
            float_atomics: true,
            shared_float_atomics: false,
            shared_words: &[],
            halves: HalfCast::Stepwise,
            long_loops: false,
            tiles: Self::metal_tiles(matrix_units),
            tile_alignment: 1,
            max_groups: [u32::MAX; 3],
            max_invocations: None,
            deepest: Target::DEEPEST,
        };
        Self { info, target, format: Format::Metal }
    }

    pub(crate) const METAL_LANES: u32 = 32;

    /// Every GPU multiplies SIMD-group matrices. Those from the M5 and A19 on
    /// have matrix units, which are many times as fast.
    fn metal_tiles(matrix_units: bool) -> Vec<TileShape> {
        let floats = [(Scalar::F32, Scalar::F32), (Scalar::F16, Scalar::F32), (Scalar::F16, Scalar::F16)];
        let integers = [(Scalar::I8, Scalar::I32), (Scalar::U8, Scalar::U32)];
        let shapes = |[rows, inner, columns]: [u32; 3], scalars: &[(Scalar, Scalar)]| -> Vec<TileShape> {
            let shape = |(a, accumulator)| TileShape { rows, inner, columns, a, b: a, accumulator };
            scalars.iter().copied().map(shape).collect()
        };
        let mut tiles = shapes([8; 3], &floats);
        if matrix_units {
            // Sums of `f32` from factors of `f32` in larger tiles take more
            // registers than there are.
            tiles.extend(shapes([16, 32, 32], &floats[..1]));
            tiles.extend(shapes([32; 3], &floats[1..]));
            tiles.extend(shapes([32; 3], &integers));
            // Metal also allows 16 x 32 x 16. An M5 gave wrong sums of `i8` with
            // it, and is faster with SIMD-group matrices for others.
        }
        tiles
    }

    /// Architectures that version 7.0 of PTX knows. Code for one of them runs
    /// on all later ones. On older ones lanes can only move values between
    /// them while the whole warp is in step, which no kernel can be sure of.
    pub const CUDA_ARCHITECTURES: [u32; 4] = [70, 72, 75, 80];

    /// NVIDIA's GPUs of a compute capability such as 86 for 8.6. Those with
    /// one of 8.0 or more share one profile.
    pub fn cuda(capability: u32) -> Result<Self> {
        let known = Self::CUDA_ARCHITECTURES;
        let architecture = known.into_iter().rfind(|known| *known <= capability).ok_or_else(|| {
            let (major, minor) = (capability / 10, capability % 10);
            Error::Unavailable(format!("GPUs of compute capability {major}.{minor} are too old"))
        })?;
        let mut info = Self::info(BackendKind::CUDA, format!("sm_{architecture}"), PTXWriter::LANES);
        info.max_shared_memory = 48 << 10;
        let target = Target {
            backend: BackendKind::CUDA,
            checked: true,
            subgroup_size: PTXWriter::LANES,
            textures: TextureModel::Memory,
            own_math: true,
            fma: true,
            exact_fma: true,
            reductions: &[],
            float_atomics: true,
            shared_float_atomics: true,
            shared_words: &[],
            halves: HalfCast::Stepwise,
            long_loops: false,
            tiles: PTXWriter::tiles(architecture),
            // Neighbours are read a word at a time.
            tile_alignment: 4,
            max_groups: [i32::MAX as u32; 3],
            max_invocations: None,
            deepest: Target::DEEPEST,
        };
        Ok(Self { info, target, format: Format::PTX { architecture } })
    }

    /// The generation of GPUs an architecture belongs to, such as 12 for
    /// `gfx1200`. The last two digits are the version within it.
    fn hip_generation(architecture: &str) -> Option<u32> {
        let digits = architecture.strip_prefix("gfx")?.split(':').next()?;
        digits.get(..digits.len().checked_sub(2)?)?.parse().ok()
    }

    /// AMD's GPUs of an architecture such as `gfx1200`.
    pub fn hip(architecture: &str) -> Result<Self> {
        let lanes = match Self::hip_generation(architecture) {
            Some(9) => 64,
            Some(10..=12) => 32,
            _ => return Err(Error::Unavailable(format!("GPUs of the kind {architecture} are not supported"))),
        };
        let mut tiles = Vec::new();
        // Later versions of the generation have other matrix units.
        if ["gfx1200", "gfx1201"].contains(&architecture.split(':').next().unwrap_or_default()) {
            for (a, accumulator) in [(Scalar::F16, Scalar::F32), (Scalar::I8, Scalar::I32)] {
                tiles.push(TileShape { rows: 16, inner: 16, columns: 16, a, b: a, accumulator });
            }
        }
        let target = Target {
            backend: BackendKind::HIP,
            checked: true,
            subgroup_size: lanes,
            textures: TextureModel::Memory,
            own_math: false,
            fma: true,
            exact_fma: true,
            reductions: &[],
            float_atomics: true,
            shared_float_atomics: true,
            shared_words: &[],
            halves: HalfCast::Direct,
            long_loops: false,
            tiles,
            tile_alignment: 1,
            // (As ROCm says. That there is a limit changes kernels, its size does not.)
            max_groups: [i32::MAX as u32, 1 << 16, 1 << 16],
            // The driver multiplies with 32 bits, and starts what is left.
            max_invocations: Some(u32::MAX),
            deepest: Target::DEEPEST,
        };
        Ok(Self {
            info: Self::info(BackendKind::HIP, architecture.to_owned(), lanes),
            target,
            format: Format::HIP { architecture: architecture.to_owned(), lanes },
        })
    }
}
