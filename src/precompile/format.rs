//! What devices take kernels as.

use crate::compile::c::{CWriter, Dialect};
use crate::compile::processor::Instructions;
use crate::compile::processor::precompiled::{RustSource, RustWriter};
use crate::compile::ptx::PTXWriter;
use crate::compile::spirv::{SPIRVOptions, SPIRVWriter};
use crate::device::BackendKind;
use crate::ir::{BinaryOp, Kernel, Op};

/// What a device takes kernels as. Two devices with equal formats run the same
/// code.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    /// Machine code of a processor, which the compiler of the program makes.
    Processor {
        /// What the processor has to have.
        instructions: Instructions,
        /// Lanes of a subgroup.
        lanes: u32,
    },
    /// A library, or source in the Metal Shading Language.
    Metal,
    /// A module for Vulkan.
    SPIRV(SPIRVOptions),
    /// NVIDIA's assembly language, for a compute capability such as 80 for 8.0
    /// and all later ones.
    PTX {
        /// The compute capability.
        architecture: u32,
    },
    /// Machine code for an architecture of AMD such as `gfx1200`.
    HIP {
        /// The name that ROCm gives it.
        architecture: String,
        /// Lanes of a subgroup.
        lanes: u32,
    },
}

impl Format {
    /// The backend whose devices take it.
    pub const fn backend(&self) -> BackendKind {
        match self {
            Self::Processor { .. } => BackendKind::CPU,
            Self::Metal => BackendKind::Metal,
            Self::SPIRV(_) => BackendKind::Vulkan,
            Self::PTX { .. } => BackendKind::CUDA,
            Self::HIP { .. } => BackendKind::HIP,
        }
    }

    /// A format whose code this device runs as well: that of an architecture of AMD
    /// which leaves open how memory is set up (`gfx90a` for `gfx90a:xnack-`).
    pub fn general(&self) -> Option<Self> {
        let Self::HIP { architecture, lanes } = self else { return None };
        let (name, _) = architecture.split_once(':')?;
        Some(Self::HIP { architecture: name.to_owned(), lanes: *lanes })
    }

    /// What Mibri writes for the kernel. The driver compiles it, or for `HIP`
    /// the compiler that comes with it.
    pub fn write(&self, kernel: &Kernel) -> Result<Vec<u8>, String> {
        // The builder puts others in their place (`Target::own_math`, `Target::reductions`).
        let is_missing = |op: &Op| match (self, op) {
            (Self::PTX { .. } | Self::SPIRV(_), Op::Binary(BinaryOp::Atan2, ..)) => true,
            (Self::PTX { .. } | Self::SPIRV(_), Op::Binary(BinaryOp::Rem, a, _)) => kernel.scalar(*a).is_float(),
            (Self::PTX { .. } | Self::SPIRV(_), Op::Unary(op, _)) => op.is_transcendental(),
            (Self::HIP { .. }, Op::Subgroup(..)) => true,
            _ => false,
        };
        if kernel.uses(&is_missing) {
            return Err(format!("{} has no instruction for an operation of the kernel", self.backend()));
        }
        Ok(match self {
            Self::Processor { .. } => self.rust("kernel", kernel)?.text.into_bytes(),
            Self::Metal => {
                let mut source = CWriter::prelude(Dialect::Metal).to_owned() + &CWriter::write(Dialect::Metal, kernel);
                if CWriter::has_tensors(kernel) {
                    source.insert_str(0, CWriter::tensor_prelude());
                }
                source.into_bytes()
            }
            Self::SPIRV(options) => {
                SPIRVWriter::write(kernel, options).into_iter().flat_map(u32::to_le_bytes).collect()
            }
            Self::PTX { architecture } => {
                if kernel.argument_size > PTXWriter::MOST_ARGUMENTS {
                    let (size, most) = (kernel.argument_size, PTXWriter::MOST_ARGUMENTS);
                    return Err(format!("arguments of {size} bytes; CUDA allows {most}"));
                }
                let mut bytes = PTXWriter::write(kernel, *architecture).into_bytes();
                // The driver tells text from binaries by itself and reads up to here.
                bytes.push(0);
                bytes
            }
            Self::HIP { .. } => {
                (CWriter::prelude(Dialect::HIP).to_owned() + &CWriter::write(Dialect::HIP, kernel)).into_bytes()
            }
        })
    }

    /// The function for a processor.
    pub fn rust(&self, name: &str, kernel: &Kernel) -> Result<RustSource, String> {
        match self {
            Self::Processor { instructions, lanes } => RustWriter::write(kernel, *lanes, name, instructions.names()),
            _ => Err("only processors run what the compiler of the program makes".to_owned()),
        }
    }

    /// What HIPRTC has to be told, for `HIP`.
    pub fn options(&self) -> Vec<String> {
        let Self::HIP { architecture, lanes } = self else { return Vec::new() };
        vec![
            format!("--offload-arch={architecture}"),
            "-std=c++20".to_owned(),
            "-O3".to_owned(),
            // Kernels say themselves what may be contracted.
            "-ffp-contract=off".to_owned(),
            // Buffers can be seen as elements of several types.
            "-fno-strict-aliasing".to_owned(),
            // Casts of floats to integers have a result for every number.
            "-fno-strict-float-cast-overflow".to_owned(),
            // C++ lets compilers believe that loops end. This one would take
            // `while i >= x.len() {}` for a proof that `i` is inside of `x`,
            // and leave out the check that comes after it.
            "-fno-finite-loops".to_owned(),
            format!("-DMIBRI_LANES={lanes}"),
        ]
    }
}
