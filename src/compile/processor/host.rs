//! Which processor kernels are for: this machine's, or those that a program is built for.

use super::interpreter::Interpreter;
use super::jit::JITCode;
use super::tiles::ProcessorTile;
use crate::device::BackendKind;
use crate::ir::{HalfCast, Target, TextureModel};

/// Instructions that a kernel uses beyond those the program is built for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Instructions {
    /// None.
    Usual,
    /// Vectors of 256 bits on x86-64, with fused products and halves: every such
    /// processor since 2013 to 2017 has them.
    AVX2,
}

impl Instructions {
    /// Their names in `#[target_feature(enable = ...)]`.
    pub const fn names(self) -> &'static str {
        match self {
            Self::Usual => "",
            Self::AVX2 => "avx2,fma,f16c",
        }
    }
}

/// What kernels have to know about the processor they are built for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Processor {
    pub instructions: Instructions,
    /// Whether it multiplies and adds in one instruction.
    pub fma: bool,
    /// Whether it has vectors that matrix tiles are worth using for.
    pub tiles: bool,
    /// Whether the system has Apple's library for matrices.
    pub apple: bool,
    /// Whether it has atomic operations of 64 bits.
    pub atomic64: bool,
}

impl Processor {
    /// Lanes that a subgroup has in machine code if nobody says: as many as
    /// fill one or two registers.
    pub const LANES: u32 = 8;

    /// Architectures that always multiply and add in one instruction, by Rust's names.
    const FUSING: [&'static str; 6] = ["aarch64", "arm64ec", "loongarch64", "powerpc", "powerpc64", "s390x"];

    /// Whether the program itself was built for processors that multiply and add in one
    /// instruction.
    pub const FUSES_USUALLY: bool = Interpreter::HAS_FMA;

    /// The processor of this machine.
    pub fn of_host() -> Self {
        #[cfg(target_arch = "x86_64")]
        if ProcessorTile::has_vectors() {
            return Self::with_avx2(cfg!(target_vendor = "apple"));
        }
        Self {
            instructions: Instructions::Usual,
            fma: Self::FUSES_USUALLY,
            tiles: cfg!(target_arch = "aarch64"),
            apple: cfg!(target_vendor = "apple"),
            atomic64: cfg!(target_has_atomic = "64"),
        }
    }

    /// An x86-64 processor with [`Instructions::AVX2`].
    pub const fn with_avx2(apple: bool) -> Self {
        Self { instructions: Instructions::AVX2, fma: true, tiles: true, apple, atomic64: true }
    }

    /// The processors that programs for a target of Rust may run on, by what
    /// Cargo tells build scripts about it: `CARGO_CFG_TARGET_ARCH`,
    /// `CARGO_CFG_TARGET_VENDOR`, `CARGO_CFG_TARGET_FEATURE` and
    /// `CARGO_CFG_TARGET_HAS_ATOMIC`.
    pub fn of_target(arch: &str, vendor: &str, features: &str, atomics: &str) -> Vec<Self> {
        let has = |list: &str, name: &str| list.split(',').any(|item| item == name);
        let apple = vendor == "apple";
        let is_riscv = arch.starts_with("riscv");
        let usual = Self {
            instructions: Instructions::Usual,
            fma: has(features, "fma") || Self::FUSING.contains(&arch) || (is_riscv && has(features, "f")),
            tiles: arch == "aarch64",
            apple,
            atomic64: has(atomics, "64"),
        };
        if arch == "x86_64" { vec![Self::with_avx2(apple), usual] } else { vec![usual] }
    }

    /// Whether kernels can be compiled for this machine while the program runs.
    pub fn has_jit() -> bool {
        JITCode::is_supported()
    }

    /// What kernels are built for that become machine code, by either engine.
    pub fn target(self, lanes: u32, checked: bool) -> Target {
        Target {
            backend: BackendKind::CPU,
            checked,
            subgroup_size: lanes,
            textures: TextureModel::Memory,
            own_math: true,
            fma: self.fma,
            exact_fma: self.fma,
            reductions: Target::WORDS,
            float_atomics: false,
            shared_float_atomics: true,
            shared_words: &[],
            halves: HalfCast::Stepwise,
            long_loops: true,
            // (Compiled kernels are as fast as tiles without wide vectors.)
            tiles: if self.tiles { ProcessorTile::shapes(self.apple) } else { Vec::new() },
            tile_alignment: 1,
            max_groups: [u32::MAX; 3],
            max_invocations: None,
            deepest: Target::DEEPEST,
        }
    }

    /// What kernels are built for that are interpreted on this machine.
    pub fn interpreted_target(lanes: u32, checked: bool) -> Target {
        Target {
            // (A step of the interpreter is best spent on all of a function.)
            own_math: false,
            fma: Interpreter::HAS_FMA,
            exact_fma: true,
            reductions: Interpreter::REDUCTIONS,
            long_loops: false,
            tiles: ProcessorTile::shapes(cfg!(target_vendor = "apple")),
            ..Self::of_host().target(lanes, checked)
        }
    }

    /// Lanes that a subgroup has if everything is interpreted. The interpreter needs
    /// many, to have something to do between one step and the next.
    pub const fn interpreted_lanes() -> u32 {
        Interpreter::LANES as u32
    }
}
