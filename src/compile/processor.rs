//! Programs for the processor.
//!
//! A kernel is best compiled together with the program: [`source`] writes it as
//! Rust, which the compiler of the program turns into machine code
//! ([`Precompiler`](crate::precompile::Precompiler)). What was not known then is
//! interpreted, by code that is a part of this library. So no program has to
//! make code while it runs, which some systems let nobody do. Both ways run one
//! subgroup at a time, and come back at each barrier until every subgroup of
//! the workgroup has come so far.

mod analysis;
mod interpret;
pub mod lanes;
pub mod scalar;
pub mod source;
mod tile;
pub mod vectors;

use crate::device::BackendKind;
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target, TextureModel};
use interpret::Interpreter;
use std::fmt;
use tile::ProcessorTile;

/// What a run of the code gets: a subgroup of a workgroup.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    /// The argument block.
    pub arguments: *const u8,
    /// [`ProcessorProgram::shared_size`] bytes, aligned to 64.
    pub shared: *mut u8,
    /// [`ProcessorProgram::context_size`] bytes, aligned to 64, for this
    /// subgroup alone. They keep its state between runs.
    pub context: *mut u8,
    pub group: [u32; 3],
    pub count: [u32; 3],
    pub subgroup: u32,
}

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
    /// Lanes that a subgroup of a compiled kernel has if nobody says: as many as
    /// fill one or two registers.
    pub const LANES: u32 = 8;

    /// Architectures that always multiply and add in one instruction.
    const FUSING: [&'static str; 6] = ["aarch64", "arm64ec", "loongarch64", "powerpc", "powerpc64", "s390x"];

    /// Whether the program itself was built for processors that do.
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

    /// What kernels are built for that are compiled for this processor.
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
            long_loops: true,
            // (Compiled kernels are as fast as tiles without wide vectors.)
            tiles: if self.tiles { ProcessorTile::shapes(self.apple) } else { Vec::new() },
            tile_alignment: 1,
            max_groups: [u32::MAX; 3],
            max_invocations: None,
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

    /// Lanes that a subgroup has if nothing is compiled. The interpreter needs
    /// many, to have something to do between one step and the next.
    pub const fn interpreted_lanes() -> u32 {
        Interpreter::LANES as u32
    }
}

/// A function that runs a subgroup of a kernel from a state on, 0 at first, and
/// gives the state at the next barrier, or 0 at the end.
#[derive(Clone, Copy)]
pub struct ProcessorCode {
    run: unsafe fn(&Frame, u32) -> u32,
    context_size: u32,
}

impl ProcessorCode {
    /// # Safety
    ///
    /// The function is what [`source::RustWriter`] wrote for the kernel that it
    /// is used for, and `context_size` what it told.
    pub const unsafe fn new(run: unsafe fn(&Frame, u32) -> u32, context_size: u32) -> Self {
        Self { run, context_size }
    }
}

impl fmt::Debug for ProcessorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProcessorCode").field("context_size", &self.context_size).finish_non_exhaustive()
    }
}

enum Code {
    Compiled(ProcessorCode),
    Interpreted(Interpreter),
}

/// A kernel that the processor can run.
pub struct ProcessorProgram {
    code: Code,
    context_size: usize,
    shared_size: usize,
    subgroups: u32,
}

impl ProcessorProgram {
    /// Bytes read or written beyond the end of an array by whole vectors.
    const PADDING: usize = 256;
    /// Lanes that a subgroup can have.
    pub const LANES: [u32; 4] = [4, 8, 16, 32];

    /// A kernel that was compiled with the program.
    ///
    /// # Safety
    ///
    /// The code was made of this kernel, for subgroups of so many lanes, and
    /// the processor has the instructions it uses.
    pub unsafe fn compiled(kernel: &Kernel, lanes: u32, code: ProcessorCode) -> Self {
        Self::new(kernel, lanes, Code::Compiled(code), code.context_size)
    }

    /// Prepares a kernel to be interpreted, with subgroups of one of
    /// [`LANES`](Self::LANES).
    pub fn interpreted(kernel: &Kernel, lanes: u32) -> Result<Self> {
        let failed = |message| Error::Compile { backend: BackendKind::CPU, kernel: kernel.name.clone(), message };
        if !Self::LANES.contains(&lanes) {
            return Err(failed(format!("a subgroup cannot have {lanes} lanes")));
        }
        let (code, context_size) = Interpreter::compile(kernel, lanes).map_err(failed)?;
        Ok(Self::new(kernel, lanes, Code::Interpreted(code), context_size))
    }

    fn new(kernel: &Kernel, lanes: u32, code: Code, context_size: u32) -> Self {
        Self {
            code,
            context_size: (context_size as usize + Self::PADDING).next_multiple_of(64),
            shared_size: (kernel.shared_size() as usize + Self::PADDING).next_multiple_of(64),
            subgroups: kernel.workgroup.iter().product::<u32>().div_ceil(lanes),
        }
    }

    pub fn context_size(&self) -> usize {
        self.context_size
    }

    pub fn shared_size(&self) -> usize {
        self.shared_size
    }

    /// Subgroups in a workgroup.
    pub fn subgroups(&self) -> u32 {
        self.subgroups
    }

    /// Prepares memory for workgroups that [`run`](Self::run) one after the other,
    /// with the same arguments.
    ///
    /// # Safety
    ///
    /// `frame` has an argument block for this kernel whose buffers are alive,
    /// and memory of the sizes above, all of which was written to once:
    /// `context` of that size for each subgroup.
    // (Not a part of the loop that runs workgroups: that made running sums a
    // quarter slower on x86-64, as if by the places of what is on the stack.)
    #[inline(never)]
    pub unsafe fn prepare(&self, mut frame: Frame) {
        let Code::Interpreted(code) = &self.code else { return };
        let contexts = frame.context;
        for subgroup in 0..self.subgroups {
            frame.subgroup = subgroup;
            // SAFETY: the caller gives a context for each subgroup, and vouches
            // for the rest.
            unsafe {
                frame.context = contexts.add(subgroup as usize * self.context_size);
                code.prepare(&frame);
            }
        }
    }

    /// Runs one workgroup. `false` if its subgroups came to different
    /// barriers, or some to none: then the rest of the kernel did not run.
    ///
    /// # Safety
    ///
    /// The memory and the arguments of `frame` were given to
    /// [`prepare`](Self::prepare), and only used for this since then. The buffers
    /// are still alive.
    #[must_use]
    pub unsafe fn run(&self, mut frame: Frame) -> bool {
        let contexts = frame.context;
        let mut state = 0;
        loop {
            let mut next = None;
            for subgroup in 0..self.subgroups {
                frame.subgroup = subgroup;
                // SAFETY: the caller gives a context for each subgroup.
                frame.context = unsafe { contexts.add(subgroup as usize * self.context_size) };
                // SAFETY: passed on to the caller. The state is 0 or what the
                // code gave for this workgroup.
                let stop = unsafe {
                    match &self.code {
                        Code::Compiled(code) => (code.run)(&frame, state),
                        Code::Interpreted(code) => code.run(&frame, state),
                    }
                };
                if *next.get_or_insert(stop) != stop {
                    return false;
                }
            }
            match next {
                Some(stop) if stop != 0 => state = stop,
                _ => return true,
            }
        }
    }
}
