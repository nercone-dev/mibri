//! Programs for the processor.
//!
//! There are three ways to run a kernel, one for each [`Engine`]:
//!
//! - [`precompiled`]: it was written as Rust when the program was built, and the
//!   compiler of the program turned it into machine code
//!   ([`Precompiler`](crate::precompile::Precompiler)).
//! - `jit`: Cranelift makes machine code of it now. That takes the feature `jit`,
//!   a processor that Cranelift knows, and a system that lets programs make code.
//! - `interpreter`: it is gone through step by step, by code that is a part of
//!   this library.
//!
//! All of them run one subgroup at a time, and come back at each barrier until
//! every subgroup of the workgroup has come so far ([`ProcessorProgram`]). Machine
//! code goes through whole rows of workgroups at once if their invocations need
//! nothing of each other (`rows`). They
//! share what is known about the values of a kernel (`analysis`), what operations
//! mean for one lane ([`scalar`]) and the products of matrices (`tile`).

mod analysis;
mod interpreter;
mod rows;
cfg_select! {
    all(
        feature = "jit",
        any(target_arch = "x86_64", target_arch = "aarch64"),
        target_endian = "little",
        target_pointer_width = "64",
        any(
            windows,
            target_os = "macos",
            target_os = "linux",
            target_os = "android",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "illumos"
        )
    ) => {
        mod jit;
    }
    _ => {
        #[path = "processor/jit/absent.rs"]
        mod jit;
    }
}
pub mod precompiled;
pub mod scalar;
mod tile;
mod uses;

pub use precompiled::ProcessorCode;

use crate::device::BackendKind;
use crate::engine::Engine;
use crate::error::{Error, Result};
use crate::ir::{HalfCast, Kernel, Statement, Target, TextureModel};
use interpreter::Interpreter;
use jit::JITCode;
use rows::Rows;
use tile::ProcessorTile;

/// What a run of the code gets: a subgroup of a workgroup.
// (Compiled kernels of `jit` find the fields by their offsets.)
#[repr(C)]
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
    /// Workgroups along x to go through, from `group` on. More than one only if the program
    /// [joins them](ProcessorProgram::groups_at_once).
    pub groups: u32,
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
    /// Lanes that a subgroup has in machine code if nobody says: as many as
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

enum Code {
    Precompiled(ProcessorCode),
    JIT(Box<JITCode>),
    Interpreted(Interpreter),
}

/// A kernel that the processor can run.
pub struct ProcessorProgram {
    code: Code,
    context_size: usize,
    shared_size: usize,
    subgroups: u32,
    groups_at_once: u32,
    stack: usize,
}

impl ProcessorProgram {
    /// Bytes read or written beyond the end of an array by whole vectors.
    const PADDING: usize = 256;
    /// Bytes of stack that kernels take at most if they were not compiled with the program.
    const USUAL_STACK: usize = 64 << 10;
    /// Lanes that a subgroup can have.
    pub const LANES: [u32; 4] = [4, 8, 16, 32];

    /// A kernel that was compiled with the program.
    ///
    /// # Safety
    ///
    /// The code was made of this kernel, for subgroups of so many lanes, and
    /// the processor has the instructions it uses.
    pub unsafe fn precompiled(kernel: &Kernel, lanes: u32, code: ProcessorCode) -> Self {
        Self::new(kernel, lanes, Code::Precompiled(code), code.context_size())
    }

    /// Compiles a kernel now, for subgroups of one of [`LANES`](Self::LANES). An
    /// error where that is not possible ([`Processor::has_jit`]).
    pub fn jit(kernel: &Kernel, lanes: u32) -> Result<Self> {
        Self::prepared(kernel, lanes, || {
            if !JITCode::is_supported() {
                return Err("no machine code can be made for this processor or system".to_owned());
            }
            let (code, size) = JITCode::compile(kernel, lanes)?;
            Ok((Code::JIT(Box::new(code)), size))
        })
    }

    /// Prepares a kernel to be interpreted, with subgroups of one of
    /// [`LANES`](Self::LANES).
    pub fn interpreted(kernel: &Kernel, lanes: u32) -> Result<Self> {
        Self::prepared(kernel, lanes, || {
            let (code, size) = Interpreter::compile(kernel, lanes)?;
            Ok((Code::Interpreted(code), size))
        })
    }

    /// Refuses what no engine runs.
    fn check(kernel: &Kernel, lanes: u32) -> std::result::Result<(), String> {
        if !Self::LANES.contains(&lanes) {
            return Err(format!("a subgroup cannot have {lanes} lanes"));
        }
        let is_foreign =
            |s: &Statement| matches!(s, Statement::Texture(..) | Statement::StoreTexture { .. } | Statement::Discard);
        if kernel.contains(&is_foreign) {
            return Err("textures are memory for processors, and shaders are parts of kernels".to_owned());
        }
        // Offsets have 32 bits, and memory that is given for one of these has to be there.
        // (An element takes eight bytes at most, and the interpreter has the most lanes for
        // every size of subgroups.)
        let elements = kernel.locals.iter().filter_map(|local| local.length);
        let row = 8 * Self::LANES[Self::LANES.len() - 1] as u64;
        let private = elements.fold(0u64, |sum, length| sum.saturating_add(length as u64 * row));
        if private.max(kernel.shared_size()) > 1 << 30 {
            return Err("its arrays need more than 1 GiB".to_owned());
        }
        Ok(())
    }

    fn prepared(
        kernel: &Kernel,
        lanes: u32,
        make: impl FnOnce() -> std::result::Result<(Code, u32), String>,
    ) -> Result<Self> {
        let made = Self::check(kernel, lanes).and_then(|()| make());
        let (code, context_size) =
            made.map_err(|message| Error::Compile { backend: BackendKind::CPU, kernel: kernel.name.clone(), message })?;
        Ok(Self::new(kernel, lanes, code, context_size))
    }

    fn new(kernel: &Kernel, lanes: u32, code: Code, context_size: u32) -> Self {
        let stack = match code {
            Code::Precompiled(code) => code.stack(),
            Code::JIT(_) | Code::Interpreted(_) => Self::USUAL_STACK,
        };
        let joins_groups = match &code {
            Code::Precompiled(_) => Rows::are_joined(kernel),
            Code::JIT(code) => code.joins_groups(),
            Code::Interpreted(_) => false,
        };
        Self {
            code,
            stack,
            context_size: (context_size as usize + Self::PADDING).next_multiple_of(64),
            shared_size: (kernel.shared_size() as usize + Self::PADDING).next_multiple_of(64),
            subgroups: if joins_groups { 1 } else { kernel.workgroup.iter().product::<u32>().div_ceil(lanes) },
            // (All of their invocations are counted with 32 bits.)
            groups_at_once: if joins_groups { ((1 << 31) / kernel.workgroup[0].max(1)).max(1) } else { 1 },
        }
    }

    /// What runs the kernel.
    pub fn engine(&self) -> Engine {
        match self.code {
            Code::Precompiled(_) => Engine::Precompiled,
            Code::JIT(_) => Engine::JIT,
            Code::Interpreted(_) => Engine::Interpreter,
        }
    }

    pub fn context_size(&self) -> usize {
        self.context_size
    }

    pub fn shared_size(&self) -> usize {
        self.shared_size
    }

    /// Bytes of stack that [`run`](Self::run) may take.
    pub fn stack(&self) -> usize {
        self.stack
    }

    /// Workgroups along x that one [`run`](Self::run) goes through at most.
    pub fn groups_at_once(&self) -> u32 {
        self.groups_at_once
    }

    /// Subgroups that need a context of their own. Joined workgroups are gone through one
    /// subgroup after the other, in the same context.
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

    /// Runs one workgroup, or as many as `frame` says if they are joined. `false` if its subgroups came to different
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
                        Code::Precompiled(code) => code.run(&frame, state),
                        Code::JIT(code) => code.run(&frame, state),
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
