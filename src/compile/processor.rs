//! Programs for the processor.
//!
//! Where a program may make machine code, Cranelift does ([`Way::Native`]).
//! Elsewhere the kernel is interpreted, by code that is a part of this library:
//! Cranelift does not know every processor, and some systems let no program
//! make code while it runs. Both run one subgroup at a time, and come back at
//! each barrier until every subgroup of the workgroup has come so far.

mod analysis;
mod interpret;
cfg_select! {
    all(
        any(target_arch = "x86_64", target_arch = "aarch64"),
        any(windows, all(unix, not(target_vendor = "apple")), target_os = "macos")
    ) => {
        mod native;
    }
    _ => {
        #[path = "processor/absent.rs"]
        mod native;
    }
}
mod tile;

use crate::device::BackendKind;
use crate::error::{Error, Result};
use crate::ir::{Kernel, Scalar, Target, TileShape};
use interpret::Interpreter;
use native::Native;
use std::sync::OnceLock;
use tile::ProcessorTile;

/// What a run of the code gets: a subgroup of a workgroup.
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
}

/// How a processor runs kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Way {
    /// As machine code that is made for each kernel.
    Native,
    /// Step by step, with code of the library. It needs nothing from the
    /// processor or the system, and takes several times as long.
    Interpreted,
}

impl Way {
    /// The fastest way that the processor and the system allow.
    pub fn best() -> Self {
        static BEST: OnceLock<Way> = OnceLock::new();
        *BEST.get_or_init(|| if Native::is_supported() { Self::Native } else { Self::Interpreted })
    }

    /// Lanes that a subgroup has if nobody says. The interpreter needs many, to
    /// have something to do between one step and the next.
    pub const fn usual_lanes(self) -> u32 {
        match self {
            Self::Native => 8,
            Self::Interpreted => Interpreter::LANES as u32,
        }
    }

    /// Whether the processor multiplies and adds in one instruction.
    pub fn has_fma(self) -> bool {
        match self {
            Self::Native => Native::has_fma(),
            Self::Interpreted => Interpreter::HAS_FMA,
        }
    }

    /// The matrix products that kernels can use.
    pub fn tiles(self) -> Vec<TileShape> {
        // (Compiled kernels are as fast as tiles without wide vectors.)
        if self == Self::Interpreted || ProcessorTile::has_vectors() { ProcessorTile::shapes() } else { Vec::new() }
    }

    /// The types whose values the lanes of a subgroup can put together.
    pub const fn reductions(self) -> &'static [Scalar] {
        match self {
            Self::Native => Target::WORDS,
            Self::Interpreted => Interpreter::REDUCTIONS,
        }
    }
}

enum Code {
    Native(Box<Native>),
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

    /// Compiles a kernel for subgroups of one of [`LANES`](Self::LANES).
    pub fn compile(kernel: &Kernel, lanes: u32, way: Way) -> Result<Self> {
        let failed = |message| Error::Compile { backend: BackendKind::CPU, kernel: kernel.name.clone(), message };
        if !Self::LANES.contains(&lanes) {
            return Err(failed(format!("a subgroup cannot have {lanes} lanes")));
        }
        // What the compiler does not manage, perhaps for want of memory for code,
        // is interpreted.
        let native = (way == Way::Native).then(|| Native::compile(kernel, lanes)).and_then(Result::ok);
        let (code, context_size) = match native {
            Some((code, size)) => (Code::Native(Box::new(code)), size),
            None => {
                let (code, size) = Interpreter::compile(kernel, lanes).map_err(failed)?;
                (Code::Interpreted(code), size)
            }
        };
        Ok(Self {
            code,
            context_size: (context_size as usize + Self::PADDING).next_multiple_of(64),
            shared_size: (kernel.shared_size() as usize + Self::PADDING).next_multiple_of(64),
            subgroups: kernel.workgroup.iter().product::<u32>().div_ceil(lanes),
        })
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
                        Code::Native(code) => code.run(&frame, state),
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
