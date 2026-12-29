//! Kernels that the processor can run, by whatever engine, and the loop over their subgroups.

use super::ProcessorCode;
use super::interpreter::Interpreter;
use super::jit::JITCode;
use super::machine::MachineKernel;
use super::tallies::Tally;
use crate::device::{BackendKind, Engine};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Parameter, Stage, Statement};
use std::ops::Range;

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
    /// Workgroups along x to go through, from `group` on, at most
    /// [`ProcessorProgram::groups_at_once`].
    pub groups: u32,
}

impl Frame {
    /// The first of its workgroups, as many as are a multiple of `lanes`, and those that are left.
    #[inline(always)]
    pub fn divided(&self, lanes: u32) -> [Self; 2] {
        let groups = self.groups / lanes * lanes;
        let [x, y, z] = self.group;
        let rest = Self { group: [x.wrapping_add(groups), y, z], groups: self.groups - groups, ..*self };
        [Self { groups, ..*self }, rest]
    }
}

enum Code {
    Precompiled(ProcessorCode),
    JIT(Box<JITCode>),
    /// And whether it goes through a row of workgroups in one run.
    Interpreted(Interpreter, bool),
}

/// A kernel that the processor can run.
pub struct ProcessorProgram {
    code: Code,
    context_size: usize,
    shared_size: usize,
    subgroups: u32,
    groups_at_once: u32,
    groups_together: u32,
    stack: usize,
    parameters: Vec<Parameter>,
    tallies: Vec<Tally>,
    invocations: u64,
}

impl ProcessorProgram {
    /// Bytes read or written beyond the end of an array by whole vectors.
    const PADDING: usize = 256;
    /// Bytes of stack that kernels take at most if they were not compiled with the program.
    pub(super) const USUAL_STACK: usize = 64 << 10;
    /// Lanes that a subgroup can have.
    pub const LANES: [u32; 4] = [4, 8, 16, 32];

    /// A kernel that was compiled with the program.
    ///
    /// # Safety
    ///
    /// The code was made of this kernel, for subgroups of so many lanes, and
    /// the processor has the instructions it uses.
    pub unsafe fn precompiled(kernel: &Kernel, lanes: u32, code: ProcessorCode) -> Self {
        Self::new(kernel, lanes, Code::Precompiled(code))
    }

    /// Compiles a kernel now, for subgroups of one of [`LANES`](Self::LANES). An
    /// error where that is not possible ([`Processor::has_jit`](super::Processor::has_jit)).
    pub fn jit(kernel: &Kernel, lanes: u32) -> Result<Self> {
        Self::prepared(kernel, lanes, || {
            if !JITCode::is_supported() {
                return Err("no machine code can be made for this processor or system".to_owned());
            }
            Ok(Code::JIT(Box::new(JITCode::compile(kernel, lanes)?)))
        })
    }

    /// Prepares a kernel to be interpreted, with subgroups of one of
    /// [`LANES`](Self::LANES).
    pub fn interpreted(kernel: &Kernel, lanes: u32) -> Result<Self> {
        // A step costs the same for few lanes as for all, so all get work where nobody can tell how
        // many there are. (Beside machine code a device has subgroups for that.)
        let asked = lanes;
        let lanes = if kernel.is_independent() { Interpreter::LANES as u32 } else { asked };
        Self::prepared(kernel, lanes, || {
            Self::check(kernel, asked)?;
            let joined = MachineKernel::of_small_groups(kernel, lanes);
            let code = Interpreter::compile(joined.as_ref().unwrap_or(kernel), lanes)?;
            Ok(Code::Interpreted(code, joined.is_some()))
        })
    }

    /// Refuses what no engine runs.
    pub(super) fn check(kernel: &Kernel, lanes: u32) -> std::result::Result<(), String> {
        if !Self::LANES.contains(&lanes) {
            return Err(format!("a subgroup cannot have {lanes} lanes"));
        }
        if kernel.stage != Stage::Compute {
            return Err("shaders are parts of kernels for processors".to_owned());
        }
        let is_foreign =
            |s: &Statement| matches!(s, Statement::Texture(..) | Statement::StoreTexture { .. } | Statement::Discard);
        if kernel.contains(&is_foreign) {
            return Err("textures are memory for processors, and shaders are parts of kernels".to_owned());
        }
        // Offsets have 32 bits, and memory that is given for one of these has to be there.
        // (An element takes eight bytes at most, and the interpreter has the most lanes.)
        let row = 8 * Interpreter::LANES as u64;
        let lengths = kernel.locals.iter().filter_map(|local| local.length);
        let private = lengths.fold(0u64, |sum, length| sum.saturating_add(length as u64 * row));
        if private.max(kernel.shared_size()) > 1 << 30 {
            return Err("its arrays need more than 1 GiB".to_owned());
        }
        Ok(())
    }

    fn prepared(kernel: &Kernel, lanes: u32, make: impl FnOnce() -> std::result::Result<Code, String>) -> Result<Self> {
        let made = Self::check(kernel, lanes).and_then(|()| make());
        let code =
            made.map_err(|message| Error::Compile { backend: BackendKind::CPU, kernel: kernel.name.clone(), message })?;
        Ok(Self::new(kernel, lanes, code))
    }

    fn new(kernel: &Kernel, lanes: u32, code: Code) -> Self {
        let context_size = match &code {
            Code::Precompiled(code) => code.context_size(),
            Code::JIT(code) => code.context_size(),
            Code::Interpreted(code, _) => code.context_size(),
        };
        let stack = match code {
            Code::Precompiled(code) => code.stack(),
            Code::JIT(_) | Code::Interpreted(..) => Self::USUAL_STACK,
        };
        let groups_together = match &code {
            Code::Precompiled(code) => code.groups_together(),
            Code::JIT(code) => code.groups_together(),
            Code::Interpreted(_, joins_groups) => {
                if *joins_groups {
                    lanes / kernel.workgroup[0].max(1)
                } else {
                    1
                }
            }
        };
        let joins_groups = match &code {
            Code::Precompiled(_) => MachineKernel::joins_groups(kernel),
            Code::JIT(code) => code.joins_groups(),
            Code::Interpreted(_, joins_groups) => *joins_groups,
        };
        Self {
            code,
            context_size: (context_size as usize + Self::PADDING).next_multiple_of(64),
            shared_size: (kernel.shared_size() as usize + Self::PADDING).next_multiple_of(64),
            subgroups: if joins_groups { 1 } else { kernel.workgroup.iter().product::<u32>().div_ceil(lanes) },
            // (All of their invocations are counted with 32 bits.)
            groups_at_once: if joins_groups { ((1 << 31) / kernel.workgroup[0].max(1)).max(1) } else { 1 },
            groups_together: groups_together.max(1),
            stack,
            parameters: kernel.parameters.clone(),
            tallies: Tally::all(kernel),
            invocations: kernel.workgroup.iter().map(|size| *size as u64).product(),
        }
    }

    /// What runs the kernel.
    pub fn engine(&self) -> Engine {
        match self.code {
            Code::Precompiled(_) => Engine::Precompiled,
            Code::JIT(_) => Engine::JIT,
            Code::Interpreted(..) => Engine::Interpreter,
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

    /// Workgroups along x that one [`run`](Self::run) should go through, or a multiple of that:
    /// with fewer of them, a part of the lanes has nothing to do.
    pub fn groups_together(&self) -> u32 {
        self.groups_together
    }

    /// The buffers for which each thread should have a table of its own in a dispatch of so many
    /// workgroups, with these arguments.
    pub fn tallies(&self, arguments: &[u8], groups: u64) -> Vec<(Tally, Range<u64>)> {
        Tally::chosen(&self.tallies, &self.parameters, arguments, groups.saturating_mul(self.invocations))
    }

    /// Subgroups that need a context of their own. Joined workgroups need one for all.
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
        let Code::Interpreted(code, _) = &self.code else { return };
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

    /// Whether a thread that has the memory of all tallies for itself is faster with
    /// [`run_alone`](Self::run_alone).
    pub fn runs_alone(&self) -> bool {
        match &self.code {
            Code::Precompiled(code) => code.runs_alone(),
            Code::JIT(code) => code.runs_alone(),
            Code::Interpreted(..) => false,
        }
    }

    /// [`run`](Self::run) without atomic operations.
    ///
    /// # Safety
    ///
    /// As there. In addition the program [has code for it](Self::runs_alone), and no other thread may
    /// reach the memory of any of its tallies.
    pub unsafe fn run_alone(&self, frame: &Frame) {
        // SAFETY: passed on to the caller.
        unsafe {
            match &self.code {
                Code::Precompiled(code) => code.run_alone(frame),
                Code::JIT(code) => code.run_alone(frame),
                Code::Interpreted(..) => {}
            }
        }
    }

    /// Whether these are all buffers that the kernel only counts in.
    pub fn has_all_tallies(&self, chosen: &[(Tally, Range<u64>)]) -> bool {
        !chosen.is_empty() && chosen.len() == self.tallies.len()
    }

    /// Runs one workgroup, or as many as `frame` says if they are joined: all subgroups up to the
    /// next barrier, and then all of them again from there. `false` if they came to different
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
                        Code::Interpreted(code, _) => code.run(&frame, state),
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
