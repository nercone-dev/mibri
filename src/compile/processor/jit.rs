//! Machine code that is made while the program runs, with Cranelift.
//!
//! A subgroup is a vector: every value that differs between its lanes becomes
//! a few vectors of 128 bits, and every value that does not stays a scalar.
//! Conditions that differ between lanes turn into masks. A barrier ends the
//! function, which the caller enters again at that point once every subgroup
//! of the workgroup has come so far.

mod emit;
#[cfg(target_os = "macos")]
mod memory;

use super::analysis::Analysis;
use super::rows::Rows;
use super::{Frame, ProcessorProgram};
use crate::ir::{Block, Kernel, Stage, Statement};
use cranelift_codegen::Context;
use cranelift_codegen::ir::{AbiParam, Signature, types};
use cranelift_codegen::isa::OwnedTargetIsa;
use cranelift_codegen::settings::{self, Configurable, Flags};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use emit::Emitter;
use std::sync::OnceLock;

/// Memory with code, which is given back when it is dropped: Cranelift itself
/// does not know whether the code still runs.
struct CodeModule(Option<JITModule>);

impl Drop for CodeModule {
    fn drop(&mut self) {
        if let Some(module) = self.0.take() {
            // SAFETY: whoever runs the code holds a reference to the program
            // that this is a part of.
            unsafe { module.free_memory() };
        }
    }
}

/// Compiled code of a kernel.
pub(super) struct JITCode {
    _module: CodeModule,
    /// Whether it goes through several workgroups at once ([`Rows::are_joined`]).
    joins_groups: bool,
    entry: extern "C" fn(*const Frame, u32) -> u32,
}

// SAFETY: finished code is only read.
unsafe impl Send for JITCode {}
// SAFETY: as above.
unsafe impl Sync for JITCode {}

impl JITCode {
    /// Bytes of stack that a kernel may take. It runs on threads of the program, too,
    /// whose stacks may be small, and what does not fit into registers is there.
    const MOST_STACK: u32 = ProcessorProgram::USUAL_STACK as u32;
    /// Instructions of Cranelift from which on a kernel is not compiled: the time that
    /// takes grows faster than the kernel.
    const MOST_INSTRUCTIONS: usize = 200_000;
    /// The same for optimizing. Cranelift puts operations into an order in which long
    /// kernels keep most of their values on the stack, and takes seconds for that.
    const MOST_OPTIMIZED: usize = 20_000;

    /// Whether the processor multiplies and adds in one instruction.
    pub fn has_fma() -> bool {
        cfg_select! {
            target_arch = "x86_64" => { std::arch::is_x86_feature_detected!("fma") }
            _ => { true }
        }
    }

    /// Whether the processor has the vector instructions the code needs, and
    /// the system gives the program memory for code: one that is hardened or
    /// sandboxed may get none. It is asked once.
    pub fn is_supported() -> bool {
        static IS_SUPPORTED: OnceLock<bool> = OnceLock::new();
        *IS_SUPPORTED.get_or_init(Self::find_out)
    }

    fn find_out() -> bool {
        let has_vectors = cfg_select! {
            target_arch = "x86_64" => {
                std::arch::is_x86_feature_detected!("sse4.2") && std::arch::is_x86_feature_detected!("ssse3")
            }
            _ => { true }
        };
        has_vectors && Self::can_synchronize() && Self::compile(&Self::nothing(), 4).is_ok()
    }

    /// Whether the system can make other threads see new code. Cranelift asks it for that
    /// after every kernel, and ends the program if it refuses.
    fn can_synchronize() -> bool {
        cfg_select! {
            all(target_arch = "aarch64", any(target_os = "linux", target_os = "android")) => {
                use std::ffi::{c_int, c_long};
                unsafe extern "C" {
                    fn syscall(number: c_long, ...) -> c_long;
                }
                // `linux/membarrier.h`, and `asm-generic/unistd.h` for the number.
                const MEMBARRIER: c_long = 283;
                const GLOBAL: c_int = 1;
                const SYNC_CORE: c_int = 1 << 5;
                const REGISTER_SYNC_CORE: c_int = 1 << 6;
                // SAFETY: the call takes two numbers, and touches no memory.
                let is_done = |command: c_int| unsafe { syscall(MEMBARRIER, command, 0 as c_int) } == 0;
                // (The first one works for processes that registered. Kernels older than
                // 4.16 only know the last one.)
                is_done(SYNC_CORE) || (is_done(REGISTER_SYNC_CORE) && is_done(SYNC_CORE)) || is_done(GLOBAL)
            }
            _ => { true }
        }
    }

    /// A kernel that does nothing.
    fn nothing() -> Kernel {
        Kernel {
            name: "nothing".to_owned(),
            stage: Stage::Compute,
            workgroup: [1; 3],
            parameters: Vec::new(),
            argument_size: Kernel::HEADER,
            values: Vec::new(),
            locals: Vec::new(),
            shared: Vec::new(),
            tiles: Vec::new(),
            interface: Default::default(),
            collective: false,
            body: Block::from([Statement::Return]),
        }
    }

    fn isa(is_optimized: bool) -> Result<OwnedTargetIsa, String> {
        let mut flags = settings::builder();
        flags.set("opt_level", if is_optimized { "speed" } else { "none" }).map_err(|e| e.to_string())?;
        flags
            .set("enable_verifier", if cfg!(debug_assertions) { "true" } else { "false" })
            .map_err(|e| e.to_string())?;
        flags.set("is_pic", "false").map_err(|e| e.to_string())?;
        flags.set("use_colocated_libcalls", "false").map_err(|e| e.to_string())?;
        // Large frames touch every page, so that none steps over the end of a stack.
        // (Windows gives a program the pages of a stack in no other way.)
        flags.set("enable_probestack", "true").map_err(|e| e.to_string())?;
        flags.set("probestack_strategy", "inline").map_err(|e| e.to_string())?;
        cranelift_native::builder()?.finish(Flags::new(flags)).map_err(|e| e.to_string())
    }

    /// Compiles a kernel for subgroups of `lanes`, a power of two from 4 on, and
    /// tells how many bytes of context the code needs.
    pub fn compile(kernel: &Kernel, lanes: u32) -> Result<(Self, u32), String> {
        // (Cranelift makes no vectors by itself.)
        let rows = Rows::of(kernel, lanes, false);
        let analysis = Analysis::new(&rows.kernel, rows.lanes);
        if let Ok(Some((mut code, size))) = Self::attempt(&rows.kernel, &analysis, rows.lanes, true) {
            code.joins_groups = Rows::are_joined(kernel);
            return Ok((code, size));
        }
        // As it is, a kernel may be small enough.
        let analysis = Analysis::new(kernel, lanes);
        if let Some(optimized) = Self::attempt(kernel, &analysis, lanes, true)? {
            return Ok(optimized);
        }
        let code = Self::attempt(kernel, &analysis, lanes, false)?;
        code.ok_or_else(|| "it needs too much of the stack".to_owned())
    }

    /// Compiles a kernel in one way. `None` if the other may do better.
    fn attempt(
        kernel: &Kernel,
        analysis: &Analysis<'_>,
        lanes: u32,
        is_optimized: bool,
    ) -> Result<Option<(Self, u32)>, String> {
        #[allow(unused_mut)]
        let mut builder = JITBuilder::with_isa(Self::isa(is_optimized)?, cranelift_module::default_libcall_names());
        #[cfg(target_os = "macos")]
        builder.memory_provider(Box::new(memory::CodeMemory::default()));
        let mut code = CodeModule(Some(JITModule::new(builder)));
        let Some(module) = &mut code.0 else { unreachable!("the module was just made") };
        let pointer = module.target_config().pointer_type();
        if pointer != types::I64 {
            return Err("only processors with 64-bit addresses are supported".to_owned());
        }
        let mut signature = Signature::new(module.target_config().default_call_conv);
        signature.params.extend([AbiParam::new(pointer), AbiParam::new(types::I32)]);
        signature.returns.push(AbiParam::new(types::I32));
        let mut context: Context = module.make_context();
        context.func.signature = signature.clone();
        let id = module.declare_function("kernel", Linkage::Export, &signature).map_err(|e| format!("{e:?}"))?;
        let mut builders = FunctionBuilderContext::new();
        let builder = FunctionBuilder::new(&mut context.func, &mut builders);
        let context_size = Emitter::emit(kernel, analysis, lanes, builder, module.target_config());
        if context.func.dfg.num_insts() > Self::MOST_INSTRUCTIONS {
            return Err("it is too large to be compiled while the program runs".to_owned());
        }
        if is_optimized && context.func.dfg.num_insts() > Self::MOST_OPTIMIZED {
            return Ok(None);
        }
        module.define_function(id, &mut context).map_err(|e| format!("{e:?}"))?;
        let frame = context.compiled_code().and_then(|code| code.buffer.frame_layout());
        if frame.is_none_or(|frame| frame.frame_to_fp_offset > Self::MOST_STACK) {
            return Ok(None);
        }
        module.finalize_definitions().map_err(|e| format!("{e:?}"))?;
        let start = module.get_finalized_function(id);
        // SAFETY: the function was defined with this signature, and the module
        // that holds its code is kept as long as the pointer.
        let entry = unsafe { std::mem::transmute::<*const u8, extern "C" fn(*const Frame, u32) -> u32>(start) };
        Ok(Some((Self { _module: code, joins_groups: false, entry }, context_size)))
    }

    /// Whether one run goes through as many workgroups as the [`Frame`] says.
    pub fn joins_groups(&self) -> bool {
        self.joins_groups
    }

    /// Runs a subgroup from `state` on, 0 at first, and gives the state at the
    /// next barrier, or 0 at the end.
    ///
    /// # Safety
    ///
    /// As for [`ProcessorProgram::run`](super::ProcessorProgram::run).
    pub unsafe fn run(&self, frame: &Frame, state: u32) -> u32 {
        (self.entry)(frame, state)
    }
}
