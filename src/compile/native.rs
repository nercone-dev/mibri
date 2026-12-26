//! Machine code for the processor, made with Cranelift.
//!
//! A subgroup is a vector: every value that differs between its lanes becomes
//! a few vectors of 128 bits, and every value that does not stays a scalar.
//! Conditions that differ between lanes turn into masks. A barrier ends the
//! function, which the caller enters again at that point once every subgroup
//! of the workgroup has come so far.

mod analysis;
mod emit;
mod tile;

use crate::device::BackendKind;
use crate::error::{Error, Result};
use crate::ir::{Kernel, TileShape};
use analysis::Analysis;
use cranelift_codegen::Context;
use cranelift_codegen::ir::{AbiParam, Signature, types};
use cranelift_codegen::isa::OwnedTargetIsa;
use cranelift_codegen::settings::{self, Configurable, Flags};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use emit::Emitter;
use std::sync::atomic::{AtomicU64, Ordering};
use tile::NativeTile;

/// What a run of the code gets: a subgroup of a workgroup.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    /// The argument block.
    pub arguments: *const u8,
    /// [`NativeProgram::shared_size`] bytes, aligned to 64.
    pub shared: *mut u8,
    /// [`NativeProgram::context_size`] bytes, aligned to 64, for this subgroup
    /// alone. They keep its state between runs.
    pub context: *mut u8,
    pub group: [u32; 3],
    pub count: [u32; 3],
    pub subgroup: u32,
}

/// Memory with code, which is given back when it is dropped: Cranelift itself
/// does not know whether the code still runs.
struct Code(Option<JITModule>);

impl Drop for Code {
    fn drop(&mut self) {
        if let Some(module) = self.0.take() {
            // SAFETY: whoever runs the code holds a reference to the program
            // that this is a part of.
            unsafe { module.free_memory() };
        }
    }
}

/// Compiled code of a kernel.
pub struct NativeProgram {
    _code: Code,
    entry: extern "C" fn(*const Frame, u32) -> u32,
    context_size: usize,
    shared_size: usize,
    subgroups: u32,
    /// Bits of the nanoseconds that a workgroup took last.
    time: AtomicU64,
}

// SAFETY: finished code is only read.
unsafe impl Send for NativeProgram {}
// SAFETY: as above.
unsafe impl Sync for NativeProgram {}

impl NativeProgram {
    /// Bytes read or written beyond the end of an array by whole vectors.
    const PADDING: usize = 256;

    /// Whether the processor multiplies and adds in one instruction.
    pub fn has_fma() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            true
        }
    }

    /// The matrix products that kernels can use.
    pub fn tiles() -> Vec<TileShape> {
        NativeTile::shapes()
    }

    /// Whether the processor has the vector instructions the code needs.
    pub fn is_supported() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("sse4.2") && std::arch::is_x86_feature_detected!("ssse3")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            cfg!(target_arch = "aarch64")
        }
    }

    fn isa() -> std::result::Result<OwnedTargetIsa, String> {
        let mut flags = settings::builder();
        flags.set("opt_level", "speed").map_err(|e| e.to_string())?;
        flags
            .set("enable_verifier", if cfg!(debug_assertions) { "true" } else { "false" })
            .map_err(|e| e.to_string())?;
        flags.set("is_pic", "false").map_err(|e| e.to_string())?;
        flags.set("use_colocated_libcalls", "false").map_err(|e| e.to_string())?;
        cranelift_native::builder()?.finish(Flags::new(flags)).map_err(|e| e.to_string())
    }

    /// Compiles a kernel for subgroups of `lanes`, a power of two from 4 on.
    pub fn compile(kernel: &Kernel, lanes: u32) -> Result<Self> {
        let failed =
            |message: String| Error::Compile { backend: BackendKind::CPU, kernel: kernel.name.clone(), message };
        let isa = Self::isa().map_err(failed)?;
        let builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        let mut code = Code(Some(JITModule::new(builder)));
        let Some(module) = &mut code.0 else { unreachable!("the module was just made") };
        let pointer = module.target_config().pointer_type();
        if pointer != types::I64 {
            return Err(failed("only processors with 64-bit addresses are supported".to_owned()));
        }
        let mut signature = Signature::new(module.target_config().default_call_conv);
        signature.params.extend([AbiParam::new(pointer), AbiParam::new(types::I32)]);
        signature.returns.push(AbiParam::new(types::I32));
        let mut context: Context = module.make_context();
        context.func.signature = signature.clone();
        let id =
            module.declare_function("kernel", Linkage::Export, &signature).map_err(|e| failed(format!("{e:?}")))?;
        let analysis = Analysis::new(kernel, lanes);
        let mut builders = FunctionBuilderContext::new();
        let builder = FunctionBuilder::new(&mut context.func, &mut builders);
        let context_size = Emitter::emit(kernel, &analysis, lanes, builder, module.target_config());
        module.define_function(id, &mut context).map_err(|e| failed(format!("{e:?}")))?;
        module.finalize_definitions().map_err(|e| failed(format!("{e:?}")))?;
        let start = module.get_finalized_function(id);
        // SAFETY: the function was defined with this signature, and the module
        // that holds its code is kept as long as the pointer.
        let entry = unsafe { std::mem::transmute::<*const u8, extern "C" fn(*const Frame, u32) -> u32>(start) };
        Ok(Self {
            _code: code,
            entry,
            context_size: (context_size as usize + Self::PADDING).next_multiple_of(64),
            shared_size: (kernel.shared_size() as usize + Self::PADDING).next_multiple_of(64),
            subgroups: kernel.workgroup.iter().product::<u32>().div_ceil(lanes),
            time: AtomicU64::new(0),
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

    /// How many nanoseconds a workgroup took when the program ran last, or 0.
    pub fn time_of_group(&self) -> f64 {
        f64::from_bits(self.time.load(Ordering::Relaxed))
    }

    /// Notes the nanoseconds that a workgroup took.
    pub fn took(&self, time: f64) {
        self.time.store(time.to_bits(), Ordering::Relaxed);
    }

    /// Runs one workgroup. `false` if its subgroups came to different
    /// barriers, or some to none: then the rest of the kernel did not run.
    ///
    /// # Safety
    ///
    /// `frame` has an argument block for this kernel whose buffers are alive,
    /// and memory of the sizes above: `context` of that size for each
    /// subgroup.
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
                let stop = (self.entry)(&frame, state);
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
