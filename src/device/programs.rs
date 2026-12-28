//! Device-specific compilation. Kernel and graphics pipeline caches share
//! validation and eviction policy, but have separate capacity limits.

use super::Device;
use super::known::Known;
use crate::backend::Program;
use crate::error::{Error, Result};
use crate::ir::{AtomicOp, Kernel, Op, Parameter, Scalar, Stage, Statement, TextureModel};
use crate::program::{Invocation, ProgramKey};
use crate::render::PipelineState;
use std::sync::Arc;

pub(super) struct Programs {
    kernels: Known<ProgramKey, Compiled>,
    pipelines: Known<PipelineKey, Pair>,
}

impl Programs {
    pub(super) fn new(capacity: usize) -> Self {
        Self { kernels: Known::new(capacity), pipelines: Known::new(capacity) }
    }
}

type PipelineKey = (ProgramKey, ProgramKey, PipelineState);

/// A compiled kernel and what the dispatch has to know about it.
#[derive(Clone)]
pub(crate) struct Compiled {
    pub program: Arc<dyn Program>,
    /// Whether it only runs in whole workgroups.
    pub collective: bool,
    pub parameters: Arc<[Parameter]>,
}

/// A pair of shaders that suit each other.
#[derive(Clone)]
pub(crate) struct Pair {
    /// Compiled together, if the device has hardware that draws.
    pub pipeline: Option<Arc<dyn Program>>,
    /// How many numbers the vertex shader passes on.
    pub varyings: u32,
    vertex: Arc<[Parameter]>,
    fragment: Arc<[Parameter]>,
}

impl Device {
    /// Bytes of private arrays an invocation can have. Many run at a time, so
    /// that more would not fit on any device.
    const PRIVATE_MEMORY: u64 = 64 << 10;

    pub(crate) fn compiled(&self, invocation: &Invocation) -> Result<Compiled> {
        invocation.check(self, Stage::Compute)?;
        let compiled = self.0.programs.kernels.get_or_make(&invocation.key, || {
            self.check_workgroup(invocation.name(), invocation.key.workgroup)?;
            let kernel = self.build_checked(invocation)?;
            Ok(Compiled {
                program: self.with_room(|| self.backend().compile(&kernel))?,
                collective: kernel.collective,
                parameters: kernel.parameters.into(),
            })
        })?;
        invocation.check_parameters(&compiled.parameters)?;
        Ok(compiled)
    }

    /// Kernels are built for sizes that make sense only.
    fn check_workgroup(&self, name: &str, size: [u32; 3]) -> Result<()> {
        let (info, most) = (self.info(), self.info().max_workgroup_invocations);
        let invocations = size.iter().fold(1u64, |product, n| product.saturating_mul(*n as u64));
        if invocations > most as u64 {
            return Err(Error::Kernel(format!("{name}: a workgroup of {size:?}; {} allows {most} in all", info.name)));
        }
        Ok(())
    }

    /// Refuse malformed invocations before asking the driver to compile.
    /// Cache hits still check the arguments against the saved signature.
    fn build_checked(&self, invocation: &Invocation) -> Result<Kernel> {
        let kernel = invocation.build(self.backend().target())?;
        invocation.check_parameters(&kernel.parameters)?;
        self.check_kernel(&kernel)?;
        Ok(kernel)
    }

    fn check_kernel(&self, kernel: &Kernel) -> Result<()> {
        let info = self.info();
        let fail = |message: String| Err(Error::Kernel(format!("{}: {message}", kernel.name)));
        let words = self.backend().target().shared_words;
        let size = kernel.shared_size_with(&|scalar| if words.contains(&scalar) { 4 } else { scalar.size() });
        if size > info.max_shared_memory as u64 {
            let most = info.max_shared_memory;
            return fail(format!("{size} bytes of shared memory; {} allows {most}", info.name));
        }
        if !kernel.tiles.is_empty() && !kernel.workgroup[0].is_multiple_of(info.subgroup_size) {
            let lanes = info.subgroup_size;
            return fail(format!("with tiles a workgroup's first axis must be a multiple of {lanes}"));
        }
        if kernel.private_size() > Self::PRIVATE_MEMORY {
            let (size, most) = (kernel.private_size(), Self::PRIVATE_MEMORY);
            return fail(format!("{size} bytes of private arrays; an invocation has {most}"));
        }
        if !info.float64 && kernel.values.contains(&Scalar::F64) {
            return fail(format!("{} has no f64", info.name));
        }
        if !info.atomic64
            && kernel.contains(&|s| match s {
                Statement::Let(id, Op::Atomic { .. } | Op::CompareExchange { .. }) => kernel.scalar(*id).size() == 8,
                _ => false,
            })
        {
            return fail(format!("{} has no 64-bit atomic operations", info.name));
        }
        let adds_floats = |statement: &Statement| match statement {
            Statement::Let(id, Op::Atomic { op: AtomicOp::Add, .. }) => kernel.scalar(*id).is_float(),
            _ => false,
        };
        if !self.backend().target().float_atomics && kernel.contains(&adds_floats) {
            return fail(format!("{} has no atomic sums of floats", info.name));
        }
        Ok(())
    }

    /// Builds and checks two shaders, then compiles them, unless that is done
    /// already.
    pub(crate) fn pair(&self, vertex: &Invocation, fragment: &Invocation, state: &PipelineState) -> Result<Pair> {
        let key = (vertex.key.clone(), fragment.key.clone(), state.clone());
        let pair = self.0.programs.pipelines.get_or_make(&key, || {
            let vertex = self.build_checked(vertex)?;
            let fragment = self.build_checked(fragment)?;
            state.check(&vertex, &fragment)?;
            // (Without such hardware, `Rasterizer` makes the shaders a part of its kernels.)
            let pipeline = (self.backend().target().textures == TextureModel::Hardware)
                .then(|| self.with_room(|| self.backend().pipeline(&vertex, &fragment, state)))
                .transpose()?;
            Ok(Pair {
                pipeline,
                varyings: vertex.interface.varyings.len() as u32,
                vertex: vertex.parameters.into(),
                fragment: fragment.parameters.into(),
            })
        })?;
        vertex.check_parameters(&pair.vertex)?;
        fragment.check_parameters(&pair.fragment)?;
        Ok(pair)
    }
}
