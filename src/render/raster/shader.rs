//! Shaders of the user as parts of the rasterizer's kernels.

use super::batch::Batch;
use crate::invocation::Invocation;
use crate::ir::{Builder, Constant, Interface, LocalID, Op, Scalar, Statement, ValueID};
use crate::kernel::{Expr, FragmentContext, KernelType, PlaceRoot, Value, Variable, VertexContext};

/// What a shader does, without being a part of the kernel yet, and the variables that it takes its
/// inputs from and leaves its results in.
pub(super) struct InlineShader {
    block: Vec<Statement>,
    pub(super) interface: Interface,
}

impl InlineShader {
    /// Records a vertex shader, which gets its numbers from two variables. For `arguments` see
    /// [`describe`](Self::describe).
    pub(super) fn vertex(
        shader: &Invocation,
        batch: Value<Batch>,
        arguments: Option<Expr<u64>>,
        [vertex, instance]: [LocalID; 2],
    ) -> Self {
        Self::record(|| VertexContext::with(vertex, instance, || Self::describe(shader, batch, arguments)))
    }

    /// Records a fragment shader.
    pub(super) fn fragment(shader: &Invocation, batch: Value<Batch>, arguments: Option<Expr<u64>>) -> Self {
        Self::record(|| FragmentContext::with(|| Self::describe(shader, batch, arguments)))
    }

    fn record(describe: impl FnOnce()) -> Self {
        Builder::with(Builder::open);
        describe();
        Builder::with(|b| {
            let block = b.close();
            let interface = std::mem::take(b.interface());
            if !block.iter().any(|s| s.contains(&|s| matches!(s, Statement::Return))) {
                return Self { block, interface };
            }
            // A shader that is left early gives zeros, and not what the one before it did.
            let block = b.contain_exits(block);
            b.open();
            // (Those of a fragment shader are what it gets.)
            let varyings = interface.varyings.iter().filter(|_| interface.position.is_some()).map(|(id, _)| *id);
            let colors = interface.colors.iter().flatten().copied();
            for id in interface.position.into_iter().flatten().chain(varyings).chain(colors) {
                let scalar = b.kernel().locals[id.0 as usize].scalar;
                let value = b.constant(Constant { scalar, bits: 0 });
                b.push(Statement::StoreLocal { id, index: None, value });
            }
            block.into_iter().for_each(|statement| b.push(statement));
            Self { block: b.close(), interface }
        })
    }

    /// Describes a shader whose arguments are in a block at an address, or among those of the kernel.
    fn describe(shader: &Invocation, batch: Value<Batch>, arguments: Option<Expr<u64>>) {
        let [width, height] = [batch.size.x(), batch.size.y()].map(|length| length.cast::<u32>().id());
        let size = [width, height, 1u32.constant().id()];
        Builder::with_size(size, || match arguments {
            // SAFETY: the host wrote the blocks of the draws there. All have
            // the parameters of this one (`RecordedDraw::is_like`), and what they name is
            // among the resources of the kernel.
            Some(address) => unsafe {
                Builder::with_arguments_at(address.id(), shader.parameters(), || shader.describe());
            },
            None => shader.describe(),
        });
    }

    /// Runs the shader here, and gives the variables with its results.
    pub(super) fn run(self) -> Interface {
        Builder::with(|b| self.block.into_iter().for_each(|statement| b.push(statement)));
        self.interface
    }

    /// Reads a variable of the interface.
    pub(super) fn load(id: LocalID, scalar: Scalar) -> ValueID {
        Builder::with(|b| b.emit(scalar, Op::LoadLocal { id, index: None }))
    }

    /// Writes a variable of the interface.
    pub(super) fn store(id: LocalID, value: ValueID) {
        Builder::with(|b| b.push(Statement::StoreLocal { id, index: None, value }));
    }

    /// Makes `Discard` set a variable instead of ending the invocation, which has other triangles to
    /// draw.
    pub(super) fn discard_into(self, discarded: <bool as KernelType>::Place) -> Self {
        let PlaceRoot::Local { first, .. } = discarded.base().root else { return self };
        let yes = Builder::with(|b| b.constant(Constant::bool(true)));
        Self { block: Self::replace_discards(self.block, first, yes), ..self }
    }

    fn replace_discards(block: Vec<Statement>, id: LocalID, value: ValueID) -> Vec<Statement> {
        let within = |block| Self::replace_discards(block, id, value);
        let replace = |statement| match statement {
            Statement::Discard => Statement::StoreLocal { id, index: None, value },
            Statement::If { condition, then, otherwise } => {
                Statement::If { condition, then: within(then), otherwise: within(otherwise) }
            }
            Statement::For { index, start, end, body } => Statement::For { index, start, end, body: within(body) },
            Statement::While { head, condition, body } => {
                Statement::While { head: within(head), condition, body: within(body) }
            }
            other => other,
        };
        block.into_iter().map(replace).collect()
    }
}
