//! The kernels that draw.

mod fill;
mod pixel;

use super::{Rasterizer, Sample, Value};
use crate::backend::{Allocation, Resource};
use crate::buffer::Buffer;
use crate::ir::{Access, Builder, CompareOp, Interface, LocalID, Op, Scalar, Statement};
use crate::kernel::{
    Expr, Float2, Float4, Flow, Global, KernelType, Language, Pointer, Shader, UInt4, Variable, Vector, VertexContext,
    View, float2, float4,
};
use crate::program::Invocation;
use crate::render::{PipelineState, Topology};
use std::sync::Arc;

/// Where a target's texels are, and how many a row has.
#[repr(C)]
#[derive(Clone, Copy, Debug, mibri_macros::KernelType)]
pub(super) struct Target {
    pub(super) address: u64,
    pub(super) width: u32,
    pub(super) padding: u32,
}

/// Some triangles of a draw.
#[repr(C)]
#[derive(Clone, Copy, Debug, mibri_macros::KernelType)]
pub(super) struct Batch {
    /// Of the target, in pixels.
    pub(super) size: Float2,
    /// The pixels that may change: from x and y up to, not including, z and w.
    pub(super) scissor: UInt4,
    /// The first tile the scissor touches, and how many it does.
    pub(super) tiles: UInt4,
    /// The number of the first triangle in its instance.
    pub(super) first: u32,
    /// The instance of the first triangle.
    pub(super) instance: u32,
    /// Triangles of an instance.
    pub(super) triangles: u32,
    pub(super) vertex: u32,
    /// Words of a mask, and of the summary before it.
    pub(super) words: u32,
    pub(super) summaries: u32,
}

impl Batch {
    /// The tiles that a rectangle from x and y up to z and w touches, without
    /// any triangles yet.
    pub(super) fn over([width, height]: [u32; 2], scissor: [u32; 4]) -> Self {
        let [x, y, z, w] = scissor;
        let start = [x / Rasterizer::TILE, y / Rasterizer::TILE];
        let count = [z.div_ceil(Rasterizer::TILE) - start[0], w.div_ceil(Rasterizer::TILE) - start[1]];
        Self {
            size: Vector([width as f32, height as f32]),
            scissor: Vector(scissor),
            tiles: Vector([start[0], start[1], count[0], count[1]]),
            first: 0,
            instance: 0,
            triangles: 1,
            vertex: 0,
            words: 0,
            summaries: 0,
        }
    }

    /// The same with room for so many triangles in the masks.
    pub(super) fn of(self, triangles: u32) -> Self {
        Self { words: triangles.div_ceil(32), summaries: triangles.div_ceil(Rasterizer::SUMMARY), ..self }
    }

    /// One for each column and each row of tiles.
    pub(super) fn masks(&self) -> u64 {
        self.tiles.0[2] as u64 + self.tiles.0[3] as u64
    }
}

/// A draw among others that are done together.
#[repr(C)]
#[derive(Clone, Copy, Debug, mibri_macros::KernelType)]
pub(super) struct Member {
    /// As in [`Batch`].
    pub(super) scissor: UInt4,
    /// The numbers of the vertices, if the draws have any.
    pub(super) indices: u64,
    /// The argument blocks of its shaders.
    pub(super) vertex_arguments: u64,
    pub(super) fragment_arguments: u64,
    pub(super) count: u32,
    /// The number of its first triangle among all.
    pub(super) first: u32,
    pub(super) instance: u32,
    /// Triangles of an instance.
    pub(super) triangles: u32,
    pub(super) vertex: u32,
    pub(super) padding: u32,
}

/// A draw as the kernels see it.
#[derive(Clone)]
pub(super) struct Program {
    pub(super) vertex: Invocation,
    pub(super) fragment: Invocation,
    pub(super) state: PipelineState,
    pub(super) indexed: bool,
    pub(super) varyings: u32,
    /// Whether it draws several [`Member`]s.
    pub(super) together: bool,
}

/// What a batch draws.
pub(super) enum Source<'a> {
    /// A part of a draw, with the numbers of its vertices if it has any.
    Draw(Option<(&'a Arc<dyn Allocation>, u64, u32)>),
    Draws {
        /// The member that each triangle belongs to.
        owners: Buffer<u32>,
        members: Buffer<Member>,
        /// The argument blocks of the members.
        blocks: Buffer<UInt4>,
        /// What the members use.
        resources: Vec<(Resource, Access)>,
    },
}

/// The same inside of the kernels.
struct Members {
    owners: View<u32>,
    members: View<Member>,
}

impl Members {
    fn parameters() -> Self {
        Self { owners: View::parameter(Access::Read), members: View::parameter(Access::Read) }
    }

    /// The member that a triangle belongs to.
    fn of(&self, triangle: Expr<u32>) -> Value<Member> {
        // SAFETY: the host wrote an owner for each triangle, and everything
        // about each owner.
        unsafe { Language::unchecked(|| self.members.at(self.owners.at(triangle).get()).get()) }
    }
}

impl Program {
    /// Describes a shader as a block of the kernel being built, and gives its
    /// interface.
    fn inline(describe: impl FnOnce()) -> (Vec<Statement>, Interface) {
        Builder::with(Builder::open);
        describe();
        Builder::with(|b| {
            let block = b.close();
            let interface = std::mem::take(b.interface());
            if !block.iter().any(|s| s.contains(&|s| matches!(s, Statement::Return))) {
                return (block, interface);
            }
            // A shader that is left early gives zeros, and not what the one before it did.
            let block = b.contain_exits(block);
            b.open();
            // (Those of a fragment shader are what it gets.)
            let varyings = interface.varyings.iter().filter(|_| interface.position.is_some()).map(|(id, _)| *id);
            let colors = interface.colors.iter().flatten().copied();
            for id in interface.position.into_iter().flatten().chain(varyings).chain(colors) {
                let scalar = b.kernel().locals[id.0 as usize].scalar;
                let value = b.constant(crate::ir::Constant { scalar, bits: 0 });
                b.push(Statement::StoreLocal { id, index: None, value });
            }
            block.into_iter().for_each(|statement| b.push(statement));
            (b.close(), interface)
        })
    }

    fn push(block: Vec<Statement>) {
        Builder::with(|b| block.into_iter().for_each(|statement| b.push(statement)));
    }

    fn load(id: LocalID, scalar: Scalar) -> crate::ir::ValueID {
        Builder::with(|b| b.emit(scalar, Op::LoadLocal { id, index: None }))
    }

    fn store(id: LocalID, value: crate::ir::ValueID) {
        Builder::with(|b| b.push(Statement::StoreLocal { id, index: None, value }));
    }

    /// The kernel that prepares triangles.
    pub(super) fn setup(&self) {
        let batch = Shader::argument::<Batch>();
        let shapes = View::<Float4>::parameter(Access::ReadWrite);
        let lies = View::<u32>::parameter(Access::ReadWrite);
        let passed = View::<u32>::parameter(Access::ReadWrite);
        let masks = View::<u32>::parameter(Access::ReadWrite);
        let indices = (self.indexed && !self.together).then(|| View::<u32>::parameter(Access::Read));
        let members = self.together.then(Members::parameters);
        let id = Global::id().x();
        let member = members.map(|members| members.of(id));
        let (first, instance, triangles, first_vertex, scissor) = match &member {
            Some(member) => (id - member.first, member.instance, member.triangles, member.vertex, member.scissor),
            None => (batch.first + id, batch.instance, batch.triangles, batch.vertex, batch.scissor),
        };
        let instance = instance + first / triangles;
        let number = first % triangles;
        let arguments = member.as_ref().map(|member| member.vertex_arguments);
        let corners = Flow::array(Float4::splat(0.0).constant(), 3);
        Flow::for_each(Flow::range::<u32>(0, 3), |corner: Expr<u32>| {
            let place = match self.state.draw.topology {
                Topology::Triangles => number * 3 + corner,
                Topology::TriangleStrip => {
                    // Every other triangle is turned around.
                    let odd = (number & 1).compare(CompareOp::Eq, 1) & corner.compare(CompareOp::Ne, 0);
                    number + odd.select::<u32>(3u32.constant() - corner, corner)
                }
            };
            let vertex = match (indices, &member) {
                (Some(indices), _) => indices.at(place).get(),
                // SAFETY: the member says how many there are, the buffer is
                // among the resources, and a draw without any has no triangles.
                (None, Some(member)) if self.indexed => unsafe {
                    let indices = <Pointer<u32> as KernelType>::from_leaves(&[member.indices.id()]);
                    indices.view(member.count).at(place).get()
                },
                _ => first_vertex + place,
            };
            let first = (id * 3 + corner) * self.varyings;
            corners.at(corner).set(self.shade_vertex(batch, vertex, instance, passed, first, arguments));
        });
        let [a, b, c] = [0u32, 1, 2].map(|i| corners.at(i).get());
        // What follows multiplies up to three of them, and only ratios matter.
        let scale = Rasterizer::scale(a.w().abs().max(b.w().abs()).max(c.w().abs()));
        let (depths, divisors) = ([a.z(), b.z(), c.z()], float4(a.w(), b.w(), c.w(), 0.0));
        let [a, b, c] = [a, b, c].map(|corner| corner * scale);
        let edges = [Rasterizer::edge(b, c), Rasterizer::edge(c, a), Rasterizer::edge(a, b)];
        for (row, z) in (0u32..).zip(depths) {
            let [first, second, third] = edges.map(|edge| edge.0[row as usize]);
            shapes.at(id * Rasterizer::ROWS + row).set(float4(first, second, third, z));
        }
        shapes.at(id * Rasterizer::ROWS + 3).set(divisors);
        let [bc, ca, ab] = edges;
        let (cull, samples) = (self.state.draw.cull, self.state.samples);
        lies.at(id).set(Rasterizer::bin(cull, samples, batch, scissor, masks, id, a, b, c, bc, ca, ab));
    }

    /// Describes a shader, whose arguments are in a block at `arguments` or
    /// among those of the kernel.
    fn describe(shader: &Invocation, batch: Value<Batch>, arguments: Option<Expr<u64>>) {
        let [width, height] = [batch.size.x(), batch.size.y()].map(|length| length.cast::<u32>().id());
        let size = [width, height, 1u32.constant().id()];
        Builder::with_size(size, || match arguments {
            // SAFETY: the host wrote the blocks of the members there. All have
            // the parameters of this one (`fit_together`), and what they name is
            // among the resources of the kernel.
            Some(address) => unsafe {
                Builder::with_arguments_at(address.id(), shader.parameters(), || shader.describe());
            },
            None => shader.describe(),
        });
    }

    fn shade_vertex(
        &self,
        batch: Value<Batch>,
        vertex: Expr<u32>,
        instance: Expr<u32>,
        passed: View<u32>,
        first: Expr<u32>,
        arguments: Option<Expr<u64>>,
    ) -> Value<Float4> {
        let [number, copy] = [vertex, instance].map(|value| {
            let id = Builder::with(|b| b.local(Scalar::U32, None));
            Self::store(id, value.id());
            id
        });
        let (block, interface) =
            Self::inline(|| VertexContext::with(number, copy, || Self::describe(&self.vertex, batch, arguments)));
        Self::push(block);
        for (n, (id, varying)) in (0u32..).zip(&interface.varyings) {
            let value = Self::load(*id, varying.scalar);
            let bits = Builder::with(|b| b.bitcast(value, Scalar::U32));
            passed.at(first + n).set(Expr::<u32>::new(bits));
        }
        match interface.position {
            Some(position) => Vector(position.map(|id| Expr::new(Self::load(id, Scalar::F32)))),
            None => {
                Builder::with(|b| b.error("the vertex shader gives no position"));
                Float4::splat(0.0).constant()
            }
        }
    }

    /// Clip space, without a division by w, at a place in pixels.
    fn clip(batch: Value<Batch>, x: Expr<f32>, y: Expr<f32>) -> Value<Float2> {
        float2(x * 2.0 / batch.size.x() - 1.0, Expr::from(1.0) - y * 2.0 / batch.size.y())
    }
}
