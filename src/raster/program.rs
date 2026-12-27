//! The kernels that draw.

use super::{Rasterizer, Sample, Value};
use crate::backend::{Allocation, Resource};
use crate::buffer::Buffer;
use crate::device::BackendKind;
use crate::ir::{Access, Builder, CompareOp, Interface, LocalID, Op, Scalar, Statement};
use crate::kernel::{
    Expr, Float2, Float4, Flow, FragmentContext, Global, Group, KernelType, Language, Local, Pointer, Shader, Subgroup,
    UInt2, UInt4, Variable, Vector, VertexContext, View, float2, float4, uint2,
};
use crate::program::Invocation;
use crate::render::{Blend, BlendFactor, DepthCompare, PipelineState, Topology};
use crate::texels::Texels;
use crate::texture::TextureFormat;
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

    /// The kernel that fills the pixels of a tile.
    pub(super) fn fill(&self) {
        let batch = Shader::argument::<Batch>();
        let shapes = View::<Float4>::parameter(Access::Read);
        let lies = View::<u32>::parameter(Access::Read);
        let passed = View::<u32>::parameter(Access::Read);
        let masks = View::<u32>::parameter(Access::Read);
        let extent = Builder::with(|b| Rasterizer::narrows(b.target().backend));
        let extent = extent.then(|| View::<u32>::parameter(Access::Read));
        let formats: Vec<TextureFormat> = self.state.colors.iter().copied().chain(self.state.depth).collect();
        let targets: Vec<_> = formats.iter().map(|_| Shader::argument::<Target>()).collect();
        let members = self.together.then(Members::parameters);
        let samples = Rasterizer::samples(self.state.samples);

        // The bits of the number take turns for x and y, so that the lowest
        // two choose the pixel of a square of four.
        let local = Local::index();
        let bit = |from: u32, to: u32| ((local >> from) & 1) << to;
        let x = bit(0, 0) | bit(2, 1) | bit(4, 2);
        let y = bit(1, 0) | bit(3, 1) | bit(5, 2);
        let tile = Group::id();
        let tile = match extent {
            Some(extent) => uint2(tile.x() + extent.at(3).get(), tile.y() + extent.at(4).get()),
            None => uint2(tile.x(), tile.y()),
        };
        let x = (batch.tiles.x() + tile.x()) * Rasterizer::TILE + x;
        let y = (batch.tiles.y() + tile.y()) * Rasterizer::TILE + y;
        let less = |a: Expr<u32>, b: Expr<u32>| a.compare(CompareOp::Lt, b);
        let is_inside = |scissor: Value<UInt4>| {
            !less(x, scissor.x()) & !less(y, scissor.y()) & less(x, scissor.z()) & less(y, scissor.w())
        };
        let inside = is_inside(batch.scissor);
        let pixel = uint2(x, y);

        let size = batch.words + batch.summaries;
        let (column, row) = (tile.x() * size, (batch.tiles.z() + tile.y()) * size);
        let mask = |word: Expr<u32>| masks.at(column + word).get() & masks.at(row + word).get();
        // What the first subgroup found, how much it is, and the word of the
        // summary to go on with.
        let found = Group::shared::<u32>(Rasterizer::FOUND);
        let progress = Group::shared::<u32>(2);
        // Calls `body` for the triangles in a word of the summary, in order.
        let candidates = |summary: Expr<u32>, body: &dyn Fn(Expr<u32>)| {
            Self::each_bit(summary, mask(summary), |word| {
                Self::each_bit(word, mask(batch.summaries + word), |triangle| {
                    let edges = [0, 1, 2].map(|row| shapes.at(triangle * Rasterizer::ROWS + row).get());
                    let touches = Self::may_touch(batch, tile, edges, lies.at(triangle).get(), &samples);
                    Flow::if_then(touches, || body(triangle));
                });
            });
        };
        let find = |start: Expr<u32>| {
            let (count, next) = if Builder::with(|b| b.target().backend) == BackendKind::CPU {
                Self::find_alone(start, batch.summaries, found, &candidates)
            } else {
                Self::find_together(start, batch.summaries, found, &candidates)
            };
            progress.at(0).set(count);
            progress.at(1).set(next);
        };

        let index = |sample: usize| {
            let width =
                |target: &Value<Target>| Rasterizer::number(target.width, samples.len() as u32, x, y, sample as u32);
            targets.iter().map(width).collect::<Vec<_>>()
        };
        let places: Vec<_> = (0..samples.len()).map(index).collect();
        // What each target holds, sample by sample.
        let held: Vec<Vec<_>> = (0..formats.len())
            .map(|_| samples.iter().map(|_| Flow::variable(Float4::splat(0.0).constant())).collect())
            .collect();
        // Depth comes last. Without a test nobody asks for it.
        let test = self.state.draw.depth;
        let colors = self.state.colors.len();
        // A colour that replaces the old one has no use for it: only pixels that changed are
        // written. (With several samples some of them may stay.) A processor saves the time to
        // read them, but a GPU of AMD took longer without.
        let is_processor = Builder::with(|b| b.target().backend) == BackendKind::CPU;
        let keeps_nothing = is_processor && self.state.draw.blend == Blend::Replace && samples.len() == 1;
        let is_read = |target: usize| if target < colors { !keeps_nothing } else { test.is_some() };
        let written = if test.is_some_and(|test| test.write) { formats.len() } else { colors };
        let (next, is_held) = (Flow::variable(0u32.constant()), Flow::variable(false.constant()));
        let touched = Flow::variable(false.constant());
        Flow::while_loop(
            || less(next.get(), batch.summaries),
            || {
                Flow::if_then(Subgroup::id().compare(CompareOp::Eq, 0), || find(next.get()));
                Group::barrier();
                let count = progress.at(0).get();
                next.set(progress.at(1).get());
                Flow::if_then(count.compare(CompareOp::Ne, 0) & !is_held.get(), || {
                    is_held.set(true.constant());
                    Flow::if_then(inside, || {
                        for (target, held) in held.iter().enumerate().filter(|(target, _)| is_read(*target)) {
                            for (sample, held) in held.iter().enumerate() {
                                let place = places[sample][target];
                                held.set(Texels::decode_at(formats[target], targets[target].address, place));
                            }
                        }
                    });
                });
                Flow::for_each(Flow::range::<u32>(0, count), |i: Expr<u32>| {
                    let triangle = found.at(i).get();
                    let shape = [0, 1, 2, 3].map(|row| shapes.at(triangle * Rasterizer::ROWS + row).get());
                    let lie = lies.at(triangle).get();
                    let first = triangle * 3 * self.varyings;
                    let member = members.as_ref().map(|members| members.of(triangle));
                    let inside = member.as_ref().map_or(inside, |member| is_inside(member.scissor));
                    let arguments = member.map(|member| member.fragment_arguments);
                    let passes =
                        self.shade_pixel(batch, pixel, inside, shape, lie, passed, first, &samples, &held, arguments);
                    touched.set(touched.get() | passes);
                });
                // The others may still read what the first subgroup found.
                Flow::if_then(less(next.get(), batch.summaries), Group::barrier);
            },
        );
        Flow::if_then(touched.get(), || {
            for (target, held) in held.iter().enumerate().take(written) {
                for (sample, held) in held.iter().enumerate() {
                    let place = places[sample][target];
                    Texels::encode_at(formats[target], targets[target].address, place, held.get());
                }
            }
        });
    }

    /// Writes the triangles from a word of the summary on to `found`, until all
    /// words are done or there is no room for those of another word. Gives how
    /// many there are, and the word to go on with.
    ///
    /// All lanes do the same, which a processor does as fast as a single one.
    fn find_alone(
        start: Expr<u32>,
        summaries: Expr<u32>,
        found: View<u32>,
        candidates: &dyn Fn(Expr<u32>, &dyn Fn(Expr<u32>)),
    ) -> (Expr<u32>, Expr<u32>) {
        let (count, next) = (Flow::variable(0u32.constant()), Flow::variable(start));
        let has_room = || {
            let room = count.get().compare(CompareOp::Le, Rasterizer::FOUND - Rasterizer::SUMMARY);
            next.get().compare(CompareOp::Lt, summaries) & room
        };
        Flow::while_loop(has_room, || {
            let summary = next.get();
            candidates(summary, &|triangle| {
                found.at(count.get()).set(triangle);
                count.set(count.get() + 1);
            });
            next.set(summary + 1);
        });
        (count.get(), next.get())
    }

    /// The same as [`find_alone`](Self::find_alone), with a word of the summary
    /// for each lane: a GPU waits long for each, but gets many at a time. The
    /// lanes count first, to know where each has to write. Most find a few at
    /// most, which they remember; the others look again.
    fn find_together(
        start: Expr<u32>,
        summaries: Expr<u32>,
        found: View<u32>,
        candidates: &dyn Fn(Expr<u32>, &dyn Fn(Expr<u32>)),
    ) -> (Expr<u32>, Expr<u32>) {
        let summary = start + Subgroup::lane();
        let exists = summary.compare(CompareOp::Lt, summaries);
        let own = Flow::variable(0u32.constant());
        let remembered = [0u32, 1, 2, 3].map(|_| Flow::variable(0u32.constant()));
        Flow::if_then(exists, || {
            candidates(summary, &|triangle| {
                for (number, place) in (0u32..).zip(&remembered) {
                    let is_here = own.get().compare(CompareOp::Eq, number);
                    place.set(is_here.select::<u32>(triangle, place.get()));
                }
                own.set(own.get() + 1);
            });
        });
        let own = own.get();
        let first = Subgroup::exclusive_add(own);
        // The lanes with room are the first ones. That of the first has.
        let has_room = exists & (first + own).compare(CompareOp::Le, Rasterizer::FOUND);
        for (number, triangle) in (0u32..).zip(&remembered) {
            Flow::if_then(has_room & own.compare(CompareOp::Gt, number), || {
                found.at(first + number).set(triangle.get());
            });
        }
        let place = Flow::variable(first);
        Flow::if_then(has_room & own.compare(CompareOp::Gt, remembered.len() as u32), || {
            candidates(summary, &|triangle| {
                found.at(place.get()).set(triangle);
                place.set(place.get() + 1);
            });
        });
        let one = has_room.select::<u32>(1, 0);
        (Subgroup::add(own * one), start + Subgroup::add(one))
    }

    /// Clip space, without a division by w, at a place in pixels.
    fn clip(batch: Value<Batch>, x: Expr<f32>, y: Expr<f32>) -> Value<Float2> {
        float2(x * 2.0 / batch.size.x() - 1.0, Expr::from(1.0) - y * 2.0 / batch.size.y())
    }

    /// Whether a triangle may cover a sample of a tile: `false` only if all of
    /// them are on the other side of an edge.
    ///
    /// This takes the side of the sample place that is farthest on the
    /// triangle's own side, in the way [`shade_pixel`](Self::shade_pixel) does
    /// for each sample. Rounding never changes the order of two numbers, so no
    /// sample can have more than what comes out here, and nothing is lost.
    fn may_touch(
        batch: Value<Batch>,
        tile: Value<UInt2>,
        edges: [Value<Float4>; 3],
        lie: Expr<u32>,
        samples: &[Sample],
    ) -> Expr<bool> {
        let range = |of: fn(&Sample) -> f32| {
            let least = samples.iter().map(of).fold(f32::INFINITY, f32::min);
            let most = samples.iter().map(of).fold(f32::NEG_INFINITY, f32::max);
            (least, most + (Rasterizer::TILE - 1) as f32)
        };
        let ((left, right), (top, bottom)) = (range(|s| s.0), range(|s| s.1));
        let x = ((batch.tiles.x() + tile.x()) * Rasterizer::TILE).cast::<f32>();
        let y = ((batch.tiles.y() + tile.y()) * Rasterizer::TILE).cast::<f32>();
        let least = Self::clip(batch, x + left, y + bottom);
        let most = Self::clip(batch, x + right, y + top);
        let turned = (lie & Rasterizer::COUNTER_CLOCKWISE).compare(CompareOp::Ne, 0);
        let zero = 0.0f32.constant();
        (0..3).fold(true.constant(), |touches, edge| {
            let factors = Vector([0, 1, 2].map(|row| edges[row].0[edge]));
            let far = |axis: usize| {
                let grows = factors.0[axis].compare(CompareOp::Gt, zero);
                grows.compare(CompareOp::Ne, turned).select::<f32>(most.0[axis], least.0[axis])
            };
            let side = Rasterizer::side(float2(far(0), far(1)), factors);
            touches & !turned.select::<f32>(-side, side).compare(CompareOp::Lt, zero)
        })
    }

    /// Calls `body` with the number of every bit that is set in the word with
    /// this index, in order.
    fn each_bit(index: Expr<u32>, word: Expr<u32>, body: impl FnOnce(Expr<u32>)) {
        let left = Flow::variable(word);
        Flow::while_loop(
            || left.get().compare(CompareOp::Ne, 0),
            || {
                let bits = left.get();
                left.set(bits & (bits - 1));
                body(index * 32 + bits.trailing_zeros());
            },
        );
    }

    /// Draws a triangle to a pixel, and tells whether that changed it.
    #[allow(clippy::too_many_arguments)]
    fn shade_pixel(
        &self,
        batch: Value<Batch>,
        pixel: Value<UInt2>,
        inside: Expr<bool>,
        shape: [Value<Float4>; 4],
        lie: Expr<u32>,
        passed: View<u32>,
        first: Expr<u32>,
        samples: &[Sample],
        held: &[Vec<<Float4 as KernelType>::Place>],
        arguments: Option<Expr<u64>>,
    ) -> Expr<bool> {
        let zero = 0.0f32.constant();
        let has = |bit: u32| (lie & bit).compare(CompareOp::Ne, 0);
        let turned = has(Rasterizer::COUNTER_CLOCKWISE);
        let corner = float2(pixel.x().cast::<f32>(), pixel.y().cast::<f32>());
        // The weights of the corners at a place in the pixel, times w.
        let weigh = |(x, y): Sample| {
            let at = Self::clip(batch, corner.x() + x, corner.y() + y);
            [0, 1, 2].map(|edge| {
                let factors = Vector([0, 1, 2].map(|row| shape[row].0[edge]));
                let side = Rasterizer::side(at, factors);
                turned.select::<f32>(-side, side)
            })
        };
        let sum = |weights: [Expr<f32>; 3], values: [Expr<f32>; 3]| {
            weights[0] * values[0] + weights[1] * values[1] + weights[2] * values[2]
        };
        let (z, w) = (shape[0].w(), shape[3]);
        let z = [z, shape[1].w(), shape[2].w()];
        let w = [w.x(), w.y(), w.z()];
        // Measured from one corner, so that a triangle of one depth has just
        // this depth everywhere: other triangles are compared with it.
        let base = w[0].compare(CompareOp::Gt, zero).select::<f32>(z[0] / w[0], zero);
        let rest = [0, 1, 2].map(|i: usize| w[i].mul_add(-base, z[i]));
        let depth_at = |weights| base + sum(weights, rest) / sum(weights, w);

        let fragment = &self.fragment;
        let (block, interface) = Self::inline(|| FragmentContext::with(|| Self::describe(fragment, batch, arguments)));
        let test = self.state.draw.depth;
        let depths = self.state.depth.map(|_| &held[held.len() - 1]);
        let test_depth = |new: Expr<f32>, sample: usize| {
            let (Some(test), Some(depths)) = (test, depths) else { return true.constant() };
            let old = depths[sample].get().x();
            let op = match test.compare {
                DepthCompare::Always => return true.constant(),
                DepthCompare::Less => CompareOp::Lt,
                DepthCompare::LessOrEqual => CompareOp::Le,
                DepthCompare::Equal => CompareOp::Eq,
                DepthCompare::GreaterOrEqual => CompareOp::Ge,
                DepthCompare::Greater => CompareOp::Gt,
            };
            new.compare(op, old)
        };

        let covers = |weights: [Expr<f32>; 3]| {
            weights.into_iter().zip([1, 2, 4]).fold(inside, |hit, (weight, bit)| {
                hit & (weight.compare(CompareOp::Gt, zero) | (weight.compare(CompareOp::Eq, zero) & has(bit)))
            })
        };
        let weights: Vec<_> = samples.iter().map(|sample| weigh(*sample)).collect();
        let hits: Vec<_> = weights.iter().map(|weights| covers(*weights)).collect();
        let changed = Flow::variable(false.constant());
        let any = hits.iter().fold(false.constant(), |any, hit| any | *hit);
        // Most triangles of a tile miss most of its pixels, and those behind
        // others need no colour.
        Flow::if_then(Subgroup::any(any), || {
            let mut center = None;
            let mut covered = Vec::new();
            for (index, (weights, hit)) in weights.into_iter().zip(hits).enumerate() {
                let mut hit = hit;
                let depth = depth_at(weights);
                hit = hit & depth.compare(CompareOp::Ge, zero) & depth.compare(CompareOp::Le, 1.0f32.constant());
                if interface.depth.is_none() {
                    hit = hit & test_depth(depth, index);
                }
                if samples.len() == 1 {
                    center = Some(weights);
                }
                covered.push((hit, depth));
            }
            let any = covered.iter().fold(false.constant(), |any, (hit, _)| any | *hit);
            Flow::if_then(Subgroup::any(any), || {
                let weights = center.unwrap_or_else(|| weigh((0.5, 0.5)));
                // A square of four pixels that the triangle misses runs only because others
                // in the subgroup do. Beyond the triangle values grow without a limit, so
                // that a loop which counts up to one might never end: it gets those of a
                // corner. In a square that is hit, pixels beside the triangle need theirs for
                // derivatives, as everywhere.
                let lane = Subgroup::lane();
                let own = any.select::<u32>(1u32.constant(), 0u32.constant());
                let pair = own | Subgroup::shuffle(own, lane ^ 1);
                let square = (pair | Subgroup::shuffle(pair, lane ^ 2)).compare(CompareOp::Ne, 0);
                let corner_only = [1.0f32, 0.0, 0.0];
                let weights = [0, 1, 2].map(|i: usize| square.select::<f32>(weights[i], corner_only[i]));
                let whole = weights[0] + weights[1] + weights[2];
                for (n, (id, varying)) in (0u32..).zip(&interface.varyings) {
                    let value = |corner: u32| passed.at(first + corner * self.varyings + n).get();
                    if varying.scalar.is_float() {
                        // What is the same at all corners stays the same.
                        let [a, b, c] = [0, 1, 2].map(|corner| value(corner).bitcast::<f32>());
                        let change = weights[1] * (b - a) + weights[2] * (c - a);
                        Self::store(*id, (a + change / whole).id());
                    } else {
                        let value = value(0).id();
                        Self::store(*id, Builder::with(|b| b.bitcast(value, varying.scalar)));
                    }
                }
                if let Some(place) = interface.fragment_position {
                    let divisor = whole / sum(weights, w);
                    let position = [corner.x() + 0.5, corner.y() + 0.5, depth_at(weights), divisor];
                    place.into_iter().zip(position).for_each(|(id, value)| Self::store(id, value.id()));
                }
                if let Some(id) = interface.front_facing {
                    Self::store(id, turned.id());
                }
                if let Some(id) = interface.depth {
                    Self::store(id, depth_at(weights).id());
                }
                let gone = Flow::variable(false.constant());
                Self::push(Self::without_discard(block, gone));
                let colors: Vec<Value<Float4>> = interface
                    .colors
                    .iter()
                    .map(|color| Vector(color.map(|id| Expr::new(Self::load(id, Scalar::F32)))))
                    .collect();
                let given = interface.depth.map(|id| {
                    let depth = Expr::<f32>::new(Self::load(id, Scalar::F32));
                    depth.max(0.0).min(1.0)
                });
                for (sample, (hit, depth)) in covered.into_iter().enumerate() {
                    let mut passes = hit & !gone.get();
                    if let (Some(given), Some(id)) = (given, interface.depth) {
                        // What is no number is no depth.
                        let depth = Expr::<f32>::new(Self::load(id, Scalar::F32));
                        passes = passes & (depth.compare(CompareOp::Ge, zero) | depth.compare(CompareOp::Lt, zero));
                        passes = passes & test_depth(given, sample);
                    }
                    for ((color, held), format) in colors.iter().zip(held).zip(&self.state.colors) {
                        let old = held[sample].get();
                        let limited =
                            |color: Value<Float4>| if format.is_unorm() { color.clamp(0.0, 1.0) } else { color };
                        let blend = self.state.draw.blend;
                        let new = limited(Self::blend(blend, limited(*color), old));
                        // The next triangle meets what a target can hold.
                        let new = if blend == Blend::Replace { new } else { Texels::round(*format, new) };
                        held[sample].set(passes.select::<Float4>(new, old));
                    }
                    if let (Some(depths), true) = (depths, test.is_some_and(|test| test.write)) {
                        let old = depths[sample].get();
                        let new = given.unwrap_or(depth);
                        depths[sample].set(passes.select::<Float4>(float4(new, 0.0, 0.0, 1.0), old));
                    }
                    changed.set(changed.get() | passes);
                }
            });
        });
        changed.get()
    }

    fn blend(blend: Blend, new: Value<Float4>, old: Value<Float4>) -> Value<Float4> {
        let Some((source, target)) = blend.factors() else { return new };
        let one = 1.0f32.constant();
        let scaled = |color: Value<Float4>, factor: BlendFactor| match factor {
            BlendFactor::Zero => None,
            BlendFactor::One => Some(color),
            BlendFactor::SourceColor => Some(color * new),
            BlendFactor::OneMinusSourceColor => Some(color * (Float4::splat(1.0).constant() - new)),
            BlendFactor::SourceAlpha => Some(color * new.w()),
            BlendFactor::OneMinusSourceAlpha => Some(color * (one - new.w())),
            BlendFactor::TargetColor => Some(color * old),
            BlendFactor::OneMinusTargetColor => Some(color * (Float4::splat(1.0).constant() - old)),
            BlendFactor::TargetAlpha => Some(color * old.w()),
            BlendFactor::OneMinusTargetAlpha => Some(color * (one - old.w())),
        };
        match (scaled(new, source), scaled(old, target)) {
            (Some(new), Some(old)) => new + old,
            (Some(color), None) | (None, Some(color)) => color,
            (None, None) => Float4::splat(0.0).constant(),
        }
    }

    /// Makes `Discard` set a variable.
    fn without_discard(block: Vec<Statement>, gone: <bool as KernelType>::Place) -> Vec<Statement> {
        let crate::kernel::PlaceRoot::Local { first, .. } = gone.base().root else { return block };
        let yes = Builder::with(|b| b.constant(crate::ir::Constant::bool(true)));
        fn replace(block: Vec<Statement>, id: LocalID, value: crate::ir::ValueID) -> Vec<Statement> {
            let map = |statement| match statement {
                Statement::Discard => Statement::StoreLocal { id, index: None, value },
                Statement::If { condition, then, otherwise } => Statement::If {
                    condition,
                    then: replace(then, id, value),
                    otherwise: replace(otherwise, id, value),
                },
                Statement::For { index, start, end, body } => {
                    Statement::For { index, start, end, body: replace(body, id, value) }
                }
                Statement::While { head, condition, body } => {
                    Statement::While { head: replace(head, id, value), condition, body: replace(body, id, value) }
                }
                other => other,
            };
            block.into_iter().map(map).collect()
        }
        replace(block, first, yes)
    }
}
