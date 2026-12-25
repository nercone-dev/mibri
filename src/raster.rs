use crate::backend::{Allocation, Resource};
use crate::commands::{Commands, Dispatch};
use crate::device::Device;
use crate::error::{Error, Result};
use crate::ir::{Access, Builder, CompareOp, Interface, LocalID, Op, Scalar, Stage, Statement};
use crate::kernel::{
    Expr, Float2, Float3, Float4, Flow, FragmentContext, Global, Group, KernelType, Language, Local, Shader, Subgroup,
    UInt4, Variable, Vector, VertexContext, View, float2, float3, float4, uint2,
};
use crate::program::Invocation;
use crate::render::{Blend, ColorAttachment, Cull, DepthCompare, Load, PipelineState, Recorded, Topology, Vertices};
use crate::texels::Texels;
use crate::texture::{TextureDescriptor, TextureFormat, TextureMemory, TextureStorage};
use mibri_macros::function;
use std::sync::Arc;

type Value<T> = <T as KernelType>::Value;

/// Where a target's texels are, and how many a row has.
#[repr(C)]
#[derive(Clone, Copy, Debug, mibri_macros::KernelType)]
struct Target {
    address: u64,
    width: u32,
    padding: u32,
}

/// Some triangles of a draw.
#[repr(C)]
#[derive(Clone, Copy, Debug, mibri_macros::KernelType)]
struct Batch {
    /// Of the target, in pixels.
    size: Float2,
    /// The pixels that may change: from x and y up to, not including, z and w.
    scissor: UInt4,
    /// The first tile the scissor touches, and how many it does.
    tiles: UInt4,
    /// The number of the first triangle in its instance.
    first: u32,
    /// The instance of the first triangle.
    instance: u32,
    /// Triangles of an instance.
    triangles: u32,
    vertex: u32,
    /// Words of a tile's mask, and of the summary before it.
    words: u32,
    summaries: u32,
}

/// Draws triangles with compute kernels, for devices without render pipelines.
///
/// A draw is done in batches of two kernels. The first runs the vertex shader
/// for the corners of each triangle and marks the triangle in the mask of
/// every tile of 8x8 pixels it may touch, or in one mask for all tiles if
/// those are many. The second has a workgroup per tile. It goes through the
/// marked triangles in order, all invocations together, so that four lanes
/// always hold a square of pixels for the derivatives. Colours stay in
/// registers until the tile is done.
///
/// Triangles are not clipped: edge functions of homogeneous coordinates
/// ("Triangle Scan Conversion using 2D Homogeneous Coordinates", Olano and
/// Greer 1997) are right for corners behind the viewer, too. The first kernel
/// computes their factors from the clip-space corners as if with twice the
/// digits, so that edges stay where they are when corners are far away. The
/// triangles on both sides of an edge get exactly opposite factors: they never
/// both cover a sample and never leave one out.
pub(crate) struct Rasterizer;

/// A draw as the kernels see it.
#[derive(Clone)]
struct Program {
    vertex: Invocation,
    fragment: Invocation,
    state: PipelineState,
    indexed: bool,
    varyings: u32,
}

/// A place in a multisampled pixel.
type Sample = (f32, f32);

impl Rasterizer {
    /// Pixels along a side of a tile.
    const TILE: u32 = 8;
    /// Triangles that may touch more tiles are looked at by all.
    const MANY_TILES: u32 = 64;
    /// Triangles are taken in multiples of this.
    const STEP: u32 = 1024;
    /// Bits in the word that says how a triangle lies: which of its edges
    /// own the samples right on them, and whether it goes counter-clockwise.
    const COUNTER_CLOCKWISE: u32 = 8;
    /// Rows the shape of a triangle takes: the factors of the three edges for
    /// x, for y and without any, each with a corner's z after them, and the
    /// corners' w.
    const ROWS: u32 = 4;

    pub fn record(
        device: &Device,
        commands: &mut Commands,
        size: [u32; 2],
        samples: u32,
        colors: &[ColorAttachment],
        depth: &Option<(TextureMemory, Load<f32>)>,
        draws: Vec<(PipelineState, Recorded)>,
    ) -> Result<()> {
        for color in colors {
            if let Load::Clear(value) = color.load {
                Self::clear(commands, &color.texture, color.level, color.layer, value)?;
            }
        }
        if let Some((texture, Load::Clear(value))) = depth {
            Self::clear(commands, texture, 0, 0, [*value, 0.0, 0.0, 0.0])?;
        }
        let mut targets = Vec::new();
        for color in colors {
            targets.push(Self::target(&color.texture, color.level, color.layer)?);
        }
        if let Some((texture, _)) = depth {
            targets.push(Self::target(texture, 0, 0)?);
        }
        let mut scratch = Scratch::default();
        for (state, draw) in draws {
            Self::draw(device, commands, size, samples, &targets, state, draw, &mut scratch)?;
        }
        for color in colors {
            if let Some(resolve) = &color.resolve {
                Self::resolve(commands, color, samples, resolve)?;
            }
        }
        Ok(())
    }

    /// Where a level and layer of a texture is.
    fn target(texture: &TextureMemory, level: u32, layer: u32) -> Result<(Target, Arc<dyn Allocation>)> {
        let TextureStorage::Memory { texels, .. } = &texture.storage else {
            return Err(Error::Invalid("a texture of a device with rendering hardware".to_owned()));
        };
        let descriptor = &texture.descriptor;
        let [width, _, layers] = descriptor.extent(level);
        let layer = descriptor.level_size(level) / layers as u64 * layer as u64;
        let offset = Texels::layout(descriptor).1[level as usize] + layer;
        Ok((Target { address: texels.address() + offset, width, padding: 0 }, texels.clone()))
    }

    fn bind_target(invocation: &mut Invocation, target: &(Target, Arc<dyn Allocation>)) {
        invocation.data(&target.0);
        let resource = Resource::Memory { memory: target.1.clone(), range: None };
        invocation.resources.push((resource, Access::ReadWrite));
    }

    /// The address of a sample.
    #[function]
    fn texel(target: Target, #[constant] bytes: u32, #[constant] samples: u32, x: u32, y: u32, sample: u32) -> u64 {
        target.address
            + ((y as u64 * target.width as u64 + x as u64) * (samples as u64) + sample as u64) * (bytes as u64)
    }

    fn clear(commands: &mut Commands, texture: &TextureMemory, level: u32, layer: u32, value: [f32; 4]) -> Result<()> {
        let TextureDescriptor { format, samples, .. } = texture.descriptor;
        let [width, height, _] = texture.descriptor.extent(level);
        let mut kernel = Invocation::new(Stage::Compute, "clear", concat!(module_path!(), "::clear"));
        kernel.workgroup([8, 8]);
        kernel.constant(&(format, samples));
        Self::bind_target(&mut kernel, &Self::target(texture, level, layer)?);
        kernel.data(&Vector(value));
        kernel.body(move || {
            let (target, color) = (Shader::argument::<Target>(), Shader::argument::<Float4>());
            let id = Global::id();
            let address = Self::texel(target, format.size(), samples, id.x(), id.y(), id.z());
            Texels::encode(format, address, color);
        });
        commands.dispatch(kernel, [width, height, samples])?;
        Ok(())
    }

    fn resolve(commands: &mut Commands, color: &ColorAttachment, samples: u32, to: &TextureMemory) -> Result<()> {
        let format = to.descriptor.format;
        let [width, height, _] = to.descriptor.extent(0);
        let mut kernel = Invocation::new(Stage::Compute, "resolve", concat!(module_path!(), "::resolve"));
        kernel.workgroup([8, 8]);
        kernel.constant(&(format, samples));
        Self::bind_target(&mut kernel, &Self::target(&color.texture, color.level, color.layer)?);
        Self::bind_target(&mut kernel, &Self::target(to, 0, 0)?);
        kernel.body(move || {
            let (from, to) = (Shader::argument::<Target>(), Shader::argument::<Target>());
            let id = Global::id();
            let mut sum = Float4::splat(0.0).constant();
            for sample in 0..samples {
                let address = Self::texel(from, format.size(), samples, id.x(), id.y(), sample);
                sum = sum + Texels::decode_known(format, address);
            }
            let address = Self::texel(to, format.size(), 1, id.x(), id.y(), 0);
            Texels::encode(format, address, sum * (1.0 / samples as f32));
        });
        commands.dispatch(kernel, [width, height])?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        device: &Device,
        commands: &mut Commands,
        [width, height]: [u32; 2],
        samples: u32,
        targets: &[(Target, Arc<dyn Allocation>)],
        state: PipelineState,
        draw: Recorded,
        scratch: &mut Scratch,
    ) -> Result<()> {
        let varyings = device.varyings(&draw.vertex, &draw.fragment, &state)?;
        let (vertices, first, indices) = match &draw.vertices {
            Vertices::Range(range) => (range.len() as u32, range.start, None),
            Vertices::Indexed { memory, offset, count } => (*count, 0, Some((memory, *offset))),
        };
        let triangles = match state.draw.topology {
            Topology::Triangles => vertices / 3,
            Topology::TriangleStrip => vertices.saturating_sub(2),
        };
        if triangles == 0 {
            return Ok(());
        }
        if triangles > 1 << 30 {
            return Err(Error::Invalid("a draw of more than 2^30 triangles".to_owned()));
        }
        let [x, y, w, h] = draw.scissor;
        let start = [x / Self::TILE, y / Self::TILE];
        let count = [(x + w).div_ceil(Self::TILE) - start[0], (y + h).div_ceil(Self::TILE) - start[1]];
        // One mask more, for triangles that are looked at by all tiles.
        let masks = count[0] as u64 * count[1] as u64 + 1;
        let budget = device.raster_memory().min(1 << 31);
        let record = Self::ROWS as u64 * size_of::<Float4>() as u64 + 4 + 12 * varyings as u64;
        let by_masks = budget / (masks * 4) * 32 / 33 * 32;
        let most = (budget / record).min(by_masks) as u32 / Self::STEP * Self::STEP;
        let most = most.max(Self::STEP);

        let all = triangles as u64 * draw.instances.len() as u64;
        let program =
            Program { vertex: draw.vertex, fragment: draw.fragment, state, indexed: indices.is_some(), varyings };
        let largest = all.min(most as u64);
        let words = largest.div_ceil(32) + largest.div_ceil(1024);
        scratch.prepare(
            device,
            [largest * Self::ROWS as u64 * 16, largest * 4, largest * 12 * varyings.max(1) as u64, masks * words * 4],
        )?;
        let Scratch(Some([shapes, lies, passed, marks])) = &*scratch else {
            return Err(Error::Invalid("no scratch memory".to_owned()));
        };
        if all.div_ceil(most as u64) > Commands::MOST_PARTS {
            return Err(Error::Invalid(format!("a draw of {all} triangles is too large")));
        }
        let mut done = 0;
        while done < all {
            let now = (all - done).min(most as u64) as u32;
            let batch = Batch {
                size: Vector([width as f32, height as f32]),
                scissor: Vector([x, y, x + w, y + h]),
                tiles: Vector([start[0], start[1], count[0], count[1]]),
                first: (done % triangles as u64) as u32,
                instance: draw.instances.start + (done / triangles as u64) as u32,
                triangles,
                vertex: first,
                words: now.div_ceil(32),
                summaries: now.div_ceil(1024),
            };
            let bits = masks as u32 * (batch.words + batch.summaries);
            commands.fill_bytes(marks.clone(), 0, bits as u64 * 4, 0);

            let mut setup = Invocation::new(Stage::Compute, "setup", concat!(module_path!(), "::setup"));
            setup.constant(&(program.state.draw, samples, program.indexed, varyings));
            setup.data(&batch);
            setup.memory::<Float4>(shapes, now * Self::ROWS, Access::ReadWrite);
            setup.memory::<u32>(lies, now, Access::ReadWrite);
            setup.memory::<u32>(passed, now * 3 * varyings.max(1), Access::ReadWrite);
            setup.memory::<u32>(marks, bits, Access::ReadWrite);
            if let Some((memory, offset)) = indices {
                setup.memory_at::<u32>(memory, offset, vertices, Access::Read);
            }
            setup.include(&program.vertex);
            let part = program.clone();
            setup.body(move || part.setup());
            commands.dispatch(setup, now)?;

            let mut fill = Invocation::new(Stage::Compute, "fill", concat!(module_path!(), "::fill"));
            fill.constant(&(&program.state, varyings));
            fill.data(&batch);
            fill.memory::<Float4>(shapes, now * Self::ROWS, Access::Read);
            fill.memory::<u32>(lies, now, Access::Read);
            fill.memory::<u32>(passed, now * 3 * varyings.max(1), Access::Read);
            fill.memory::<u32>(marks, bits, Access::Read);
            for target in targets {
                Self::bind_target(&mut fill, target);
            }
            fill.include(&program.fragment);
            let part = program.clone();
            fill.body(move || part.fill());
            commands.dispatch(fill, Dispatch::Groups([count[0], count[1], 1]))?;
            done += now as u64;
        }
        Ok(())
    }

    /// Where samples are in a pixel, as everywhere with 1 or 4 of them.
    fn samples(count: u32) -> Vec<Sample> {
        match count {
            4 => vec![(0.375, 0.125), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875)],
            _ => vec![(0.5, 0.5)],
        }
    }

    /// `a * b - c * d` with hardly more error than one rounding. Exchanging
    /// the products gives exactly the negative.
    fn difference(a: Expr<f32>, b: Expr<f32>, c: Expr<f32>, d: Expr<f32>) -> Expr<f32> {
        Language::precise(|| {
            let (first, second) = (a * b, c * d);
            let (lost_first, lost_second) = (a.mul_add(b, -first), c.mul_add(d, -second));
            (first - second) + (lost_first - lost_second)
        })
    }

    /// The factors of an edge function for x, for y and without any. The edge
    /// the other way round gives exactly the negative.
    fn edge(a: Value<Float4>, b: Value<Float4>) -> Value<Float3> {
        float3(
            Self::difference(a.w(), b.y(), a.y(), b.w()),
            Self::difference(a.x(), b.w(), a.w(), b.x()),
            Self::difference(a.y(), b.x(), a.x(), b.y()),
        )
    }

    /// Twice the area between a point and an edge, times the corners' w: of
    /// one sign on one side of the edge, of the other on the other.
    fn side(at: Value<Float2>, edge: Value<Float3>) -> Expr<f32> {
        Language::precise(|| (edge.x() * at.x() + edge.y() * at.y()) + edge.z())
    }

    /// Whether samples right on an edge belong to the triangle that has the
    /// edge this way round, and not to the one that has it the other way.
    fn owns(edge: Value<Float3>) -> Expr<bool> {
        let zero = 0.0f32.constant();
        let (x, y) = (edge.x(), edge.y());
        x.compare(CompareOp::Gt, zero) | (x.compare(CompareOp::Eq, zero) & y.compare(CompareOp::Lt, zero))
    }

    /// A power of two that brings a number near 1. The factors of an edge stay
    /// the same but for their exponents.
    #[function]
    fn scale(size: f32) -> f32 {
        let exponent = (size.bitcast::<u32>() >> 23).clamp(1, 253);
        ((254 - exponent) << 23).bitcast::<f32>()
    }

    /// Marks a triangle in a tile's mask.
    #[function]
    fn mark(masks: &mut [u32], batch: Batch, tile: u32, triangle: u32) {
        let base = tile * (batch.words + batch.summaries);
        masks[base + batch.summaries + (triangle >> 5)].atomic_or(1u32 << (triangle & 31));
        masks[base + (triangle >> 10)].atomic_or(1u32 << ((triangle >> 5) & 31));
    }

    /// Where a corner is on the target, in pixels.
    #[function]
    fn pixels(batch: Batch, corner: Float4) -> Float2 {
        float2(corner.x / corner.w + 1.0, 1.0 - corner.y / corner.w) * (batch.size * 0.5)
    }

    /// Finds the tiles a triangle may touch. `lie` is what the word about the
    /// triangle says; nothing is marked if it cannot be seen.
    #[function]
    #[allow(clippy::too_many_arguments)]
    fn bin(
        #[constant] cull: Cull,
        #[constant] samples: u32,
        batch: Batch,
        masks: &mut [u32],
        triangle: u32,
        a: Float4,
        b: Float4,
        c: Float4,
        bc: Float3,
        ca: Float3,
        ab: Float3,
    ) -> u32 {
        // Near the triangle numbers are small, and the area precise.
        let near = float2(a.x / a.w, a.y / a.w);
        let usable = a.w != 0.0 && near.x.abs() < 1.0e6 && near.y.abs() < 1.0e6;
        let near = usable.select::<Float2>(near, float2(0.0, 0.0));
        let area =
            a.w * Rasterizer::side(near, bc) + b.w * Rasterizer::side(near, ca) + c.w * Rasterizer::side(near, ab);
        let front = area < 0.0;
        let mut visible = area.abs() > 0.0 && area.abs() < f32::INFINITY && (a.w > 0.0 || b.w > 0.0 || c.w > 0.0);
        visible = match cull {
            Cull::None => visible,
            Cull::Clockwise => visible & front,
            Cull::CounterClockwise => visible & !front,
        };
        let low_limit = batch.scissor.xy.cast::<i32>();
        let high_limit = batch.scissor.zw.cast::<i32>() - 1;
        let mut low = low_limit;
        let mut high = high_limit;
        if a.w > 0.0 && b.w > 0.0 && c.w > 0.0 {
            let p = Rasterizer::pixels(batch, a);
            let q = Rasterizer::pixels(batch, b);
            let r = Rasterizer::pixels(batch, c);
            let (least, most) = (p.min(q).min(r), p.max(q).max(r));
            // With one sample only the centres of pixels count. A little more
            // is allowed for rounding.
            let inner = if samples == 1 { 0.49 } else { -0.01 };
            low = (least + inner).floor().cast::<i32>().max(low_limit);
            high = (most - inner).floor().cast::<i32>().min(high_limit);
        }
        visible = visible && low.x <= high.x && low.y <= high.y;
        if visible {
            let from = (low.cast::<u32>() / Rasterizer::TILE) - batch.tiles.xy;
            let to = (high.cast::<u32>() / Rasterizer::TILE) - batch.tiles.xy + 1;
            if (to.x - from.x) * (to.y - from.y) > Rasterizer::MANY_TILES {
                Rasterizer::mark(masks, batch, batch.tiles.z * batch.tiles.w, triangle);
            } else {
                for y in from.y..to.y {
                    for x in from.x..to.x {
                        Rasterizer::mark(masks, batch, y * batch.tiles.z + x, triangle);
                    }
                }
            }
        }
        let sides = Rasterizer::owns(bc).select::<u32>(1, 0)
            | Rasterizer::owns(ca).select::<u32>(2, 0)
            | Rasterizer::owns(ab).select::<u32>(4, 0);
        // Seen from the other side, the edges run the other way.
        front.select::<u32>((sides ^ 7) | Rasterizer::COUNTER_CLOCKWISE, sides)
    }
}

/// Memory between the two kernels, shared by the draws of a pass: shapes,
/// how triangles lie, what vertex shaders pass on, and masks.
#[derive(Default)]
struct Scratch(Option<[Arc<dyn Allocation>; 4]>);

impl Scratch {
    fn prepare(&mut self, device: &Device, sizes: [u64; 4]) -> Result<()> {
        if self.0.as_ref().is_some_and(|memory| memory.iter().zip(sizes).all(|(m, size)| m.size() >= size)) {
            return Ok(());
        }
        let [a, b, c, d] = sizes.map(|size| device.scratch(size));
        self.0 = Some([a?, b?, c?, d?]);
        Ok(())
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
            let block = b.contain_exits(block);
            (block, std::mem::take(b.interface()))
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
    fn setup(&self) {
        let batch = Shader::argument::<Batch>();
        let shapes = View::<Float4>::parameter(Access::ReadWrite);
        let lies = View::<u32>::parameter(Access::ReadWrite);
        let passed = View::<u32>::parameter(Access::ReadWrite);
        let masks = View::<u32>::parameter(Access::ReadWrite);
        let indices = self.indexed.then(|| View::<u32>::parameter(Access::Read));
        let id = Global::id().x();
        let order = batch.first + id;
        let instance = batch.instance + order / batch.triangles;
        let number = order % batch.triangles;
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
            let vertex = match indices {
                Some(indices) => indices.at(place).get(),
                None => batch.vertex + place,
            };
            corners.at(corner).set(self.shade_vertex(vertex, instance, passed, (id * 3 + corner) * self.varyings));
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
        lies.at(id).set(Rasterizer::bin(cull, samples, batch, masks, id, a, b, c, bc, ca, ab));
    }

    fn shade_vertex(
        &self,
        vertex: Expr<u32>,
        instance: Expr<u32>,
        passed: View<u32>,
        first: Expr<u32>,
    ) -> Value<Float4> {
        let [number, copy] = [vertex, instance].map(|value| {
            let id = Builder::with(|b| b.local(Scalar::U32, None));
            Self::store(id, value.id());
            id
        });
        let (block, interface) = Self::inline(|| VertexContext::with(number, copy, || self.vertex.describe()));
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
    fn fill(&self) {
        let batch = Shader::argument::<Batch>();
        let shapes = View::<Float4>::parameter(Access::Read);
        let lies = View::<u32>::parameter(Access::Read);
        let passed = View::<u32>::parameter(Access::Read);
        let masks = View::<u32>::parameter(Access::Read);
        let formats: Vec<TextureFormat> = self.state.colors.iter().copied().chain(self.state.depth).collect();
        let targets: Vec<_> = formats.iter().map(|_| Shader::argument::<Target>()).collect();
        let samples = Rasterizer::samples(self.state.samples);

        // The bits of the number take turns for x and y, so that the lowest
        // two choose the pixel of a square of four.
        let local = Local::index();
        let bit = |from: u32, to: u32| ((local >> from) & 1) << to;
        let x = bit(0, 0) | bit(2, 1) | bit(4, 2);
        let y = bit(1, 0) | bit(3, 1) | bit(5, 2);
        let tile = Group::id();
        let x = (batch.tiles.x() + tile.x()) * Rasterizer::TILE + x;
        let y = (batch.tiles.y() + tile.y()) * Rasterizer::TILE + y;
        let less = |a: Expr<u32>, b: Expr<u32>| a.compare(CompareOp::Lt, b);
        let scissor = batch.scissor;
        let inside = !less(x, scissor.x()) & !less(y, scissor.y()) & less(x, scissor.z()) & less(y, scissor.w());
        let pixel = uint2(x, y);

        let size = batch.words + batch.summaries;
        let own = (tile.y() * batch.tiles.z() + tile.x()) * size;
        let common = batch.tiles.z() * batch.tiles.w() * size;
        let mask = |word: Expr<u32>| masks.at(own + word).get() | masks.at(common + word).get();

        let busy = Flow::variable(0u32.constant());
        Flow::for_each(Flow::range::<u32>(0, batch.summaries), |word: Expr<u32>| busy.set(busy.get() | mask(word)));
        Flow::if_then(busy.get().compare(CompareOp::Ne, 0), || {
            let address = |target: usize, sample: usize| {
                let (bytes, count) = (formats[target].size(), samples.len() as u32);
                Rasterizer::texel(targets[target], bytes, count, x, y, sample as u32)
            };
            // What each target holds, sample by sample.
            let held: Vec<Vec<_>> = (0..formats.len())
                .map(|_| samples.iter().map(|_| Flow::variable(Float4::splat(0.0).constant())).collect())
                .collect();
            // Depth comes last. Without a test nobody asks for it.
            let test = self.state.draw.depth;
            let colors = self.state.colors.len();
            let read = if test.is_some() { formats.len() } else { colors };
            let written = if test.is_some_and(|test| test.write) { formats.len() } else { colors };
            Flow::if_then(inside, || {
                for (target, held) in held.iter().enumerate().take(read) {
                    for (sample, held) in held.iter().enumerate() {
                        held.set(Texels::decode_known(formats[target], address(target, sample)));
                    }
                }
            });
            let touched = Flow::variable(false.constant());
            Self::each_bit(Flow::range::<u32>(0, batch.summaries), mask, |word| {
                let range = Flow::range::<u32>(word, word + 1);
                Self::each_bit(
                    range,
                    |word| mask(batch.summaries + word),
                    |triangle| {
                        let shape = [0, 1, 2, 3].map(|row| shapes.at(triangle * Rasterizer::ROWS + row).get());
                        let lie = lies.at(triangle).get();
                        let first = triangle * 3 * self.varyings;
                        let passes = self.shade_pixel(batch, pixel, inside, shape, lie, passed, first, &samples, &held);
                        touched.set(touched.get() | passes);
                    },
                );
            });
            Flow::if_then(touched.get(), || {
                for (target, held) in held.iter().enumerate().take(written) {
                    for (sample, held) in held.iter().enumerate() {
                        Texels::encode(formats[target], address(target, sample), held.get());
                    }
                }
            });
        });
    }

    /// Calls `body` with the number of every bit that is set in the words of a
    /// range, in order. Every invocation has to find the same words.
    fn each_bit(
        words: crate::kernel::KernelRange<u32>,
        word: impl Fn(Expr<u32>) -> Expr<u32>,
        body: impl FnOnce(Expr<u32>),
    ) {
        Flow::for_each(words, |index: Expr<u32>| {
            let left = Flow::variable(word(index));
            Flow::while_loop(
                || left.get().compare(CompareOp::Ne, 0),
                || {
                    let bits = left.get();
                    left.set(bits & (bits - 1));
                    body(index * 32 + bits.trailing_zeros());
                },
            );
        });
    }

    /// Draws a triangle to a pixel, and tells whether that changed it.
    #[allow(clippy::too_many_arguments)]
    fn shade_pixel(
        &self,
        batch: Value<Batch>,
        pixel: Value<crate::kernel::UInt2>,
        inside: Expr<bool>,
        shape: [Value<Float4>; 4],
        lie: Expr<u32>,
        passed: View<u32>,
        first: Expr<u32>,
        samples: &[Sample],
        held: &[Vec<<Float4 as KernelType>::Place>],
    ) -> Expr<bool> {
        let zero = 0.0f32.constant();
        let has = |bit: u32| (lie & bit).compare(CompareOp::Ne, 0);
        let turned = has(Rasterizer::COUNTER_CLOCKWISE);
        let corner = float2(pixel.x().cast::<f32>(), pixel.y().cast::<f32>());
        // The weights of the corners at a place in the pixel, times w.
        let weigh = |(x, y): Sample| {
            let at = float2(
                (corner.x() + x) * 2.0 / batch.size.x() - 1.0,
                Expr::from(1.0) - (corner.y() + y) * 2.0 / batch.size.y(),
            );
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
        let depth_at = |weights| sum(weights, z) / sum(weights, w);

        let fragment = &self.fragment;
        let (block, interface) = Self::inline(|| FragmentContext::with(|| fragment.describe()));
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

        let mut center = None;
        let mut covered = Vec::new();
        for (index, sample) in samples.iter().enumerate() {
            let weights = weigh(*sample);
            let mut hit = inside;
            for (weight, bit) in weights.into_iter().zip([1, 2, 4]) {
                hit = hit & (weight.compare(CompareOp::Gt, zero) | (weight.compare(CompareOp::Eq, zero) & has(bit)));
            }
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
        let changed = Flow::variable(false.constant());
        Flow::if_then(Subgroup::any(any), || {
            let weights = center.unwrap_or_else(|| weigh((0.5, 0.5)));
            let whole = weights[0] + weights[1] + weights[2];
            for (n, (id, varying)) in (0u32..).zip(&interface.varyings) {
                let value = |corner: u32| passed.at(first + corner * self.varyings + n).get();
                if varying.scalar.is_float() {
                    let values = [0, 1, 2].map(|corner| value(corner).bitcast::<f32>());
                    Self::store(*id, (sum(weights, values) / whole).id());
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
                if let Some(given) = given {
                    passes = passes & test_depth(given, sample);
                }
                for ((color, held), format) in colors.iter().zip(held).zip(&self.state.colors) {
                    let old = held[sample].get();
                    let limited = |color: Value<Float4>| if format.is_unorm() { color.clamp(0.0, 1.0) } else { color };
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
        changed.get()
    }

    fn blend(blend: Blend, new: Value<Float4>, old: Value<Float4>) -> Value<Float4> {
        match blend {
            Blend::Replace => new,
            Blend::Over => new + old * (1.0f32.constant() - new.w()),
            Blend::Add => new + old,
            Blend::Multiply => new * old,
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
