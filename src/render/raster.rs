//! Rasterization with kernels, for devices without hardware for it.

mod program;

use crate::backend::{Allocation, Resource};
use crate::buffer::Buffer;
use crate::commands::{Commands, Dispatch};
use crate::device::{BackendKind, Device};
use crate::error::{Error, Result};
use crate::ir::{Access, CompareOp, Stage};
use crate::kernel::{
    Element, Expr, Float2, Float3, Float4, Global, KernelType, Language, Shader, UInt2, UInt4, Value, Vector, float2,
    float3, uint2,
};
use crate::program::Invocation;
use crate::render::{ColorAttachment, Cull, Load, PipelineState, Recorded, Topology, Vertices};
use crate::texture::{Texels, TextureDescriptor, TextureMemory, TextureStorage};
use bytemuck::Zeroable;
use mibri_macros::{function, kernel};
use program::{Batch, Member, Program, Source, Target};
use std::collections::HashMap;
use std::sync::Arc;

/// Draws triangles with compute kernels, for devices without render pipelines.
///
/// A draw is done in batches of two kernels. The first runs the vertex shader
/// for the corners of each triangle and marks the triangle in the masks of the
/// columns and rows of tiles of 8x8 pixels it may touch. The second has a
/// workgroup per tile. One subgroup looks for the triangles that both the
/// tile's column and its row have, and that no edge keeps out of the tile. All
/// invocations then go through them in order, together, so that four lanes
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

/// A place in a multisampled pixel.
type Sample = (f32, f32);

impl Rasterizer {
    /// Pixels along a side of a tile.
    const TILE: u32 = 8;
    /// Triangles that a tile finds before it draws them, at most.
    const FOUND: u32 = 2 * Self::SUMMARY;
    /// Triangles in a word of a summary.
    const SUMMARY: u32 = 1024;
    /// Draws of at most so many triangles are done together with others like
    /// them, up to so many in all.
    const SMALL: u32 = 1024;
    const TOGETHER: u32 = 1 << 15;
    /// The most draws that are done together, as each has arguments.
    const MEMBERS: usize = 1 << 12;
    /// Triangles are taken in multiples of this.
    const STEP: u32 = 1024;
    /// Bits in the word that says how a triangle lies: which of its edges
    /// own the samples right on them, and whether it goes counter-clockwise.
    const COUNTER_CLOCKWISE: u32 = 8;
    /// Rows the shape of a triangle takes: the factors of the three edges for
    /// x, for y and without any, each with a corner's z after them, and the
    /// corners' w.
    const ROWS: u32 = 4;
    /// Texels that a workgroup clears on a processor.
    const CLEARED: u32 = 256;
    /// Numbers that `measure` gives.
    const EXTENT: u32 = 5;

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
                Self::clear(device, commands, &color.texture, color.level, color.layer, value)?;
            }
        }
        if let Some((texture, Load::Clear(value))) = depth {
            Self::clear(device, commands, texture, 0, 0, [*value, 0.0, 0.0, 0.0])?;
        }
        let mut targets = Vec::new();
        for color in colors {
            targets.push(Self::target(&color.texture, color.level, color.layer)?);
        }
        if let Some((texture, _)) = depth {
            targets.push(Self::target(texture, 0, 0)?);
        }
        let mut scratch = Scratch::default();
        let mut draws = draws.into_iter().peekable();
        while let Some(first) = draws.next() {
            let mut count = Self::small(&first.1);
            let most = match count {
                Some(_) => {
                    let varyings = device.pair(&first.1.vertex, &first.1.fragment, &first.0)?.varyings;
                    let whole = Batch::over(size, [0, 0, size[0], size[1]]);
                    Self::most(device, &whole, varyings).min(Self::TOGETHER)
                }
                None => 0,
            };
            let mut group = vec![first];
            while let Some(sum) = count
                && let Some(next) = draws.peek()
                && let Some(more) = Self::small(&next.1).filter(|more| sum + more <= most)
                && group.len() < Self::MEMBERS
                && Self::fit_together(&group[0], next)
            {
                count = Some(sum + more);
                group.extend(draws.next());
            }
            if group.len() > 1 {
                Self::draw_together(device, commands, size, samples, &targets, group, &mut scratch)?;
            } else if let Some((state, draw)) = group.pop() {
                Self::draw(device, commands, size, samples, &targets, state, draw, &mut scratch)?;
            }
        }
        for color in colors {
            if let Some(resolve) = &color.resolve {
                Self::resolve(commands, color, samples, resolve)?;
            }
        }
        Ok(())
    }

    /// How many triangles a draw has, if it is worth to be done together with
    /// others.
    fn small(draw: &Recorded) -> Option<u32> {
        let (_, triangles) = Self::vertices(draw);
        let all = triangles as u64 * draw.instances.len() as u64;
        (all <= Self::SMALL as u64).then_some(all as u32)
    }

    /// Whether two draws only differ in what is in a [`Member`] and in the
    /// arguments of their shaders.
    fn fit_together(a: &(PipelineState, Recorded), b: &(PipelineState, Recorded)) -> bool {
        let is_indexed = |draw: &Recorded| matches!(draw.vertices, Vertices::Indexed { .. });
        a.0 == b.0
            && a.1.vertex.is_like(&b.1.vertex)
            && a.1.fragment.is_like(&b.1.fragment)
            && is_indexed(&a.1) == is_indexed(&b.1)
    }

    /// The vertices of a draw, or their numbers, and the triangles they make.
    fn vertices(draw: &Recorded) -> (u32, u32) {
        let vertices = match &draw.vertices {
            Vertices::Range(range) => range.len() as u32,
            Vertices::Indexed { count, .. } => *count,
            // Refused when they were recorded, see `DeviceInfo::indirect_draws`.
            Vertices::Indirect { .. } | Vertices::IndexedIndirect { .. } => 0,
        };
        let triangles = match draw.state.topology {
            Topology::Triangles => vertices / 3,
            Topology::TriangleStrip => vertices.saturating_sub(2),
        };
        (vertices, triangles)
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

    /// The number of a sample among those of the target.
    #[function]
    fn number(width: u32, #[constant] samples: u32, x: u32, y: u32, sample: u32) -> u32 {
        (y * width + x) * samples + sample
    }

    /// Fills a level and layer with a colour.
    fn clear(
        device: &Device,
        commands: &mut Commands,
        texture: &TextureMemory,
        level: u32,
        layer: u32,
        value: [f32; 4],
    ) -> Result<()> {
        let TextureDescriptor { format, samples, .. } = texture.descriptor;
        let [width, height, _] = texture.descriptor.extent(level);
        let target = Self::target(texture, level, layer)?;
        // All samples are the same, so they count as pixels of a wider row.
        let index = move |target: &Value<Target>| Global::id().y() * (target.width * samples) + Global::id().x();
        let size = [width * samples, height];
        if !Self::repeats(device.info().backend) {
            let mut kernel = Invocation::new(Stage::Compute, "clear", concat!(module_path!(), "::clear"));
            kernel.constant(&(format, samples));
            Self::bind_target(&mut kernel, &target);
            kernel.data(&Vector(value));
            kernel.body(move || {
                let (target, color) = (Shader::argument::<Target>(), Shader::argument::<Float4>());
                Texels::encode_at(format, target.address, index(&target), color);
            });
            commands.dispatch(kernel, size)?;
            return Ok(());
        }

        let memory = device.scratch(size_of::<Float4>() as u64)?;
        let texel = Target { address: memory.address(), width: 1, padding: 0 };
        let mut kernel = Invocation::new(Stage::Compute, "encode", concat!(module_path!(), "::encode"));
        kernel.workgroup(1);
        kernel.constant(&format);
        Self::bind_target(&mut kernel, &(texel, memory.clone()));
        kernel.data(&Vector(value));
        kernel.body(move || {
            let (texel, color) = (Shader::argument::<Target>(), Shader::argument::<Float4>());
            Texels::encode(format, texel.address, color);
        });
        commands.dispatch(kernel, 1)?;

        let mut kernel = Invocation::new(Stage::Compute, "repeat", concat!(module_path!(), "::repeat"));
        // Rows, which processors write as whole vectors.
        kernel.workgroup(Self::CLEARED);
        kernel.constant(&(format, samples));
        Self::bind_target(&mut kernel, &target);
        kernel.data(&texel);
        kernel.resources.push((Resource::Memory { memory, range: None }, Access::Read));
        kernel.body(move || {
            let (target, texel) = (Shader::argument::<Target>(), Shader::argument::<Target>());
            Texels::repeat_at(format, texel.address, target.address, index(&target));
        });
        commands.dispatch(kernel, size)?;
        Ok(())
    }

    /// Whether a clear makes one texel first and then repeats it. To make each anew takes a
    /// processor many times as long as to write them, and a GPU less than to start another kernel.
    fn repeats(backend: BackendKind) -> bool {
        backend == BackendKind::CPU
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
                let index = Self::number(from.width, samples, id.x(), id.y(), sample);
                sum = sum + Texels::decode_at(format, from.address, index);
            }
            let index = Self::number(to.width, 1, id.x(), id.y(), 0);
            Texels::encode_at(format, to.address, index, sum * (1.0 / samples as f32));
        });
        commands.dispatch(kernel, [width, height])?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        device: &Device,
        commands: &mut Commands,
        size: [u32; 2],
        samples: u32,
        targets: &[(Target, Arc<dyn Allocation>)],
        state: PipelineState,
        draw: Recorded,
        scratch: &mut Scratch,
    ) -> Result<()> {
        let varyings = device.pair(&draw.vertex, &draw.fragment, &state)?.varyings;
        let (_, triangles) = Self::vertices(&draw);
        let (first, indices) = match &draw.vertices {
            Vertices::Range(range) => (range.start, None),
            Vertices::Indexed { memory, offset, count } => (0, Some((memory, *offset, *count))),
            Vertices::Indirect { .. } | Vertices::IndexedIndirect { .. } => return Ok(()),
        };
        if triangles == 0 {
            return Ok(());
        }
        if triangles > 1 << 30 {
            return Err(Error::Invalid("a draw of more than 2^30 triangles".to_owned()));
        }
        let [x, y, w, h] = draw.scissor;
        let area = Batch::over(size, [x, y, x + w, y + h]);
        let most = Self::most(device, &area, varyings);
        let all = triangles as u64 * draw.instances.len() as u64;
        if all.div_ceil(most as u64) > Commands::MOST_PARTS {
            return Err(Error::Invalid(format!("a draw of {all} triangles is too large")));
        }
        let (vertex, fragment) = (draw.vertex, draw.fragment);
        let program = Program { vertex, fragment, state, indexed: indices.is_some(), varyings, together: false };
        scratch.prepare(device, all.min(most as u64), &area, varyings)?;
        let mut done = 0;
        while done < all {
            let now = (all - done).min(most as u64) as u32;
            let batch = Batch {
                first: (done % triangles as u64) as u32,
                instance: draw.instances.start + (done / triangles as u64) as u32,
                triangles,
                vertex: first,
                ..area
            };
            let source = Source::Draw(indices);
            Self::step(device, commands, samples, targets, &program, batch.of(now), now, &source, scratch)?;
            done += now as u64;
        }
        Ok(())
    }

    /// Draws that [fit together](Self::fit_together), in one batch. A page or
    /// the interface of a game has thousands of small ones, and each batch looks
    /// at all tiles.
    fn draw_together(
        device: &Device,
        commands: &mut Commands,
        size: [u32; 2],
        samples: u32,
        targets: &[(Target, Arc<dyn Allocation>)],
        draws: Vec<(PipelineState, Recorded)>,
        scratch: &mut Scratch,
    ) -> Result<()> {
        let (mut owners, mut members, mut blocks) = (Vec::new(), Vec::new(), Vec::new());
        let mut resources: HashMap<(usize, Option<(u64, u64)>, Access), (Resource, Access)> = HashMap::new();
        let mut around = [u32::MAX, u32::MAX, 0, 0];
        let mut program = None;
        for (state, draw) in draws {
            let varyings = device.pair(&draw.vertex, &draw.fragment, &state)?.varyings;
            let (_, triangles) = Self::vertices(&draw);
            let (vertex, indices, count) = match &draw.vertices {
                Vertices::Range(range) => (range.start, 0, 0),
                Vertices::Indexed { memory, offset, count } => (0, memory.address() + offset, *count),
                Vertices::Indirect { .. } | Vertices::IndexedIndirect { .. } => continue,
            };
            let [x, y, w, h] = draw.scissor;
            let scissor = [x, y, x + w, y + h];
            around = std::array::from_fn(|i| if i < 2 { around[i].min(scissor[i]) } else { around[i].max(scissor[i]) });
            let first = owners.len() as u32;
            owners.resize(owners.len() + triangles as usize * draw.instances.len(), members.len() as u32);
            let instance = draw.instances.start;
            let scissor = Vector(scissor);
            let shaders = [&draw.vertex, &draw.fragment];
            // Where they start among all, until it is known where these are.
            let [vertex_arguments, fragment_arguments] = shaders.map(|shader| {
                let start = blocks.len() * size_of::<UInt4>();
                blocks.extend(shader.block().iter().copied().map(Vector));
                start as u64
            });
            let addresses = Member { indices, vertex_arguments, fragment_arguments, ..Member::zeroed() };
            members.push(Member { scissor, count, first, instance, triangles, vertex, ..addresses });
            for (resource, access) in shaders.into_iter().flat_map(|shader| &shader.resources) {
                let key = match resource {
                    Resource::Memory { memory, range } => (Arc::as_ptr(memory).cast::<()>() as usize, *range, *access),
                    // Devices without rendering hardware have no others.
                    Resource::Texture(_) | Resource::Sampler(_) => continue,
                };
                resources.entry(key).or_insert_with(|| (resource.clone(), *access));
            }
            program.get_or_insert_with(|| Program {
                vertex: draw.vertex,
                fragment: draw.fragment,
                state,
                indexed: matches!(draw.vertices, Vertices::Indexed { .. }),
                varyings,
                together: true,
            });
        }
        let now = owners.len() as u32;
        let (Some(program), 1..) = (program, now) else { return Ok(()) };
        let area = Batch::over(size, around);
        fn upload<T: Element>(device: &Device, commands: &mut Commands, list: &[T]) -> Result<Buffer<T>> {
            let memory = device.scratch(size_of_val(list) as u64)?;
            let buffer = Buffer::from_memory(device, memory, list.len());
            commands.write(&buffer, list)?;
            Ok(buffer)
        }
        let blocks = upload(device, commands, &blocks)?;
        for member in &mut members {
            member.vertex_arguments += blocks.pointer().address();
            member.fragment_arguments += blocks.pointer().address();
        }
        let source = Source::Draws {
            owners: upload(device, commands, &owners)?,
            members: upload(device, commands, &members)?,
            blocks,
            resources: resources.into_values().collect(),
        };
        scratch.prepare(device, now as u64, &area, program.varyings)?;
        Self::step(device, commands, samples, targets, &program, area.of(now), now, &source, scratch)
    }

    /// Bytes for each triangle besides its bits in the masks.
    fn record_size(varyings: u32) -> u64 {
        Self::ROWS as u64 * size_of::<Float4>() as u64 + 4 + 12 * varyings.max(1) as u64
    }

    /// The most triangles of a batch, by the memory they may take.
    fn most(device: &Device, area: &Batch, varyings: u32) -> u32 {
        let budget = device.raster_memory().min(1 << 31);
        // Of each mask a step takes a bit for a triangle, and a word before.
        let step = Self::STEP as u64 * Self::record_size(varyings) + area.masks() * (Self::STEP as u64 / 8 + 4);
        (budget / step).max(1) as u32 * Self::STEP
    }

    /// Draws `now` triangles.
    #[allow(clippy::too_many_arguments)]
    fn step(
        device: &Device,
        commands: &mut Commands,
        samples: u32,
        targets: &[(Target, Arc<dyn Allocation>)],
        program: &Program,
        batch: Batch,
        now: u32,
        source: &Source<'_>,
        scratch: &Scratch,
    ) -> Result<()> {
        let Scratch(Some([shapes, lies, passed, marks, extent])) = scratch else {
            return Err(Error::Invalid("no scratch memory".to_owned()));
        };
        let varyings = program.varyings;
        let bits = batch.masks() as u32 * (batch.words + batch.summaries);
        commands.fill_bytes(marks.clone(), 0, bits as u64 * 4, 0);

        // The shader with its arguments, or the arguments of all members.
        let include = |kernel: &mut Invocation, shader: &Invocation| match source {
            Source::Draw(_) => kernel.include(shader),
            Source::Draws { owners, members, blocks, resources } => {
                kernel.buffer(owners, Access::Read);
                kernel.buffer(members, Access::Read);
                kernel.uses(blocks, Access::Read);
                kernel.resources.extend(resources.iter().cloned());
                kernel.include_program(shader);
            }
        };
        let mut setup = Invocation::new(Stage::Compute, "setup", concat!(module_path!(), "::setup"));
        setup.constant(&(program.state.draw, samples, program.indexed, varyings, program.together));
        setup.data(&batch);
        setup.memory::<Float4>(shapes, now * Self::ROWS, Access::ReadWrite);
        setup.memory::<u32>(lies, now, Access::ReadWrite);
        setup.memory::<u32>(passed, now * 3 * varyings.max(1), Access::ReadWrite);
        setup.memory::<u32>(marks, bits, Access::ReadWrite);
        if let Source::Draw(Some((memory, offset, count))) = source {
            setup.memory_at::<u32>(memory, *offset, *count, Access::Read);
        }
        include(&mut setup, &program.vertex);
        let part = program.clone();
        setup.body(move || part.setup());
        commands.dispatch(setup, now)?;

        let extent = Self::narrows(device.info().backend)
            .then(|| Buffer::<u32>::from_memory(device, extent.clone(), Self::EXTENT as usize));
        if let Some(extent) = &extent {
            let marks = Buffer::from_memory(device, marks.clone(), bits as usize);
            commands.dispatch(Self::measure(batch, &marks, extent), 1)?;
        }

        let mut fill = Invocation::new(Stage::Compute, "fill", concat!(module_path!(), "::fill"));
        fill.constant(&(&program.state, varyings, program.together));
        fill.data(&batch);
        fill.memory::<Float4>(shapes, now * Self::ROWS, Access::Read);
        fill.memory::<u32>(lies, now, Access::Read);
        fill.memory::<u32>(passed, now * 3 * varyings.max(1), Access::Read);
        fill.memory::<u32>(marks, bits, Access::Read);
        if let Some(extent) = &extent {
            fill.buffer(extent, Access::Read);
        }
        for target in targets {
            Self::bind_target(&mut fill, target);
        }
        include(&mut fill, &program.fragment);
        let part = program.clone();
        fill.body(move || part.fill());
        let tiles = match extent {
            Some(extent) => Dispatch::Indirect(extent),
            None => Dispatch::Groups([batch.tiles.0[2], batch.tiles.0[3], 1]),
        };
        commands.dispatch(fill, tiles)?;
        Ok(())
    }

    /// Whether only the tiles between the outermost marks are filled. Their
    /// number is known when setup is done, which costs a processor nothing. The
    /// streams of CUDA and HIP would have to wait for it.
    fn narrows(backend: BackendKind) -> bool {
        backend == BackendKind::CPU
    }

    /// Finds the first and last marked column and row of tiles. `extent` gets
    /// the workgroups that fill what lies between, and the tile they start at.
    #[kernel(workgroup = 1)]
    fn measure(batch: Batch, masks: &[u32], extent: &mut [u32]) {
        let columns = Rasterizer::marked(masks, batch, 0, batch.tiles.z);
        let rows = Rasterizer::marked(masks, batch, batch.tiles.z, batch.tiles.w);
        extent[0] = columns.y;
        extent[1] = rows.y;
        extent[2] = 1;
        extent[3] = columns.x;
        extent[4] = rows.x;
    }

    /// The first marked one of `count` lines, and how many there are up to the
    /// last.
    #[function]
    fn marked(masks: &[u32], batch: Batch, start: u32, count: u32) -> UInt2 {
        let mut first = 0u32;
        while first < count && !Rasterizer::is_marked(masks, batch, start + first) {
            first += 1;
        }
        let mut end = count;
        while end > first && !Rasterizer::is_marked(masks, batch, start + end - 1) {
            end -= 1;
        }
        uint2(first, end - first)
    }

    /// Whether a column or row of tiles has any triangle.
    #[function]
    fn is_marked(masks: &[u32], batch: Batch, line: u32) -> bool {
        let base = line * (batch.words + batch.summaries);
        let mut bits = 0u32;
        for i in 0..batch.summaries {
            bits |= masks[base + i];
        }
        bits != 0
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

    /// Marks a triangle in the mask of a column or row of tiles.
    #[function]
    fn mark(masks: &mut [u32], batch: Batch, line: u32, triangle: u32) {
        let base = line * (batch.words + batch.summaries);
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
        scissor: UInt4,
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
        let low_limit = scissor.xy.cast::<i32>();
        let high_limit = scissor.zw.cast::<i32>() - 1;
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
            for x in from.x..to.x {
                Rasterizer::mark(masks, batch, x, triangle);
            }
            for y in from.y..to.y {
                Rasterizer::mark(masks, batch, batch.tiles.z + y, triangle);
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
/// how triangles lie, what vertex shaders pass on, masks, and the tiles to fill.
#[derive(Default)]
struct Scratch(Option<[Arc<dyn Allocation>; 5]>);

impl Scratch {
    /// Makes room for batches of up to `most` triangles.
    fn prepare(&mut self, device: &Device, most: u64, area: &Batch, varyings: u32) -> Result<()> {
        let words = most.div_ceil(32) + most.div_ceil(Rasterizer::SUMMARY as u64);
        let sizes = [
            most * Rasterizer::ROWS as u64 * size_of::<Float4>() as u64,
            most * 4,
            most * 12 * varyings.max(1) as u64,
            area.masks() * words * 4,
            Rasterizer::EXTENT as u64 * 4,
        ];
        // Only what is too small is replaced: work holds the old one until it
        // is done.
        let old = self.0.take().map(|memory| memory.map(Some)).unwrap_or_default();
        let mut memory = old.into_iter().zip(sizes).map(|(memory, size)| match memory {
            Some(memory) if memory.size() >= size => Ok(memory),
            _ => device.scratch(size),
        });
        let mut next = || memory.next().unwrap_or(Err(Error::OutOfMemory { bytes: 0 }));
        self.0 = Some([next()?, next()?, next()?, next()?, next()?]);
        Ok(())
    }
}
