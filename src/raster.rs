use crate::backend::{Allocation, Resource};
use crate::buffer::Buffer;
use crate::commands::{Commands, Dispatch};
use crate::device::{BackendKind, Device};
use crate::error::{Error, Result};
use crate::ir::{Access, Builder, CompareOp, Interface, LocalID, Op, Scalar, Stage, Statement};
use crate::kernel::{
    Element, Expr, Float2, Float3, Float4, Flow, FragmentContext, Global, Group, KernelType, Language, Local, Pointer,
    Shader, Subgroup, UInt2, UInt4, Variable, Vector, VertexContext, View, float2, float3, float4, uint2,
};
use crate::program::Invocation;
use crate::render::{
    Blend, BlendFactor, ColorAttachment, Cull, DepthCompare, Load, PipelineState, Recorded, Topology, Vertices,
};
use crate::texels::Texels;
use crate::texture::{TextureDescriptor, TextureFormat, TextureMemory, TextureStorage};
use bytemuck::Zeroable;
use mibri_macros::{function, kernel};
use std::collections::HashMap;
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
    /// Words of a mask, and of the summary before it.
    words: u32,
    summaries: u32,
}

impl Batch {
    /// The tiles that a rectangle from x and y up to z and w touches, without
    /// any triangles yet.
    fn over([width, height]: [u32; 2], scissor: [u32; 4]) -> Self {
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
    fn of(self, triangles: u32) -> Self {
        Self { words: triangles.div_ceil(32), summaries: triangles.div_ceil(Rasterizer::SUMMARY), ..self }
    }

    /// One for each column and each row of tiles.
    fn masks(&self) -> u64 {
        self.tiles.0[2] as u64 + self.tiles.0[3] as u64
    }
}

/// A draw among others that are done together.
#[repr(C)]
#[derive(Clone, Copy, Debug, mibri_macros::KernelType)]
struct Member {
    /// As in [`Batch`].
    scissor: UInt4,
    /// The numbers of the vertices, if the draws have any.
    indices: u64,
    /// The argument blocks of its shaders.
    vertex_arguments: u64,
    fragment_arguments: u64,
    count: u32,
    /// The number of its first triangle among all.
    first: u32,
    instance: u32,
    /// Triangles of an instance.
    triangles: u32,
    vertex: u32,
    padding: u32,
}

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

/// A draw as the kernels see it.
#[derive(Clone)]
struct Program {
    vertex: Invocation,
    fragment: Invocation,
    state: PipelineState,
    indexed: bool,
    varyings: u32,
    /// Whether it draws several [`Member`]s.
    together: bool,
}

/// What a batch draws.
enum Source<'a> {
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
        let mut draws = draws.into_iter().peekable();
        while let Some(first) = draws.next() {
            let mut count = Self::small(&first.1);
            let most = match count {
                Some(_) => {
                    let varyings = device.varyings(&first.1.vertex, &first.1.fragment, &first.0)?;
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

    fn clear(commands: &mut Commands, texture: &TextureMemory, level: u32, layer: u32, value: [f32; 4]) -> Result<()> {
        let TextureDescriptor { format, samples, .. } = texture.descriptor;
        let [width, height, _] = texture.descriptor.extent(level);
        let mut kernel = Invocation::new(Stage::Compute, "clear", concat!(module_path!(), "::clear"));
        // Rows, which processors write as whole vectors.
        kernel.workgroup(64);
        kernel.constant(&(format, samples));
        Self::bind_target(&mut kernel, &Self::target(texture, level, layer)?);
        kernel.data(&Vector(value));
        kernel.body(move || {
            let (target, color) = (Shader::argument::<Target>(), Shader::argument::<Float4>());
            let id = Global::id();
            // All samples are the same, so they count as pixels of a wider row.
            Texels::encode_at(format, target.address, id.y() * (target.width * samples) + id.x(), color);
        });
        commands.dispatch(kernel, [width * samples, height])?;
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
        let varyings = device.varyings(&draw.vertex, &draw.fragment, &state)?;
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
            let varyings = device.varyings(&draw.vertex, &draw.fragment, &state)?;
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
                blocks.extend(shader.block().into_iter().map(Vector));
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
    fn fill(&self) {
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
        let read = if test.is_some() { formats.len() } else { colors };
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
                        for (target, held) in held.iter().enumerate().take(read) {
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
