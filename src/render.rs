use crate::backend::{Allocation, Command, Program, Resource};
use crate::buffer::Buffer;
use crate::commands::Commands;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::ir::{Access, Kernel, Stage, TextureModel};
use crate::kernel::{Element, Global};
use crate::program::{Arguments, Invocation};
use crate::raster::Rasterizer;
use crate::texture::{Texture, TextureFormat, TextureMemory};
use mibri_macros::kernel;
use std::ops::Range;
use std::sync::Arc;

/// What a target holds when a pass starts.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Load<T> {
    /// This colour or depth in every pixel.
    Clear(T),
    /// What it held before.
    Keep,
}

/// What becomes of a target after a pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Store {
    /// It holds what was drawn.
    #[default]
    Keep,
    /// Nobody needs it any more, and what it holds is undefined. GPUs that draw in tiles, as those of
    /// Apple and of phones do, then never write it to memory.
    Discard,
}

/// A level and layer of a texture that a pass draws to.
#[derive(Clone, Copy, Debug)]
pub struct ColorTarget<'a> {
    /// The texture.
    pub texture: &'a Texture,
    /// The mip level.
    pub level: u32,
    /// The layer, or the side of a cube.
    pub layer: u32,
    /// What it holds when the pass starts.
    pub load: Load<[f32; 4]>,
    /// Gets the average of each pixel's samples after the pass.
    pub resolve: Option<&'a Texture>,
    /// What becomes of the texture itself after the pass.
    pub store: Store,
}

impl<'a> ColorTarget<'a> {
    /// The first level and layer of a texture.
    pub const fn new(texture: &'a Texture, load: Load<[f32; 4]>) -> Self {
        Self { texture, level: 0, layer: 0, load, resolve: None, store: Store::Keep }
    }

    /// Another mip level.
    pub const fn level(self, level: u32) -> Self {
        Self { level, ..self }
    }

    /// Another layer, or side of a cube.
    pub const fn layer(self, layer: u32) -> Self {
        Self { layer, ..self }
    }

    /// Averages the samples of each pixel into `texture` after the pass.
    pub const fn resolve(self, texture: &'a Texture) -> Self {
        Self { resolve: Some(texture), ..self }
    }

    /// Says that nobody needs the texture itself after the pass, as when its samples were
    /// averaged into another one.
    pub const fn discard(self) -> Self {
        Self { store: Store::Discard, ..self }
    }
}

/// What a pass draws to.
#[derive(Clone, Default, Debug)]
pub struct Targets<'a> {
    colors: Vec<ColorTarget<'a>>,
    depth: Option<(&'a Texture, Load<f32>)>,
    depth_store: Store,
    /// `resolve` was called before there was a colour target.
    misplaced: bool,
}

impl<'a> Targets<'a> {
    /// One texture.
    pub fn new(texture: &'a Texture, load: Load<[f32; 4]>) -> Self {
        Self::default().color(ColorTarget::new(texture, load))
    }

    /// Adds a target for the next colour the fragment shader gives.
    pub fn color(mut self, target: ColorTarget<'a>) -> Self {
        self.colors.push(target);
        self
    }

    /// Sets the texture that holds the depth of each pixel.
    pub fn depth(mut self, texture: &'a Texture, load: Load<f32>) -> Self {
        self.depth = Some((texture, load));
        self
    }

    /// Says that nobody needs the depths after the pass, which is so for most.
    pub fn discard_depth(mut self) -> Self {
        self.depth_store = Store::Discard;
        self
    }

    /// Averages the samples of the last colour target into `texture`.
    pub fn resolve(mut self, texture: &'a Texture) -> Self {
        match self.colors.last_mut() {
            Some(target) => target.resolve = Some(texture),
            None => self.misplaced = true,
        }
        self
    }

    pub(crate) fn textures(&self) -> impl Iterator<Item = &'a Texture> + '_ {
        let colors = self.colors.iter().flat_map(|c| std::iter::once(c.texture).chain(c.resolve));
        colors.chain(self.depth.map(|(texture, _)| texture))
    }
}

/// How a new colour meets the one that is there. Colours have premultiplied
/// alpha.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Blend {
    /// The new colour replaces the old one.
    #[default]
    Replace,
    /// `new + old * (1 - new.a)`
    Over,
    /// `new + old`
    Add,
    /// `new * old`
    Multiply,
    /// `new * source + old * target`, for each channel. The two factors give all
    /// operators of Porter and Duff, `screen` (`One`, `OneMinusSourceColor`) and
    /// more.
    Factors {
        /// What the new colour is multiplied with.
        source: BlendFactor,
        /// What the old colour is multiplied with.
        target: BlendFactor,
    },
}

/// What a colour is multiplied with when it is blended. "Source" is the new
/// colour, "target" the one that is there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BlendFactor {
    /// 0
    Zero,
    /// 1
    One,
    /// Each channel with the same channel, also alpha with alpha.
    SourceColor,
    /// One less the same channel.
    OneMinusSourceColor,
    /// The alpha of the new colour.
    SourceAlpha,
    /// One less the alpha of the new colour.
    OneMinusSourceAlpha,
    /// Each channel with the same channel of the old colour.
    TargetColor,
    /// One less the same channel of the old colour.
    OneMinusTargetColor,
    /// The alpha of the old colour.
    TargetAlpha,
    /// One less the alpha of the old colour.
    OneMinusTargetAlpha,
}

impl Blend {
    /// The factors of the new and of the old colour. `None` if the new one just
    /// replaces the old one.
    pub const fn factors(self) -> Option<(BlendFactor, BlendFactor)> {
        match self {
            Self::Replace => None,
            Self::Over => Some((BlendFactor::One, BlendFactor::OneMinusSourceAlpha)),
            Self::Add => Some((BlendFactor::One, BlendFactor::One)),
            Self::Multiply => Some((BlendFactor::TargetColor, BlendFactor::Zero)),
            Self::Factors { source, target } => Some((source, target)),
        }
    }
}

/// How the depth of a new pixel has to compare to the old one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DepthCompare {
    /// Every pixel passes.
    Always,
    /// The new depth is less.
    Less,
    /// The new depth is less or the same.
    LessOrEqual,
    /// The new depth is the same.
    Equal,
    /// The new depth is greater or the same.
    GreaterOrEqual,
    /// The new depth is greater.
    Greater,
}

/// How a pass tests the depth of pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthTest {
    /// What the new depth must be, compared to the old one.
    pub compare: DepthCompare,
    /// Whether a pixel that passes replaces the depth.
    pub write: bool,
}

impl DepthTest {
    /// Compares in this way, and writes the depth of pixels that pass if `write` says so.
    pub const fn new(compare: DepthCompare, write: bool) -> Self {
        Self { compare, write }
    }
}

/// Which triangles are left out, by the order of their vertices on the target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Cull {
    /// No triangles.
    #[default]
    None,
    /// Those whose vertices go around clockwise.
    Clockwise,
    /// Those whose vertices go around counter-clockwise.
    CounterClockwise,
}

/// How vertices make triangles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Topology {
    /// Three vertices for each triangle.
    #[default]
    Triangles,
    /// Each vertex after the second makes a triangle with the two before.
    TriangleStrip,
}

/// How triangles become pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DrawState {
    /// How a new colour meets the old one.
    pub blend: Blend,
    /// How the depth is tested. `None` tests and writes no depth.
    pub depth: Option<DepthTest>,
    /// Which triangles are left out.
    pub cull: Cull,
    /// How vertices make triangles.
    pub topology: Topology,
}

impl DrawState {
    /// The same with another way to blend.
    pub const fn blend(self, blend: Blend) -> Self {
        Self { blend, ..self }
    }

    /// Keeps the nearest pixel.
    pub const fn depth(self) -> Self {
        Self { depth: Some(DepthTest { compare: DepthCompare::Less, write: true }), ..self }
    }

    /// The same without the triangles of one side.
    pub const fn cull(self, cull: Cull) -> Self {
        Self { cull, ..self }
    }

    /// The same with another way to make triangles.
    pub const fn topology(self, topology: Topology) -> Self {
        Self { topology, ..self }
    }
}

/// Everything besides the shaders that a pipeline is compiled for.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PipelineState {
    /// The formats of the colour targets.
    pub colors: Vec<TextureFormat>,
    /// The format of the depth target, if there is one.
    pub depth: Option<TextureFormat>,
    /// Samples per pixel.
    pub samples: u32,
    /// How triangles become pixels.
    pub draw: DrawState,
}

impl PipelineState {
    pub(crate) fn check(&self, vertex: &Kernel, fragment: &Kernel) -> Result<()> {
        let fail = |message: String| Err(Error::Kernel(format!("{} and {}: {message}", vertex.name, fragment.name)));
        let (given, taken) = (&vertex.interface.varyings, &fragment.interface.varyings);
        let scalars =
            |list: &[(crate::ir::LocalID, crate::ir::Varying)]| list.iter().map(|(_, v)| v.scalar).collect::<Vec<_>>();
        if !taken.is_empty() && scalars(given) != scalars(taken) {
            return fail("the input of the fragment shader is not what the vertex shader gives".to_owned());
        }
        if scalars(given).iter().any(|s| s.size() != 4) {
            return fail("shaders can only pass on values of 32 bits".to_owned());
        }
        if given.len() > 60 {
            return fail("shaders can pass on at most 60 numbers".to_owned());
        }
        if fragment.interface.depth.is_some() && self.depth.is_none() {
            return fail("the fragment shader sets a depth, but the pass has no depth target".to_owned());
        }
        if fragment.interface.colors.len() != self.colors.len() {
            return fail(format!(
                "the fragment shader gives {} colours for {} targets",
                fragment.interface.colors.len(),
                self.colors.len()
            ));
        }
        Ok(())
    }
}

/// Where the vertices of a draw come from.
#[derive(Clone, Debug)]
pub enum Vertices {
    /// These vertices, one after the other.
    Range(Range<u32>),
    /// The numbers in memory, from this byte offset on.
    Indexed {
        /// Where the numbers are.
        memory: Arc<dyn Allocation>,
        /// In bytes.
        offset: u64,
        /// How many numbers there are.
        count: u32,
    },
    /// As [`DrawArguments`] in memory say, which are `draws` draws.
    Indirect {
        /// Where the draws are.
        memory: Arc<dyn Allocation>,
        /// In bytes.
        offset: u64,
        /// How many draws there are.
        draws: u32,
    },
    /// As [`IndexedDrawArguments`] in memory say.
    IndexedIndirect {
        /// The indices of the vertices, and a byte offset.
        indices: (Arc<dyn Allocation>, u64),
        /// Where the draws are.
        memory: Arc<dyn Allocation>,
        /// In bytes.
        offset: u64,
        /// How many draws there are.
        draws: u32,
    },
}

/// A draw that a kernel can write to a buffer, for [`Pass::draw_indirect`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, mibri_macros::KernelType)]
pub struct DrawArguments {
    /// The number of vertices.
    pub vertices: u32,
    /// None if it is zero, which leaves out the draw.
    pub instances: u32,
    /// The first vertex.
    pub first_vertex: u32,
    /// The first instance.
    pub first_instance: u32,
}

/// The same for [`Pass::draw_indexed_indirect`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, mibri_macros::KernelType)]
pub struct IndexedDrawArguments {
    /// The number of indices.
    pub indices: u32,
    /// None if it is zero, which leaves out the draw.
    pub instances: u32,
    /// The first index.
    pub first_index: u32,
    /// Added to each index.
    pub vertex_offset: i32,
    /// The first instance.
    pub first_instance: u32,
}

/// A draw, as backends get it.
#[derive(Clone, Debug)]
pub struct Draw {
    /// The compiled shaders with their state.
    pub program: Arc<dyn Program>,
    /// The argument block of the vertex shader.
    pub vertex_arguments: Arguments,
    /// The argument block of the fragment shader.
    pub fragment_arguments: Arguments,
    /// Where the vertices come from.
    pub vertices: Vertices,
    /// The instances that are drawn.
    pub instances: Range<u32>,
    /// The pixels that can change: x, y, width and height.
    pub scissor: [u32; 4],
}

/// A colour target, as backends get it.
#[derive(Clone, Debug)]
pub struct ColorAttachment {
    /// The texture.
    pub texture: TextureMemory,
    /// The mip level.
    pub level: u32,
    /// The layer, or the side of a cube.
    pub layer: u32,
    /// What it holds when the pass starts.
    pub load: Load<[f32; 4]>,
    /// Gets the average of each pixel's samples after the pass.
    pub resolve: Option<TextureMemory>,
    /// What becomes of the texture itself after the pass.
    pub store: Store,
}

/// A render pass, as backends get it.
#[derive(Clone, Debug)]
pub struct RenderPass {
    /// Width and height of the targets.
    pub size: [u32; 2],
    /// The colour targets.
    pub colors: Vec<ColorAttachment>,
    /// The depth target, and what it holds when the pass starts.
    pub depth: Option<(TextureMemory, Load<f32>)>,
    /// What becomes of the depth target after the pass.
    pub depth_store: Store,
    /// The draws, in their order.
    pub draws: Vec<Draw>,
    /// What the shaders of all draws reach.
    pub resources: Vec<(Resource, Access)>,
}

/// A draw with its shaders not yet compiled.
pub(crate) struct Recorded {
    pub vertex: Invocation,
    pub fragment: Invocation,
    pub state: DrawState,
    pub vertices: Vertices,
    pub instances: Range<u32>,
    /// x, y, width, height
    pub scissor: [u32; 4],
}

/// Takes the draws of a render pass.
pub struct Pass<'a> {
    device: &'a Device,
    targets: Targets<'a>,
    size: [u32; 2],
    samples: u32,
    scissor: [u32; 4],
    draws: Vec<Recorded>,
    /// Kernels that check indirect draws before the pass, and how many each has.
    limits: Vec<(Invocation, u32)>,
}

impl std::fmt::Debug for Pass<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (targets, draws) = (&self.targets, self.draws.len());
        f.debug_struct("Pass").field("targets", targets).field("draws", &draws).finish_non_exhaustive()
    }
}

impl<'a> Pass<'a> {
    /// Resources that are compared with those of the next draw.
    const RECENT: usize = 8;

    pub(crate) fn new(device: &'a Device, targets: &Targets<'a>) -> Result<Self> {
        let refused = |message: &str| Error::Invalid(format!("render pass: {message}"));
        if targets.misplaced {
            return Err(refused("`resolve` belongs to the colour target before it, but there is none"));
        }
        let mut size = None;
        let mut samples = None;
        let mut check = |texture: &Texture, level: u32, layer: u32| {
            let descriptor = texture.descriptor();
            if !descriptor.usage.target {
                return Err(refused("a target needs `TextureDescriptor::target`"));
            }
            if level >= descriptor.levels || layer >= descriptor.depth {
                return Err(refused("a target has no such level or layer"));
            }
            let [width, height, _] = descriptor.extent(level);
            if *size.get_or_insert([width, height]) != [width, height] {
                return Err(refused("the targets have different sizes"));
            }
            if *samples.get_or_insert(descriptor.samples) != descriptor.samples {
                return Err(refused("the targets have different numbers of samples"));
            }
            Ok(())
        };
        for target in &targets.colors {
            check(target.texture, target.level, target.layer)?;
            if target.texture.descriptor().format.is_depth() {
                return Err(refused("a depth texture cannot take colours"));
            }
            if let Some(resolve) = target.resolve {
                let (from, to) = (target.texture.descriptor(), resolve.descriptor());
                if from.samples == 1 || to.samples != 1 || to.format != from.format || !to.usage.target {
                    return Err(refused("samples are resolved into a target of the same format with one sample"));
                }
                if [to.width, to.height] != [from.width, from.height] {
                    return Err(refused("samples are resolved into a target of the same size"));
                }
                if from.format.is_float32() && !device.info().float32_filter {
                    return Err(refused("the device cannot resolve samples of 32-bit floats"));
                }
            }
        }
        let parts = targets.colors.iter().map(|c| (&c.texture.memory, c.level, c.layer));
        let parts: Vec<_> =
            parts.chain(targets.colors.iter().filter_map(|c| c.resolve).map(|t| (&t.memory, 0, 0))).collect();
        let is_same = |(a, a_level, a_layer): &(&TextureMemory, u32, u32),
                       (b, b_level, b_layer): &(&TextureMemory, u32, u32)| {
            a.is(b) && a_level == b_level && a_layer == b_layer
        };
        if parts.iter().enumerate().any(|(i, part)| parts[..i].iter().any(|other| is_same(part, other))) {
            return Err(refused("a level of a texture can only be one target"));
        }
        if let Some((_, Load::Clear(depth))) = targets.depth
            && !(0.0..=1.0).contains(&depth)
        {
            return Err(refused("depth is cleared to a value from 0 to 1"));
        }
        if let Some((texture, _)) = targets.depth {
            check(texture, 0, 0)?;
            if !texture.descriptor().format.is_depth() {
                return Err(refused("the depth target has no depth format"));
            }
        }
        if targets.colors.len() > 4 {
            return Err(refused("at most four colour targets"));
        }
        let (Some(size), Some(samples)) = (size, samples) else { return Err(refused("no targets")) };
        Ok(Self {
            device,
            targets: targets.clone(),
            size,
            samples,
            scissor: [0, 0, size[0], size[1]],
            draws: Vec::new(),
            limits: Vec::new(),
        })
    }

    /// Width and height of the targets.
    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Keeps the following draws inside of a rectangle of pixels.
    pub fn scissor(&mut self, x: u32, y: u32, width: u32, height: u32) {
        let x = x.min(self.size[0]);
        let y = y.min(self.size[1]);
        self.scissor = [x, y, width.min(self.size[0] - x), height.min(self.size[1] - y)];
    }

    /// Draws the vertices of a range, for each instance.
    pub fn draw(
        &mut self,
        vertex: Invocation,
        fragment: Invocation,
        state: DrawState,
        vertices: Range<u32>,
        instances: Range<u32>,
    ) -> Result<()> {
        if vertices.is_empty() {
            return Ok(());
        }
        self.record(vertex, fragment, state, Vertices::Range(vertices), instances)
    }

    /// Draws the vertices an index buffer names, for each instance.
    pub fn draw_indexed(
        &mut self,
        vertex: Invocation,
        fragment: Invocation,
        state: DrawState,
        indices: &Buffer<u32>,
        instances: Range<u32>,
    ) -> Result<()> {
        if !indices.device.is(self.device) {
            return Err(Error::Invalid("the index buffer belongs to another device".to_owned()));
        }
        let count = u32::try_from(indices.len()).map_err(|_| Error::Invalid("too many indices".to_owned()))?;
        let mut vertex = vertex;
        vertex.uses(indices, Access::Read);
        let vertices = Vertices::Indexed { memory: indices.memory.clone(), offset: indices.offset, count };
        self.record(vertex, fragment, state, vertices, instances)
    }

    /// Draws what a buffer says when the pass runs: a draw for each of its
    /// elements, one after the other. A kernel can write them, for example to
    /// leave out what nobody sees. Needs [`DeviceInfo::indirect_draws`].
    ///
    /// [`DeviceInfo::indirect_draws`]: crate::DeviceInfo::indirect_draws
    pub fn draw_indirect(
        &mut self,
        vertex: Invocation,
        fragment: Invocation,
        state: DrawState,
        draws: &Buffer<DrawArguments>,
    ) -> Result<()> {
        let count = self.check_indirect(draws)?;
        let mut vertex = vertex;
        vertex.uses(draws, Access::Read);
        let vertices = Vertices::Indirect { memory: draws.memory.clone(), offset: draws.offset, draws: count };
        self.record(vertex, fragment, state, vertices, 0..1)
    }

    /// The same with the vertices an index buffer names. Of a draw that goes
    /// beyond the end of `indices` only the part before is done.
    pub fn draw_indexed_indirect(
        &mut self,
        vertex: Invocation,
        fragment: Invocation,
        state: DrawState,
        indices: &Buffer<u32>,
        draws: &Buffer<IndexedDrawArguments>,
    ) -> Result<()> {
        let count = self.check_indirect(draws)?;
        if !indices.device.is(self.device) {
            return Err(Error::Invalid("the index buffer belongs to another device".to_owned()));
        }
        let length = u32::try_from(indices.len()).map_err(|_| Error::Invalid("too many indices".to_owned()))?;
        // Nobody else checks what the draws say.
        let memory = self.device.scratch(draws.size())?;
        let limited = Buffer::from_memory(self.device, memory, draws.len());
        self.limits.push((Self::limit(length, draws, &limited), count));
        let mut vertex = vertex;
        vertex.uses(indices, Access::Read);
        vertex.uses(&limited, Access::Read);
        let vertices = Vertices::IndexedIndirect {
            indices: (indices.memory.clone(), indices.offset),
            memory: limited.memory.clone(),
            offset: limited.offset,
            draws: count,
        };
        self.record(vertex, fragment, state, vertices, 0..1)
    }

    fn check_indirect<T: Element>(&self, draws: &Buffer<T>) -> Result<u32> {
        if !self.device.info().indirect_draws {
            return Err(Error::Unavailable(format!("{} draws nothing that a buffer says", self.device.info().name)));
        }
        if !draws.device.is(self.device) {
            return Err(Error::Invalid("the buffer of draws belongs to another device".to_owned()));
        }
        if !(draws.pointer().address().is_multiple_of(4) && draws.offset.is_multiple_of(4)) {
            return Err(Error::Invalid("draws start at a multiple of four bytes".to_owned()));
        }
        u32::try_from(draws.len()).map_err(|_| Error::Invalid("too many draws".to_owned()))
    }

    /// Keeps draws inside of `length` indices.
    #[kernel]
    fn limit(length: u32, draws: &[IndexedDrawArguments], limited: &mut [IndexedDrawArguments]) {
        let i = Global::id().x;
        let mut draw = draws[i];
        draw.first_index = draw.first_index.min(length);
        draw.indices = draw.indices.min(length - draw.first_index);
        limited[i] = draw;
    }

    fn record(
        &mut self,
        vertex: Invocation,
        fragment: Invocation,
        state: DrawState,
        vertices: Vertices,
        instances: Range<u32>,
    ) -> Result<()> {
        vertex.check(self.device, Stage::Vertex)?;
        fragment.check(self.device, Stage::Fragment)?;
        if state.depth.is_some() && self.targets.depth.is_none() {
            return Err(Error::Invalid("a draw with a depth test in a pass without a depth target".to_owned()));
        }
        if instances.is_empty() || self.scissor[2] == 0 || self.scissor[3] == 0 {
            return Ok(());
        }
        self.draws.push(Recorded { vertex, fragment, state, vertices, instances, scissor: self.scissor });
        Ok(())
    }

    pub(crate) fn finish(self, commands: &mut Commands) -> Result<()> {
        let state = |draw: DrawState| PipelineState {
            colors: self.targets.colors.iter().map(|c| c.texture.descriptor().format).collect(),
            depth: self.targets.depth.map(|(texture, _)| texture.descriptor().format),
            samples: self.samples,
            draw,
        };
        let colors: Vec<_> = self
            .targets
            .colors
            .iter()
            .map(|c| ColorAttachment {
                texture: c.texture.memory.clone(),
                level: c.level,
                layer: c.layer,
                load: c.load,
                resolve: c.resolve.map(|t| t.memory.clone()),
                store: c.store,
            })
            .collect();
        let depth = self.targets.depth.map(|(texture, load)| (texture.memory.clone(), load));
        for draw in &self.draws {
            let used = draw.vertex.resources.iter().chain(&draw.fragment.resources);
            if used.into_iter().any(|(resource, _)| self.targets.textures().any(|target| target.memory.is_in(resource)))
            {
                return Err(Error::Invalid(format!("{} samples a target of its pass", draw.fragment.name)));
            }
        }
        if self.device.backend().target().textures == TextureModel::Memory {
            let draws = self.draws.into_iter().map(|draw| (state(draw.state), draw)).collect();
            return Rasterizer::record(self.device, commands, self.size, self.samples, &colors, &depth, draws);
        }
        for (kernel, draws) in self.limits {
            commands.dispatch(kernel, draws)?;
        }
        let mut resources: Vec<(Resource, Access)> = Vec::new();
        for texture in self.targets.textures() {
            resources.push((Resource::Texture(texture.memory.clone()), Access::ReadWrite));
        }
        // Draws after each other mostly have the same shaders.
        let mut programs: Vec<Arc<dyn Program>> = Vec::with_capacity(self.draws.len());
        for (number, draw) in self.draws.iter().enumerate() {
            let is_like = |before: &&Recorded| {
                before.state == draw.state
                    && before.vertex.is_like(&draw.vertex)
                    && before.fragment.is_like(&draw.fragment)
            };
            let before = number.checked_sub(1).map(|before| &self.draws[before]).filter(is_like);
            programs.push(match (before, programs.last()) {
                (Some(_), Some(program)) => program.clone(),
                _ => {
                    let pair = self.device.pair(&draw.vertex, &draw.fragment, &state(draw.state))?;
                    pair.pipeline.ok_or_else(|| Error::Invalid("the device has no hardware that draws".to_owned()))?
                }
            });
        }
        let mut draws = Vec::with_capacity(self.draws.len());
        for (mut draw, program) in self.draws.into_iter().zip(programs) {
            for (resource, access) in draw.vertex.resources.iter().chain(&draw.fragment.resources) {
                // Most are what the draws right before used, too.
                let recent = &resources[resources.len().saturating_sub(Self::RECENT)..];
                if !recent.iter().any(|(known, how)| how == access && known.is_same(resource)) {
                    resources.push((resource.clone(), *access));
                }
            }
            let size = Some([self.size[0], self.size[1], 1]);
            draws.push(Draw {
                program,
                vertex_arguments: std::mem::take(draw.vertex.arguments(size, [0; 3])),
                fragment_arguments: std::mem::take(draw.fragment.arguments(size, [0; 3])),
                vertices: draw.vertices,
                instances: draw.instances,
                scissor: draw.scissor,
            });
        }
        let depth_store = self.targets.depth_store;
        commands.push(Command::Render(RenderPass { size: self.size, colors, depth, depth_store, draws, resources }));
        Ok(())
    }
}
