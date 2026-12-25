use crate::backend::{Allocation, Command, Program, Resource};
use crate::buffer::Buffer;
use crate::commands::Commands;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::ir::{Access, Kernel, Stage, TextureModel};
use crate::program::Invocation;
use crate::raster::Rasterizer;
use crate::texture::{Texture, TextureFormat, TextureMemory};
use std::ops::Range;
use std::sync::Arc;

/// What a target holds when a pass starts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Load<T> {
    Clear(T),
    /// What it held before.
    Keep,
}

/// A level and layer of a texture that a pass draws to.
#[derive(Clone, Copy)]
pub struct ColorTarget<'a> {
    pub texture: &'a Texture,
    pub level: u32,
    pub layer: u32,
    pub load: Load<[f32; 4]>,
    /// Gets the average of each pixel's samples after the pass.
    pub resolve: Option<&'a Texture>,
}

/// What a pass draws to.
#[derive(Clone, Default)]
pub struct Targets<'a> {
    colors: Vec<ColorTarget<'a>>,
    depth: Option<(&'a Texture, Load<f32>)>,
    /// `resolve` was called before there was a colour target.
    misplaced: bool,
}

impl<'a> Targets<'a> {
    /// One texture.
    pub fn new(texture: &'a Texture, load: Load<[f32; 4]>) -> Self {
        Self::default().color(ColorTarget { texture, level: 0, layer: 0, load, resolve: None })
    }

    /// Adds a target for the next colour the fragment shader gives.
    pub fn color(mut self, target: ColorTarget<'a>) -> Self {
        self.colors.push(target);
        self
    }

    pub fn depth(mut self, texture: &'a Texture, load: Load<f32>) -> Self {
        self.depth = Some((texture, load));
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DepthCompare {
    Always,
    Less,
    LessOrEqual,
    Equal,
    GreaterOrEqual,
    Greater,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthTest {
    /// What the new depth must be, compared to the old one.
    pub compare: DepthCompare,
    /// Whether a pixel that passes replaces the depth.
    pub write: bool,
}

/// Which triangles are left out, by the order of their vertices on the target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Cull {
    #[default]
    None,
    Clockwise,
    CounterClockwise,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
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
    pub blend: Blend,
    pub depth: Option<DepthTest>,
    pub cull: Cull,
    pub topology: Topology,
}

impl DrawState {
    pub const fn blend(self, blend: Blend) -> Self {
        Self { blend, ..self }
    }

    /// Keeps the nearest pixel.
    pub const fn depth(self) -> Self {
        Self { depth: Some(DepthTest { compare: DepthCompare::Less, write: true }), ..self }
    }

    pub const fn cull(self, cull: Cull) -> Self {
        Self { cull, ..self }
    }

    pub const fn topology(self, topology: Topology) -> Self {
        Self { topology, ..self }
    }
}

/// Everything besides the shaders that a pipeline is compiled for.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PipelineState {
    pub colors: Vec<TextureFormat>,
    pub depth: Option<TextureFormat>,
    pub samples: u32,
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
#[derive(Clone)]
pub enum Vertices {
    Range(Range<u32>),
    /// The numbers in memory, from this byte offset on.
    Indexed {
        memory: Arc<dyn Allocation>,
        offset: u64,
        count: u32,
    },
}

/// A draw, as backends get it.
#[derive(Clone)]
pub struct Draw {
    pub program: Arc<dyn Program>,
    pub vertex_arguments: Vec<u8>,
    pub fragment_arguments: Vec<u8>,
    pub vertices: Vertices,
    pub instances: Range<u32>,
    pub scissor: [u32; 4],
}

#[derive(Clone)]
pub struct ColorAttachment {
    pub texture: TextureMemory,
    pub level: u32,
    pub layer: u32,
    pub load: Load<[f32; 4]>,
    pub resolve: Option<TextureMemory>,
}

/// A render pass, as backends get it.
#[derive(Clone)]
pub struct RenderPass {
    pub size: [u32; 2],
    pub colors: Vec<ColorAttachment>,
    pub depth: Option<(TextureMemory, Load<f32>)>,
    pub draws: Vec<Draw>,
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
}

impl<'a> Pass<'a> {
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
        let mut resources: Vec<(Resource, Access)> = Vec::new();
        for texture in self.targets.textures() {
            resources.push((Resource::Texture(texture.memory.clone()), Access::ReadWrite));
        }
        let mut draws = Vec::with_capacity(self.draws.len());
        for mut draw in self.draws {
            let program = self.device.pipeline(&draw.vertex, &draw.fragment, &state(draw.state))?;
            resources.extend(draw.vertex.resources.iter().chain(&draw.fragment.resources).cloned());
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
        let pass = RenderPass { size: self.size, colors, depth, draws, resources: resources.clone() };
        commands.push(Command::Render(pass), &resources);
        Ok(())
    }
}
