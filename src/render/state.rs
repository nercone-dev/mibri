//! How triangles are drawn.

use crate::error::{Error, Result};
use crate::ir::Kernel;
use crate::texture::TextureFormat;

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
