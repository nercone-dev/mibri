//! How triangles are drawn.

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
