//! What a target holds after something was drawn to it: depth tests and blending.

use crate::ir::CompareOp;
use crate::kernel::{Expr, Float4, KernelType, Value};
use crate::render::{Blend, BlendFactor, DepthCompare};
use crate::texture::{Texels, TextureFormat};

impl DepthCompare {
    /// Whether a new depth passes the test against the old one.
    pub(super) fn passes(self, new: Expr<f32>, old: Expr<f32>) -> Expr<bool> {
        let op = match self {
            Self::Always => return true.constant(),
            Self::Less => CompareOp::Lt,
            Self::LessOrEqual => CompareOp::Le,
            Self::Equal => CompareOp::Eq,
            Self::GreaterOrEqual => CompareOp::Ge,
            Self::Greater => CompareOp::Gt,
        };
        new.compare(op, old)
    }
}

impl Blend {
    /// What a target of this format holds after a colour was drawn to it.
    pub(super) fn mix(self, format: TextureFormat, color: Value<Float4>, old: Value<Float4>) -> Value<Float4> {
        let limited = |color: Value<Float4>| if format.is_unorm() { color.clamp(0.0, 1.0) } else { color };
        let new = limited(self.apply(limited(color), old));
        // The next triangle meets what a target can hold.
        if self == Self::Replace { new } else { Texels::round(format, new) }
    }

    fn apply(self, new: Value<Float4>, old: Value<Float4>) -> Value<Float4> {
        let Some((source, target)) = self.factors() else { return new };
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
}
