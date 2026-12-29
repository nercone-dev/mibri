//! What shaders give.

use crate::ir::{Builder, LocalID, Varying};
use crate::kernel::condition::Merge;
use crate::kernel::types::Staged;
use crate::kernel::{Expr, Float4, Flow, KernelType, PlaceRoot, Value, Variable, Vector};

/// What a vertex shader can give.
pub trait VertexOutput {
    /// Records the value as the result of the shader.
    fn finish(self);
}

impl VertexOutput for Vector<Expr<f32>, 4> {
    fn finish(self) {
        let position = Output::locals(self);
        Builder::with(|b| b.interface().position = Some(position));
    }
}

impl<V: Staged> VertexOutput for (Vector<Expr<f32>, 4>, V) {
    fn finish(self) {
        VertexOutput::finish(self.0);
        let first = Output::first(Flow::variable(self.1));
        Builder::with(|b| {
            for (id, leaf) in (first.0..).zip(<V::Type as KernelType>::leaf_list()) {
                b.interface().varyings.push((LocalID(id), Varying { scalar: leaf.scalar }));
            }
        });
    }
}

/// What a fragment shader can give: a colour, a tuple of one per target, or nothing where a
/// pass only has a depth.
pub trait FragmentOutput {
    /// Records the value as the result of the shader.
    fn finish(self);
}

impl FragmentOutput for Vector<Expr<f32>, 4> {
    fn finish(self) {
        let color = Output::locals(self);
        Builder::with(|b| b.interface().colors.push(color));
    }
}

impl FragmentOutput for () {
    fn finish(self) {}
}

macro_rules! color_tuples {
    ($($($name:ident $index:tt),*;)*) => {
        $(
            impl<$($name: FragmentOutput + Merge),*> FragmentOutput for ($($name,)*) {
                fn finish(self) {
                    $(self.$index.finish();)*
                }
            }
        )*
    };
}

color_tuples! {
    A 0, B 1;
    A 0, B 1, C 2;
    A 0, B 1, C 2, D 3;
}

/// The variables that results are left in, where they are read at the end of the shader.
struct Output;

impl Output {
    fn locals(value: Value<Float4>) -> [LocalID; 4] {
        value.0.map(|component| Self::first(Flow::variable(component)))
    }

    /// The variable of the first scalar of a value. The others follow it.
    fn first(variable: impl Variable) -> LocalID {
        match variable.base().root {
            PlaceRoot::Local { first, .. } => first,
            _ => unreachable!("a variable is a local"),
        }
    }
}
