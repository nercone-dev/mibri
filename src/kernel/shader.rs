//! What only shaders can do.

mod context;
mod output;

use super::types::Leaf;
use super::{Expr, Float4, IntoValue, KernelType, Real, Scalar, Value, Vector};
use crate::ir::{Builder, Builtin, Interface, Op, Stage, Statement, UnaryOp, Varying};
pub(crate) use context::{FragmentContext, VertexContext};
pub use output::{FragmentOutput, VertexOutput};

/// What vertex shaders know about the vertex.
#[derive(Debug)]
pub struct Vertex;

impl Vertex {
    /// The number of the vertex: its position in the draw, or what the index
    /// buffer says there.
    pub fn index() -> Expr<u32> {
        Self::builtin(Builtin::VertexIndex)
    }

    /// The number of the instance.
    pub fn instance() -> Expr<u32> {
        Self::builtin(Builtin::InstanceIndex)
    }

    fn builtin(builtin: Builtin) -> Expr<u32> {
        // A vertex shader inside a compute kernel gets them as variables.
        let local = VertexContext::local(builtin);
        Expr::new(Builder::with(|b| match local {
            Some(id) => b.emit(Scalar::U32, Op::LoadLocal { id, index: None }),
            None => {
                if b.kernel().stage != Stage::Vertex {
                    b.error("only a vertex shader has vertices");
                }
                b.emit(Scalar::U32, Op::Builtin(builtin))
            }
        }))
    }
}

/// What fragment shaders know about the pixel.
#[derive(Debug)]
pub struct FragmentInput;

impl FragmentInput {
    /// The centre of the pixel, counted from the top left corner of the
    /// target, the depth, and the reciprocal of the clip-space w.
    pub fn position() -> Value<Float4> {
        Shader::expect_fragment("only a fragment shader has a position of the pixel");
        let locals = Shader::interface(
            |interface| &mut interface.fragment_position,
            |b| [(); 4].map(|()| b.local(Scalar::F32, None)),
        );
        Vector(locals.map(|id| Expr::new(Builder::with(|b| b.emit(Scalar::F32, Op::LoadLocal { id, index: None })))))
    }

    /// Whether the triangle's vertices go counter-clockwise on the target.
    pub fn is_front() -> Expr<bool> {
        Shader::expect_fragment("only a fragment shader knows the side of the triangle");
        let id = Shader::interface(|interface| &mut interface.front_facing, |b| b.local(Scalar::Bool, None));
        Expr::new(Builder::with(|b| b.emit(Scalar::Bool, Op::LoadLocal { id, index: None })))
    }
}

/// Operations of shaders.
#[derive(Debug)]
pub struct Shader;

impl Shader {
    /// What the vertex shader gave, interpolated.
    pub fn input<T: KernelType>() -> T::Value {
        const { assert!(T::PLAIN, "textures and samplers cannot be interpolated") };
        Self::expect_fragment("only a fragment shader has an input from the vertex shader");
        let ids: Vec<_> = Builder::with(|b| {
            let input = |leaf: Leaf| {
                let id = b.local(leaf.scalar, None);
                b.interface().varyings.push((id, Varying { scalar: leaf.scalar }));
                b.emit(leaf.scalar, Op::LoadLocal { id, index: None })
            };
            T::leaf_list().into_iter().map(input).collect()
        });
        // SAFETY: the type is plain.
        unsafe { T::from_leaves(&ids) }
    }

    /// The change of `value` from this pixel to the one on the right.
    pub fn ddx<T: Real>(value: Expr<T>) -> Expr<T> {
        Self::expect_neighbours();
        value.unary(UnaryOp::DerivativeX)
    }

    /// The change of `value` from this pixel to the one below.
    pub fn ddy<T: Real>(value: Expr<T>) -> Expr<T> {
        Self::expect_neighbours();
        value.unary(UnaryOp::DerivativeY)
    }

    /// Leaves the pixel as it is, whatever the shader gives. The rest of the
    /// shader still runs: derivatives of the pixels beside need it.
    pub fn discard() {
        Builder::with(|b| b.push(Statement::Discard));
    }

    /// Replaces the depth of the pixel. Where the shader does not get here the
    /// pixel keeps the depth of the triangle.
    pub fn set_depth(depth: impl IntoValue<f32>) {
        let depth = depth.into_value();
        Self::expect_fragment("only a fragment shader sets a depth");
        let id = Self::interface(|interface| &mut interface.depth, |b| b.local(Scalar::F32, None));
        Builder::with(|b| b.push(Statement::StoreLocal { id, index: None, value: depth.id() }));
    }

    /// The variables of a part of the interface, which `make` declares at the first use.
    fn interface<V: Copy>(part: impl Fn(&mut Interface) -> &mut Option<V>, make: impl FnOnce(&mut Builder) -> V) -> V {
        Builder::with(|b| {
            if let Some(known) = *part(b.interface()) {
                return known;
            }
            let made = make(b);
            *part(b.interface()) = Some(made);
            made
        })
    }

    /// Reports derivatives, which compare a pixel with those beside it, outside of
    /// fragment shaders.
    pub(super) fn expect_neighbours() {
        Self::expect_fragment("only a fragment shader has derivatives; use `sample_level` for textures");
    }

    /// Reports `message` outside of fragment shaders, which may also run inside
    /// of a compute kernel.
    fn expect_fragment(message: &str) {
        Builder::with(|b| {
            if b.kernel().stage != Stage::Fragment && !FragmentContext::is_active(b.serial()) {
                b.error(message);
            }
        });
    }
}
