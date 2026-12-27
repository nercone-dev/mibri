use super::{
    Argument, Expr, Float4, Flow, IntoValue, KernelType, Merge, Number, Place, PlaceRoot, Real, Staged, Variable,
    Vector,
};
use crate::ir::{Builder, Builtin, LocalID, Op, Scalar, Stage, Statement, UnaryOp, Varying};

type Value<T> = <T as KernelType>::Value;

/// What vertex shaders know about the vertex.
#[derive(Debug)]
pub struct Vertex;

impl Vertex {
    /// The number of the vertex: its position in the draw, or what the index
    /// buffer says there.
    pub fn index() -> Expr<u32> {
        Shader::vertex_builtin(Builtin::VertexIndex)
    }

    /// The number of the instance.
    pub fn instance() -> Expr<u32> {
        Shader::vertex_builtin(Builtin::InstanceIndex)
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
        let locals = Builder::with(|b| {
            if let Some(locals) = b.interface().fragment_position {
                return locals;
            }
            let locals = [(); 4].map(|()| b.local(Scalar::F32, None));
            b.interface().fragment_position = Some(locals);
            locals
        });
        Vector(locals.map(|id| Expr::new(Builder::with(|b| b.emit(Scalar::F32, Op::LoadLocal { id, index: None })))))
    }

    /// Whether the triangle's vertices go counter-clockwise on the target.
    pub fn is_front() -> Expr<bool> {
        Shader::expect_fragment("only a fragment shader knows the side of the triangle");
        Expr::new(Builder::with(|b| {
            let id = match b.interface().front_facing {
                Some(id) => id,
                None => {
                    let id = b.local(Scalar::Bool, None);
                    b.interface().front_facing = Some(id);
                    id
                }
            };
            b.emit(Scalar::Bool, Op::LoadLocal { id, index: None })
        }))
    }
}

/// Operations of shaders.
#[derive(Debug)]
pub struct Shader;

impl Shader {
    /// Takes a value from the arguments of the kernel being built.
    pub fn argument<T: Argument>() -> T::Value {
        T::parameter()
    }

    fn vertex_builtin(builtin: Builtin) -> Expr<u32> {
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

    /// What the vertex shader gave, interpolated.
    pub fn input<T: KernelType>() -> T::Value {
        const { assert!(T::PLAIN, "textures and samplers cannot be interpolated") };
        Self::expect_fragment("only a fragment shader has an input from the vertex shader");
        let leaves = T::leaf_list();
        let ids: Vec<_> = Builder::with(|b| {
            leaves
                .iter()
                .map(|leaf| {
                    let id = b.local(leaf.scalar, None);
                    b.interface().varyings.push((id, Varying { scalar: leaf.scalar }));
                    b.emit(leaf.scalar, Op::LoadLocal { id, index: None })
                })
                .collect()
        });
        // SAFETY: the type is plain.
        unsafe { T::from_leaves(&ids) }
    }

    /// The change of `value` from this pixel to the one on the right.
    pub fn ddx<T: Real>(value: Expr<T>) -> Expr<T> {
        Self::need_neighbours();
        value.unary(UnaryOp::DerivativeX)
    }

    /// The change of `value` from this pixel to the one below.
    pub fn ddy<T: Real>(value: Expr<T>) -> Expr<T> {
        Self::need_neighbours();
        value.unary(UnaryOp::DerivativeY)
    }

    /// Derivatives compare a pixel with those beside it.
    pub(crate) fn need_neighbours() {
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
        Builder::with(|b| {
            let id = match b.interface().depth {
                Some(id) => id,
                None => {
                    let id = b.local(Scalar::F32, None);
                    b.interface().depth = Some(id);
                    id
                }
            };
            b.push(Statement::StoreLocal { id, index: None, value: depth.id() });
        });
    }

    fn output<T: Number, const N: usize>(value: Vector<Expr<T>, N>) -> [LocalID; N] {
        value.0.map(|component| {
            let place: Place<T> = Flow::uninitialized::<T>();
            place.set(component);
            match place.base().root {
                PlaceRoot::Local { first, .. } => first,
                _ => unreachable!("a variable is a local"),
            }
        })
    }
}

/// Where a vertex shader that runs inside a compute kernel finds its vertex.
pub(crate) struct VertexContext;

thread_local! {
    /// With the number of the kernel, as its body may build another one.
    static VERTEX: std::cell::Cell<Option<(u64, [LocalID; 2])>> = const { std::cell::Cell::new(None) };
}

impl VertexContext {
    fn local(builtin: Builtin) -> Option<LocalID> {
        let (kernel, [vertex, instance]) = VERTEX.get()?;
        let is_here = kernel == Builder::with(|b| b.serial());
        is_here.then_some(if builtin == Builtin::VertexIndex { vertex } else { instance })
    }

    /// Runs `body` with the vertex and instance in these variables.
    pub fn with(vertex: LocalID, instance: LocalID, body: impl FnOnce()) {
        struct Reset(Option<(u64, [LocalID; 2])>);
        impl Drop for Reset {
            fn drop(&mut self) {
                VERTEX.set(self.0);
            }
        }
        let _reset = Reset(VERTEX.replace(Some((Builder::with(|b| b.serial()), [vertex, instance]))));
        body();
    }
}

/// Says that a fragment shader runs inside a compute kernel, whose lanes are
/// the pixels of squares of four.
pub(crate) struct FragmentContext;

thread_local! {
    /// The number of that kernel.
    static FRAGMENT: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

impl FragmentContext {
    /// Whether the kernel with this number is the one around the shader.
    pub fn is_active(serial: u64) -> bool {
        FRAGMENT.get() == Some(serial)
    }

    pub fn with(body: impl FnOnce()) {
        struct Reset(Option<u64>);
        impl Drop for Reset {
            fn drop(&mut self) {
                FRAGMENT.set(self.0);
            }
        }
        let _reset = Reset(FRAGMENT.replace(Some(Builder::with(|b| b.serial()))));
        body();
    }
}

/// What a vertex shader can give.
pub trait VertexOutput {
    /// Records the value as the result of the shader.
    fn finish(self);
}

impl VertexOutput for Vector<Expr<f32>, 4> {
    fn finish(self) {
        let position = Shader::output(self);
        Builder::with(|b| b.interface().position = Some(position));
    }
}

impl<V: Staged> VertexOutput for (Vector<Expr<f32>, 4>, V) {
    fn finish(self) {
        VertexOutput::finish(self.0);
        let value = Flow::variable(self.1);
        let leaves = <V::Type as KernelType>::leaf_list();
        let PlaceRoot::Local { first, .. } = value.base().root else { return };
        Builder::with(|b| {
            for (index, leaf) in (0..).zip(leaves) {
                let varying = Varying { scalar: leaf.scalar };
                b.interface().varyings.push((LocalID(first.0 + index), varying));
            }
        });
    }
}

/// What a fragment shader can give: a colour, a tuple of one per target, or nothing where a
/// pass only has a depth.
pub trait Colors {
    /// Records the value as the result of the shader.
    fn finish(self);
}

impl Colors for Vector<Expr<f32>, 4> {
    fn finish(self) {
        let color = Shader::output(self);
        Builder::with(|b| b.interface().colors.push(color));
    }
}

impl Colors for () {
    fn finish(self) {}
}

macro_rules! color_tuples {
    ($($($name:ident $index:tt),*;)*) => {
        $(
            impl<$($name: Colors + Merge),*> Colors for ($($name,)*) {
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
