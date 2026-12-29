//! How kernels reach the texels of a texture.

use super::SamplerValue;
use crate::ir::{Builder, CompareOp, LevelOfDetail, Statement, TextureModel, TextureOp, TextureShape, ValueID};
use crate::kernel::{Expr, Float4, KernelType, Number, Scalar, Shader, Value, Vector};
use crate::texture::Texels;

/// A sampled texture of any shape: by operations of the target or, where it has none, as
/// memory that kernels decode ([`Texels`]).
#[derive(Clone, Copy)]
pub(super) struct TextureAccess {
    pub handle: Expr<u64>,
    pub shape: TextureShape,
}

impl TextureAccess {
    pub fn zero<T: Number>() -> Expr<T> {
        T::from_f64(0.0).constant()
    }

    /// A position in a plane, with a third number that means nothing.
    pub fn plane<T: Number>(at: Vector<Expr<T>, 2>) -> [Expr<T>; 3] {
        [at.x(), at.y(), Self::zero()]
    }

    /// The filtered colour. Without a `level` it follows from the pixels beside this one.
    pub fn sample(
        self,
        sampler: SamplerValue,
        at: [Expr<f32>; 3],
        layer: Expr<u32>,
        level: Option<Expr<f32>>,
    ) -> Value<Float4> {
        let Self { handle, shape } = self;
        if level.is_none() {
            Shader::expect_neighbours();
        }
        if Self::in_memory() {
            return Texels::sample(handle, sampler.handle(), shape, Vector(at), layer, level);
        }
        let op = TextureOp::Sample {
            texture: handle.id(),
            sampler: sampler.handle().id(),
            shape,
            at: at.map(Expr::id),
            layer: layer.id(),
            level: level.map_or(LevelOfDetail::Automatic, |level| LevelOfDetail::Level(level.id())),
        };
        Vector(Self::record(op, Scalar::F32).map(Expr::new))
    }

    /// One texel; zero outside of the texture.
    pub fn load(self, at: [Expr<u32>; 3], level: Expr<u32>) -> Value<Float4> {
        let Self { handle, shape } = self;
        if Self::in_memory() {
            return Texels::load(handle, shape == TextureShape::D3, at[0], at[1], at[2], level);
        }
        let size = self.size();
        let one = 1u32.constant();
        let extent = |axis: usize| (size[axis] >> level.min(31)).max(1);
        // Layers do not get fewer from level to level.
        let depth = if shape == TextureShape::D3 { extent(2) } else { size[2] };
        let limits = [extent(0), extent(1), if shape == TextureShape::D2 { one } else { depth }];
        let mut inside = level.compare(CompareOp::Lt, size[3]);
        for (at, limit) in at.iter().zip(limits) {
            inside = inside & at.compare(CompareOp::Lt, limit);
        }
        Self::texel_where(inside, |safe| TextureOp::Load {
            texture: handle.id(),
            shape,
            at: at.map(safe),
            level: safe(level),
        })
    }

    /// Width, height, depth or layers, and levels.
    pub fn size(self) -> [Expr<u32>; 4] {
        if Self::in_memory() {
            return Texels::size(self.handle);
        }
        Self::record(TextureOp::Size { texture: self.handle.id(), shape: self.shape }, Scalar::U32).map(Expr::new)
    }

    pub fn in_memory() -> bool {
        Builder::with(|b| b.target().textures == TextureModel::Memory)
    }

    /// Adds the operation, which gives four values.
    pub fn record(op: TextureOp, scalar: Scalar) -> [ValueID; 4] {
        Builder::with(|b| {
            let ids = std::array::from_fn(|_| b.new_value(scalar));
            b.push(Statement::Texture(ids, op));
            ids
        })
    }

    /// The texel that the operation of `load` reads, or zero where `inside` is false.
    /// Hardware leaves texels outside of a texture undefined, so `load` gets a function that
    /// makes coordinates zero there.
    pub fn texel_where(
        inside: Expr<bool>,
        load: impl FnOnce(&dyn Fn(Expr<u32>) -> ValueID) -> TextureOp,
    ) -> Value<Float4> {
        let op = load(&|coordinate| inside.select::<u32>(coordinate, 0).id());
        let texel = Vector(Self::record(op, Scalar::F32).map(Expr::<f32>::new));
        inside.select::<Float4>(texel, Float4::splat(0.0))
    }
}
