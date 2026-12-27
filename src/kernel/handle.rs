use super::{
    Argument, Expr, Float2, Float3, Float4, IntoValue, KernelType, Leaf, Place, PlaceBase, Shader, Staged, UInt2,
    UInt3, Vector,
};
use crate::ir::{
    Builder, HandleKind, LevelOfDetail, Scalar, Statement, TextureModel, TextureOp, TextureShape, ValueID,
};
use crate::program::Invocation;
use crate::texels::Texels;
use bytemuck::{Pod, Zeroable};
use std::fmt;
use std::marker::PhantomData;

type Value<T> = <T as KernelType>::Value;

/// A type that stands for a resource of the device: a kind of texture or a
/// sampler.
pub trait Resource: KernelType {
    /// What an argument of this type is.
    const KIND: HandleKind;

    /// The value a kernel uses the resource by.
    ///
    /// # Safety
    ///
    /// When the kernel runs, `bits` must be the bits of a [`Handle`] of a
    /// resource of this kind that the invocation keeps.
    unsafe fn open(bits: Expr<u64>) -> Self::Value;
}

/// A kind of texture.
pub trait TextureParameter: Resource {}

/// What stands for a texture or sampler in buffers and structures, for kernels
/// that choose among many. [`crate::Texture::handle`] and
/// [`crate::Sampler::handle`] give it.
#[repr(transparent)]
pub struct Handle<T> {
    bits: u64,
    of: PhantomData<fn() -> T>,
}

impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Handle<T> {}

impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Handle").field(&self.bits).finish()
    }
}

// SAFETY: a transparent `u64`; the marker has no size.
unsafe impl<T: 'static> Zeroable for Handle<T> {}
// SAFETY: as above, every bit pattern is a valid `u64`.
unsafe impl<T: 'static> Pod for Handle<T> {}

impl<T> Handle<T> {
    pub(crate) fn new(bits: u64) -> Self {
        Self { bits, of: PhantomData }
    }
}

// SAFETY: a transparent `u64`.
unsafe impl<T: Resource> KernelType for Handle<T> {
    const ALIGN: u32 = Scalar::U64.size();

    type Value = HandleValue<T>;
    type Place = Place<Self>;

    fn leaves(offset: u32, out: &mut Vec<Leaf>) {
        out.push(Leaf { scalar: Scalar::U64, offset });
    }

    unsafe fn from_leaves(leaves: &[ValueID]) -> HandleValue<T> {
        HandleValue { bits: Expr::new(leaves[0]), of: PhantomData }
    }

    fn to_leaves(value: &HandleValue<T>, out: &mut Vec<ValueID>) {
        out.push(value.bits.id());
    }

    unsafe fn place(base: PlaceBase) -> Place<Self> {
        Place::new(base)
    }

    fn constant(self) -> HandleValue<T> {
        HandleValue { bits: self.bits.constant(), of: PhantomData }
    }
}

impl<T: Resource> Argument for Handle<T> {
    type Host<'a> = Self;

    fn bind(host: Self, invocation: &mut Invocation) {
        invocation.data(&host);
    }
}

/// A [`Handle`] inside a kernel.
pub struct HandleValue<T> {
    bits: Expr<u64>,
    of: PhantomData<fn() -> T>,
}

impl<T> std::fmt::Debug for HandleValue<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("HandleValue").field(&self.bits).finish()
    }
}

impl<T> Clone for HandleValue<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for HandleValue<T> {}

impl<T: Resource> HandleValue<T> {
    /// The texture or sampler.
    ///
    /// # Safety
    ///
    /// When the kernel runs, the handle must be the one of a texture or
    /// sampler that the invocation was told it uses
    /// ([`Invocation::uses_texture`], [`Invocation::uses_sampler`]).
    pub unsafe fn open(self) -> T::Value {
        // SAFETY: passed on to the caller.
        unsafe { T::open(self.bits) }
    }
}

impl<T: Resource> IntoValue<Handle<T>> for HandleValue<T> {
    fn into_value(self) -> Self {
        self
    }
}

impl<T: Resource> Staged for HandleValue<T> {
    type Type = Handle<T>;

    fn stage(self) -> Self {
        self
    }
}

macro_rules! resource {
    ($(#[$doc:meta])* $name:ident, $value:ident, $host:ty, $kind:expr, |$bound:ident, $invocation:ident| $bind:expr) => {
        $(#[$doc])*
        ///
        /// It is a type of parameters, which the caller binds. Buffers hold a
        /// [`Handle`] of it instead.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name {}

        /// The same inside a kernel.
        #[derive(Clone, Copy, Debug)]
        pub struct $value {
            bits: Expr<u64>,
            /// The kernel it belongs to, see [`Builder::serial`].
            kernel: u64,
        }

        impl $value {
            fn new(bits: Expr<u64>) -> Self {
                Self { bits, kernel: Builder::with(|b| b.serial()) }
            }

            fn handle(self) -> Expr<u64> {
                Builder::with(|b| b.expect_own(self.kernel));
                self.bits
            }
        }

        impl Resource for $name {
            const KIND: HandleKind = $kind;

            unsafe fn open(bits: Expr<u64>) -> $value {
                $value::new(bits)
            }
        }

        // SAFETY: there are no values of the type in memory. Variables hold
        // their handles as `u64`.
        unsafe impl KernelType for $name {
            const PLAIN: bool = false;
            const ALIGN: u32 = Scalar::U64.size();

            type Value = $value;
            type Place = Place<Self>;

            fn leaves(offset: u32, out: &mut Vec<Leaf>) {
                out.push(Leaf { scalar: Scalar::U64, offset });
            }

            unsafe fn from_leaves(leaves: &[ValueID]) -> $value {
                $value::new(Expr::new(leaves[0]))
            }

            fn to_leaves(value: &$value, out: &mut Vec<ValueID>) {
                out.push(value.handle().id());
            }

            unsafe fn place(base: PlaceBase) -> Place<Self> {
                Place::new(base)
            }

            fn constant(self) -> $value {
                match self {}
            }
        }

        impl IntoValue<$name> for $value {
            fn into_value(self) -> Self {
                self
            }
        }

        impl Staged for $value {
            type Type = $name;

            fn stage(self) -> Self {
                self
            }
        }

        impl Argument for $name {
            type Host<'a> = &'a $host;

            fn bind($bound: &$host, $invocation: &mut Invocation) {
                $bind
            }

            fn parameter() -> $value {
                $value::new(Expr::new(Builder::with(|b| b.handle_parameter($kind))))
            }
        }
    };
}

resource!(
    /// A sampled two-dimensional texture.
    Texture2D,
    Texture2DValue,
    crate::Texture,
    HandleKind::Texture(TextureShape::D2),
    |t, i| i.texture::<Self>(t)
);
resource!(
    /// A sampled array of two-dimensional textures of one size.
    Texture2DArray,
    Texture2DArrayValue,
    crate::Texture,
    HandleKind::Texture(TextureShape::D2Array),
    |t, i| i.texture::<Self>(t)
);
resource!(
    /// A sampled three-dimensional texture.
    Texture3D,
    Texture3DValue,
    crate::Texture,
    HandleKind::Texture(TextureShape::D3),
    |t, i| i.texture::<Self>(t)
);
resource!(
    /// Six square textures around a point, sampled by direction.
    TextureCube,
    TextureCubeValue,
    crate::Texture,
    HandleKind::Texture(TextureShape::Cube),
    |t, i| i.texture::<Self>(t)
);
resource!(
    /// The first level of a texture that kernels read and write by texel.
    StorageTexture2D,
    StorageTexture2DValue,
    crate::Texture,
    HandleKind::Storage,
    |t, i| i.texture::<Self>(t)
);
resource!(
    /// How textures are filtered.
    Sampler,
    SamplerValue,
    crate::Sampler,
    HandleKind::Sampler,
    |s, i| i.sampler(s)
);

impl TextureParameter for Texture2D {}
impl TextureParameter for Texture2DArray {}
impl TextureParameter for Texture3D {}
impl TextureParameter for TextureCube {}
impl TextureParameter for StorageTexture2D {}

struct Emit;

impl Emit {
    fn texture(op: TextureOp, scalar: Scalar) -> [ValueID; 4] {
        Builder::with(|b| {
            let ids = std::array::from_fn(|_| b.new_value(scalar));
            b.push(Statement::Texture(ids, op));
            ids
        })
    }

    fn in_memory() -> bool {
        Builder::with(|b| b.target().textures == TextureModel::Memory)
    }

    fn sample(
        handle: Expr<u64>,
        sampler: SamplerValue,
        shape: TextureShape,
        at: [Expr<f32>; 3],
        layer: Expr<u32>,
        level: Option<Expr<f32>>,
    ) -> Value<Float4> {
        if level.is_none() {
            Shader::need_neighbours();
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
            level: level.map_or(LevelOfDetail::Automatic, |l| LevelOfDetail::Level(l.id())),
        };
        Vector(Self::texture(op, Scalar::F32).map(Expr::new))
    }

    fn load(handle: Expr<u64>, shape: TextureShape, at: [Expr<u32>; 3], level: Expr<u32>) -> Value<Float4> {
        if Self::in_memory() {
            return Texels::load(handle, shape == TextureShape::D3, at[0], at[1], at[2], level);
        }
        // Hardware leaves texels outside of the texture undefined.
        let size = Self::size(handle, shape);
        let one = 1u32.constant();
        let levels = size[3];
        let extent = |i: usize| (size[i] >> level.min(31)).max(1);
        let depth = if shape == TextureShape::D3 { extent(2) } else { size[2] };
        let limits = [extent(0), extent(1), if shape == TextureShape::D2 { one } else { depth }];
        let mut inside = level.compare(crate::ir::CompareOp::Lt, levels);
        for (at, limit) in at.iter().zip(limits) {
            inside = inside & at.compare(crate::ir::CompareOp::Lt, limit);
        }
        let safe = |v: Expr<u32>| inside.select::<u32>(v, 0).id();
        let op = TextureOp::Load { texture: handle.id(), shape, at: at.map(safe), level: safe(level) };
        let texel = Vector(Self::texture(op, Scalar::F32).map(Expr::<f32>::new));
        inside.select::<Float4>(texel, Float4::splat(0.0))
    }

    /// Width, height, depth or layers, and levels.
    fn size(handle: Expr<u64>, shape: TextureShape) -> [Expr<u32>; 4] {
        if Self::in_memory() {
            return Texels::size(handle);
        }
        Self::texture(TextureOp::Size { texture: handle.id(), shape }, Scalar::U32).map(Expr::new)
    }
}

fn zero<T: super::Number>() -> Expr<T> {
    T::from_f64(0.0).constant()
}

impl Texture2DValue {
    /// The filtered colour at `at`, where (0, 0) is the top left corner of the
    /// texture and (1, 1) the bottom right one. The mip level follows from the
    /// size of a pixel on the texture. Fragment shaders only.
    pub fn sample(self, sampler: SamplerValue, at: Value<Float2>) -> Value<Float4> {
        Emit::sample(self.handle(), sampler, TextureShape::D2, [at.x(), at.y(), zero()], zero(), None)
    }

    /// Like `sample`, from the mip level `level`.
    pub fn sample_level(self, sampler: SamplerValue, at: Value<Float2>, level: impl IntoValue<f32>) -> Value<Float4> {
        let level = Some(level.into_value());
        Emit::sample(self.handle(), sampler, TextureShape::D2, [at.x(), at.y(), zero()], zero(), level)
    }

    /// One texel; zero outside of the texture.
    pub fn load(self, at: Value<UInt2>, level: impl IntoValue<u32>) -> Value<Float4> {
        Emit::load(self.handle(), TextureShape::D2, [at.x(), at.y(), zero()], level.into_value())
    }

    /// Width and height of the first mip level.
    pub fn size(self) -> Value<UInt2> {
        let [width, height, ..] = Emit::size(self.handle(), TextureShape::D2);
        Vector([width, height])
    }

    /// The number of mip levels.
    pub fn levels(self) -> Expr<u32> {
        Emit::size(self.handle(), TextureShape::D2)[3]
    }
}

impl Texture2DArrayValue {
    /// See [`Texture2DValue::sample`]. A layer beyond the last one is the last
    /// one.
    pub fn sample(self, sampler: SamplerValue, at: Value<Float2>, layer: impl IntoValue<u32>) -> Value<Float4> {
        let layer = self.layer(layer.into_value());
        Emit::sample(self.handle(), sampler, TextureShape::D2Array, [at.x(), at.y(), zero()], layer, None)
    }

    /// Like [`sample`](Self::sample), from the mip level `level`.
    pub fn sample_level(
        self,
        sampler: SamplerValue,
        at: Value<Float2>,
        layer: impl IntoValue<u32>,
        level: impl IntoValue<f32>,
    ) -> Value<Float4> {
        let (layer, level) = (self.layer(layer.into_value()), Some(level.into_value()));
        Emit::sample(self.handle(), sampler, TextureShape::D2Array, [at.x(), at.y(), zero()], layer, level)
    }

    fn layer(self, layer: Expr<u32>) -> Expr<u32> {
        layer.min(self.layers() - 1)
    }

    /// One texel; zero outside of the texture and its layers.
    pub fn load(self, at: Value<UInt2>, layer: impl IntoValue<u32>, level: impl IntoValue<u32>) -> Value<Float4> {
        Emit::load(self.handle(), TextureShape::D2Array, [at.x(), at.y(), layer.into_value()], level.into_value())
    }

    /// Width and height of the first mip level.
    pub fn size(self) -> Value<UInt2> {
        let [width, height, ..] = Emit::size(self.handle(), TextureShape::D2Array);
        Vector([width, height])
    }

    /// The number of layers.
    pub fn layers(self) -> Expr<u32> {
        Emit::size(self.handle(), TextureShape::D2Array)[2]
    }
}

impl Texture3DValue {
    /// The colour at `at`, from (0, 0, 0) to (1, 1, 1). The mip level follows from the neighbouring pixels, so
    /// this only works in fragment shaders.
    pub fn sample(self, sampler: SamplerValue, at: Value<Float3>) -> Value<Float4> {
        Emit::sample(self.handle(), sampler, TextureShape::D3, at.0, zero(), None)
    }

    /// Like [`sample`](Self::sample), from the mip level `level`.
    pub fn sample_level(self, sampler: SamplerValue, at: Value<Float3>, level: impl IntoValue<f32>) -> Value<Float4> {
        Emit::sample(self.handle(), sampler, TextureShape::D3, at.0, zero(), Some(level.into_value()))
    }

    /// One texel; zero outside of the texture.
    pub fn load(self, at: Value<UInt3>, level: impl IntoValue<u32>) -> Value<Float4> {
        Emit::load(self.handle(), TextureShape::D3, at.0, level.into_value())
    }

    /// Width, height and depth of the first mip level.
    pub fn size(self) -> Value<UInt3> {
        let [width, height, depth, _] = Emit::size(self.handle(), TextureShape::D3);
        Vector([width, height, depth])
    }
}

impl TextureCubeValue {
    /// The colour in the direction `toward`, which need not be normalized.
    pub fn sample(self, sampler: SamplerValue, toward: Value<Float3>) -> Value<Float4> {
        Emit::sample(self.handle(), sampler, TextureShape::Cube, toward.0, zero(), None)
    }

    /// Like [`sample`](Self::sample), from the mip level `level`.
    pub fn sample_level(
        self,
        sampler: SamplerValue,
        toward: Value<Float3>,
        level: impl IntoValue<f32>,
    ) -> Value<Float4> {
        Emit::sample(self.handle(), sampler, TextureShape::Cube, toward.0, zero(), Some(level.into_value()))
    }
}

impl StorageTexture2DValue {
    /// Width and height.
    pub fn size(self) -> Value<UInt2> {
        if Emit::in_memory() {
            let [width, height, ..] = Texels::size(self.handle());
            return Vector([width, height]);
        }
        let op = TextureOp::StorageSize { texture: self.handle().id() };
        let [width, height, ..] = Emit::texture(op, Scalar::U32).map(Expr::new);
        Vector([width, height])
    }

    fn inside(self, at: Value<UInt2>) -> Expr<bool> {
        let size = self.size();
        at.x().compare(crate::ir::CompareOp::Lt, size.x()) & at.y().compare(crate::ir::CompareOp::Lt, size.y())
    }

    /// One texel; zero outside of the texture. What the kernel itself wrote to
    /// it can only be read by the next one: until then it is undefined.
    pub fn load(self, at: Value<UInt2>) -> Value<Float4> {
        if Emit::in_memory() {
            return Texels::load(self.handle(), false, at.x(), at.y(), zero(), zero());
        }
        let inside = self.inside(at);
        let safe = |v: Expr<u32>| inside.select::<u32>(v, 0).id();
        let op = TextureOp::LoadStorage { texture: self.handle().id(), at: [safe(at.x()), safe(at.y())] };
        let texel = Vector(Emit::texture(op, Scalar::F32).map(Expr::<f32>::new));
        inside.select::<Float4>(texel, Float4::splat(0.0))
    }

    /// Writes one texel; does nothing outside of the texture.
    pub fn store(self, at: Value<UInt2>, color: impl IntoValue<Float4>) {
        let color = color.into_value();
        super::Flow::if_then(self.inside(at), || {
            let texture = self.handle();
            if Emit::in_memory() {
                Texels::store(texture, at.x(), at.y(), color);
            } else {
                let (texture, at, value) = (texture.id(), [at.x().id(), at.y().id()], color.0.map(Expr::id));
                Builder::with(|b| b.push(Statement::StoreTexture { texture, at, value }));
            }
        });
    }
}
