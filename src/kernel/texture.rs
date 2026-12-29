//! Textures and samplers.

mod access;

use super::implement::reference;
use super::{
    Argument, Expr, Float2, Float3, Float4, Flow, IntoValue, Resource, Scalar, TextureParameter, UInt2, UInt3, Value,
    Vector,
};
use crate::invocation::Invocation;
use crate::ir::{Builder, CompareOp, HandleKind, Statement, TextureOp, TextureShape};
use crate::texture::Texels;
use access::TextureAccess;

/// `Type, TypeValue, kind, what the host has as the method of Invocation that takes it`
macro_rules! resource {
    ($(#[$doc:meta])* $name:ident, $value:ident, $kind:expr, $host:ty as $bind:path) => {
        $(#[$doc])*
        ///
        /// It is a type of parameters, which the caller binds. Buffers hold a
        /// [`Handle`](super::Handle) of it instead.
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

        impl $name {
            fn bits(self) -> u64 {
                match self {}
            }
        }

        reference! {
            impl[] $name as $value;
            plain: false, bits: $name::bits, wrap: $value::new, unwrap: $value::handle
        }

        impl Resource for $name {
            const KIND: HandleKind = $kind;

            unsafe fn open(bits: Expr<u64>) -> $value {
                $value::new(bits)
            }
        }

        impl Argument for $name {
            type Host<'a> = &'a $host;

            fn bind(host: &$host, invocation: &mut Invocation) {
                $bind(invocation, host);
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
    HandleKind::Texture(TextureShape::D2),
    crate::Texture as Invocation::texture::<Self>
);
resource!(
    /// A sampled array of two-dimensional textures of one size.
    Texture2DArray,
    Texture2DArrayValue,
    HandleKind::Texture(TextureShape::D2Array),
    crate::Texture as Invocation::texture::<Self>
);
resource!(
    /// A sampled three-dimensional texture.
    Texture3D,
    Texture3DValue,
    HandleKind::Texture(TextureShape::D3),
    crate::Texture as Invocation::texture::<Self>
);
resource!(
    /// Six square textures around a point, sampled by direction.
    TextureCube,
    TextureCubeValue,
    HandleKind::Texture(TextureShape::Cube),
    crate::Texture as Invocation::texture::<Self>
);
resource!(
    /// The first level of a texture that kernels read and write by texel.
    StorageTexture2D,
    StorageTexture2DValue,
    HandleKind::Storage,
    crate::Texture as Invocation::texture::<Self>
);
resource!(
    /// How textures are filtered.
    Sampler,
    SamplerValue,
    HandleKind::Sampler,
    crate::Sampler as Invocation::sampler
);

impl TextureParameter for Texture2D {}
impl TextureParameter for Texture2DArray {}
impl TextureParameter for Texture3D {}
impl TextureParameter for TextureCube {}
impl TextureParameter for StorageTexture2D {}

impl Texture2DValue {
    fn access(self) -> TextureAccess {
        TextureAccess { handle: self.handle(), shape: TextureShape::D2 }
    }

    /// The filtered colour at `at`, where (0, 0) is the top left corner of the
    /// texture and (1, 1) the bottom right one. The mip level follows from the
    /// size of a pixel on the texture. Fragment shaders only.
    pub fn sample(self, sampler: SamplerValue, at: Value<Float2>) -> Value<Float4> {
        self.access().sample(sampler, TextureAccess::plane(at), TextureAccess::zero(), None)
    }

    /// Like `sample`, from the mip level `level`.
    pub fn sample_level(self, sampler: SamplerValue, at: Value<Float2>, level: impl IntoValue<f32>) -> Value<Float4> {
        let level = Some(level.into_value());
        self.access().sample(sampler, TextureAccess::plane(at), TextureAccess::zero(), level)
    }

    /// One texel; zero outside of the texture.
    pub fn load(self, at: Value<UInt2>, level: impl IntoValue<u32>) -> Value<Float4> {
        self.access().load(TextureAccess::plane(at), level.into_value())
    }

    /// Width and height of the first mip level.
    pub fn size(self) -> Value<UInt2> {
        let [width, height, ..] = self.access().size();
        Vector([width, height])
    }

    /// The number of mip levels.
    pub fn levels(self) -> Expr<u32> {
        self.access().size()[3]
    }
}

impl Texture2DArrayValue {
    fn access(self) -> TextureAccess {
        TextureAccess { handle: self.handle(), shape: TextureShape::D2Array }
    }

    /// See [`Texture2DValue::sample`]. A layer beyond the last one is the last
    /// one.
    pub fn sample(self, sampler: SamplerValue, at: Value<Float2>, layer: impl IntoValue<u32>) -> Value<Float4> {
        let layer = self.layer(layer.into_value());
        self.access().sample(sampler, TextureAccess::plane(at), layer, None)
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
        self.access().sample(sampler, TextureAccess::plane(at), layer, level)
    }

    fn layer(self, layer: Expr<u32>) -> Expr<u32> {
        layer.min(self.layers() - 1)
    }

    /// One texel; zero outside of the texture and its layers.
    pub fn load(self, at: Value<UInt2>, layer: impl IntoValue<u32>, level: impl IntoValue<u32>) -> Value<Float4> {
        self.access().load([at.x(), at.y(), layer.into_value()], level.into_value())
    }

    /// Width and height of the first mip level.
    pub fn size(self) -> Value<UInt2> {
        let [width, height, ..] = self.access().size();
        Vector([width, height])
    }

    /// The number of layers.
    pub fn layers(self) -> Expr<u32> {
        self.access().size()[2]
    }
}

impl Texture3DValue {
    fn access(self) -> TextureAccess {
        TextureAccess { handle: self.handle(), shape: TextureShape::D3 }
    }

    /// The colour at `at`, from (0, 0, 0) to (1, 1, 1). The mip level follows from the neighbouring pixels, so
    /// this only works in fragment shaders.
    pub fn sample(self, sampler: SamplerValue, at: Value<Float3>) -> Value<Float4> {
        self.access().sample(sampler, at.0, TextureAccess::zero(), None)
    }

    /// Like [`sample`](Self::sample), from the mip level `level`.
    pub fn sample_level(self, sampler: SamplerValue, at: Value<Float3>, level: impl IntoValue<f32>) -> Value<Float4> {
        self.access().sample(sampler, at.0, TextureAccess::zero(), Some(level.into_value()))
    }

    /// One texel; zero outside of the texture.
    pub fn load(self, at: Value<UInt3>, level: impl IntoValue<u32>) -> Value<Float4> {
        self.access().load(at.0, level.into_value())
    }

    /// Width, height and depth of the first mip level.
    pub fn size(self) -> Value<UInt3> {
        let [width, height, depth, _] = self.access().size();
        Vector([width, height, depth])
    }
}

impl TextureCubeValue {
    fn access(self) -> TextureAccess {
        TextureAccess { handle: self.handle(), shape: TextureShape::Cube }
    }

    /// The colour in the direction `toward`, which need not be normalized.
    pub fn sample(self, sampler: SamplerValue, toward: Value<Float3>) -> Value<Float4> {
        self.access().sample(sampler, toward.0, TextureAccess::zero(), None)
    }

    /// Like [`sample`](Self::sample), from the mip level `level`.
    pub fn sample_level(
        self,
        sampler: SamplerValue,
        toward: Value<Float3>,
        level: impl IntoValue<f32>,
    ) -> Value<Float4> {
        self.access().sample(sampler, toward.0, TextureAccess::zero(), Some(level.into_value()))
    }
}

impl StorageTexture2DValue {
    /// Width and height.
    pub fn size(self) -> Value<UInt2> {
        if TextureAccess::in_memory() {
            let [width, height, ..] = Texels::size(self.handle());
            return Vector([width, height]);
        }
        let op = TextureOp::StorageSize { texture: self.handle().id() };
        let [width, height, ..] = TextureAccess::record(op, Scalar::U32).map(Expr::new);
        Vector([width, height])
    }

    fn inside(self, at: Value<UInt2>) -> Expr<bool> {
        let size = self.size();
        at.x().compare(CompareOp::Lt, size.x()) & at.y().compare(CompareOp::Lt, size.y())
    }

    /// One texel; zero outside of the texture. What the kernel itself wrote to
    /// it can only be read by the next one: until then it is undefined.
    pub fn load(self, at: Value<UInt2>) -> Value<Float4> {
        if TextureAccess::in_memory() {
            return Texels::load(self.handle(), false, at.x(), at.y(), TextureAccess::zero(), TextureAccess::zero());
        }
        let inside = self.inside(at);
        TextureAccess::texel_where(inside, |safe| TextureOp::LoadStorage {
            texture: self.handle().id(),
            at: at.0.map(safe),
        })
    }

    /// Writes one texel; does nothing outside of the texture.
    pub fn store(self, at: Value<UInt2>, color: impl IntoValue<Float4>) {
        let color = color.into_value();
        Flow::if_then(self.inside(at), || {
            let texture = self.handle();
            if TextureAccess::in_memory() {
                Texels::store(texture, at.x(), at.y(), color);
            } else {
                let (texture, at, value) = (texture.id(), [at.x().id(), at.y().id()], color.0.map(Expr::id));
                Builder::with(|b| b.push(Statement::StoreTexture { texture, at, value }));
            }
        });
    }
}
