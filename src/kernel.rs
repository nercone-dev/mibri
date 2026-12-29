//! The kernel language: Rust values that stand for values computed on the
//! device.
//!
//! Inside a function marked `#[kernel]`, `#[vertex]`, `#[fragment]` or
//! `#[function]`, ordinary Rust syntax is turned into calls of this module,
//! which record what the kernel does ([`crate::ir`]). Everything here can also
//! be called directly.
//!
//! | | |
//! |---|---|
//! | Types | [`KernelType`] ties a type of the host to its values (`Value`: [`Expr`], [`Vector`], ...) and its places in memory (`Place`: [`Place`], ...). [`Number`], [`Integer`], [`Float`] and [`Real`] are what generic kernels ask of a type |
//! | Memory | [`View`] is a buffer or array, [`Variable`] what can be read and assigned to, [`Pointer`] and [`Handle`] lead from one buffer to other resources |
//! | Control flow | [`Flow`] |
//! | Operators | Rust's own, and [`Language`] for those that Rust cannot overload |
//! | Position | [`Global`], [`Group`], [`Local`] and [`Subgroup`] |
//! | Shaders | [`Vertex`], [`FragmentInput`], [`Shader`], textures and samplers |

mod atomic;
pub(crate) mod condition;
mod expr;
mod flow;
mod handle;
mod implement;
pub(crate) mod language;
mod math;
mod matrix;
mod operators;
pub(crate) mod place;
mod pointer;
mod seal;
pub(crate) mod shader;
mod subgroup;
mod texture;
mod tile;
pub(crate) mod types;
mod vector;
mod view;
mod workgroup;

pub use crate::ir::{Scalar, TileShape};
pub use atomic::AtomicNumber;
pub use expr::Expr;
pub use flow::{Flow, KernelRange};
pub use handle::{Handle, HandleValue, Resource, TextureParameter};
pub use language::Language;
pub use math::Math;
pub use matrix::{Float4x4, Float4x4Value};
pub use operators::Bits;
pub use place::{Place, Variable};
pub use pointer::{Pointer, PointerValue};
pub use shader::{FragmentInput, Shader, Vertex};
pub use subgroup::Subgroup;
pub use texture::{
    Sampler, SamplerValue, StorageTexture2D, StorageTexture2DValue, Texture2D, Texture2DArray, Texture2DArrayValue,
    Texture2DValue, Texture3D, Texture3DValue, TextureCube, TextureCubeValue,
};
pub use tile::Tile;
pub use types::{Argument, Element, Float, Integer, IntoValue, KernelType, Number, Primitive, Real};
pub use vector::{
    Float2, Float3, Float4, Int2, Int3, Int4, PerComponent, UInt2, UInt3, UInt4, Vector, float2, float3, float4, int2,
    int3, int4, uint2, uint3, uint4,
};
pub use view::{IntoIndex, View};
pub use workgroup::{Global, Group, Local};

// What only Mibri and its macros name. `crate::support` gives the macros their part of it.
pub(crate) use place::PlaceRoot;
pub(crate) use shader::{FragmentContext, VertexContext};
pub(crate) use types::Value;
