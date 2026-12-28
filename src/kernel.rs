//! The kernel language: Rust values that stand for values computed on the
//! device.
//!
//! Inside a function marked `#[kernel]`, `#[vertex]`, `#[fragment]` or
//! `#[function]`, ordinary Rust syntax is turned into calls of this module,
//! which record what the kernel does ([`crate::ir`]). Everything here can also
//! be called directly.

mod atomic;
mod condition;
mod expr;
mod flow;
mod handle;
mod index;
mod language;
mod math;
mod matrix;
mod operators;
mod place;
mod pointer;
mod seal;
mod shader;
mod texture;
mod tile;
mod types;
mod vector;
mod view;

pub use atomic::AtomicNumber;
pub use condition::{Condition, Merge};
pub use expr::Expr;
pub use flow::{Flow, KernelRange};
pub use handle::{Handle, HandleValue, Resource, TextureParameter};
pub use index::{Global, Group, Local, Subgroup};
pub use language::Language;
pub use math::Math;
pub use matrix::{Float4x4, Float4x4Value};
pub use operators::{Bits, Cast, Comparable};
pub(crate) use place::PlaceRoot;
pub use place::{BaseOf, Place, PlaceBase, Variable};
pub use pointer::{Pointer, PointerValue};
pub use shader::{Colors, FragmentInput, Shader, Vertex, VertexOutput};
pub(crate) use shader::{FragmentContext, VertexContext};
pub use texture::{
    Sampler, SamplerValue, StorageTexture2D, StorageTexture2DValue, Texture2D, Texture2DArray, Texture2DArrayValue,
    Texture2DValue, Texture3D, Texture3DValue, TextureCube, TextureCubeValue,
};
pub use tile::Tile;
pub(crate) use types::Value;
pub use types::{Argument, Element, Float, Integer, IntoValue, KernelType, Leaf, Number, Primitive, Real, Staged};
pub use vector::{
    Float2, Float3, Float4, Int2, Int3, Int4, PerComponent, UInt2, UInt3, UInt4, Vector, float2, float3, float4, int2,
    int3, int4, uint2, uint3, uint4,
};
pub use view::{IntoIndex, View};
