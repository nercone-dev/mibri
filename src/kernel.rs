//! The kernel language: Rust values that stand for values computed on the
//! device.
//!
//! Inside a function marked `#[kernel]`, `#[vertex]`, `#[fragment]` or
//! `#[function]`, ordinary Rust syntax is turned into calls of this module,
//! which record what the kernel does ([`crate::ir`]). Everything here can also
//! be called directly.

mod expr;
mod flow;
mod handle;
mod index;
mod math;
mod memory;
mod shader;
mod tile;
mod types;
mod vector;

pub use expr::{Bits, Cast, Comparable, Condition, Expr, Language, Merge};
pub use flow::{Flow, KernelRange};
pub use handle::{
    Handle, HandleValue, Resource, Sampler, SamplerValue, StorageTexture2D, StorageTexture2DValue, Texture2D,
    Texture2DArray, Texture2DArrayValue, Texture2DValue, Texture3D, Texture3DValue, TextureCube, TextureCubeValue,
    TextureParameter,
};
pub use index::{Global, Group, Local, Subgroup};
pub use math::Math;
pub(crate) use memory::PlaceRoot;
pub use memory::{AtomicNumber, BaseOf, IntoIndex, Place, PlaceBase, Pointer, PointerValue, Variable, View};
pub use shader::{Colors, FragmentInput, Shader, Vertex, VertexOutput};
pub(crate) use shader::{FragmentContext, VertexContext};
pub use tile::Tile;
pub use types::{Argument, Element, Float, Integer, IntoValue, KernelType, Leaf, Number, Primitive, Real, Staged};
pub use vector::{
    Float2, Float3, Float4, Float4x4, Float4x4Value, Int2, Int3, Int4, PerComponent, UInt2, UInt3, UInt4, Vector,
    float2, float3, float4, int2, int3, int4, uint2, uint3, uint4,
};
