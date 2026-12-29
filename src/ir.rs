//! The intermediate representation every kernel is built into and every
//! backend compiles from.
//!
//! A [`Kernel`] is a tree of structured statements over scalar values. Values
//! are assigned once; what changes over time lives in [`Local`] variables,
//! shared (workgroup) arrays and buffers. Vectors and structures exist only in
//! the kernel language: here they are already split into scalars, which is what
//! every target computes with.
//!
//! - The definition, which all translators work from: [`Kernel`] and what it declares, its
//!   [`Statement`]s, the [`Op`]s that compute values, [`Address`]es, [`TextureOp`]s, [`Tile`]s
//!   and the [`Scalar`] types.
//! - Each kernel is recorded by a [`Builder`] for a [`Target`], checked by the [`Validator`]
//!   and cleaned up by the [`Optimizer`].
//! - After that some are rearranged: small workgroups are put together for GPUs
//!   ([`Gatherer`]), and loops are written so that they compare fewer indices (`loops`).

mod address;
mod builder;
mod evaluate;
mod gather;
mod kernel;
pub(crate) mod loops;
mod operation;
mod optimize;
mod scalar;
mod statement;
mod target;
mod texture;
mod tile;
mod validate;

pub use address::{Address, MemoryPlace, Root};
pub use builder::Builder;
pub use gather::Gatherer;
pub use kernel::{Access, HandleKind, Interface, Kernel, Local, Parameter, Shared, Stage, Varying};
pub use operation::{AtomicOp, BinaryOp, Builtin, CompareOp, Op, SubgroupOp, UnaryOp};
pub use optimize::Optimizer;
pub use scalar::{Constant, Scalar};
pub use statement::Statement;
pub use target::{HalfCast, Target, TextureModel};
pub use texture::{LevelOfDetail, TextureOp, TextureShape};
pub use tile::{Tile, TileShape, TileUse};
pub use validate::Validator;

/// A value, assigned exactly once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueID(pub u32);

/// A variable (or array of them) private to an invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LocalID(pub u32);

/// An array shared by a workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SharedID(pub u32);

/// A matrix tile variable, held across the lanes of a subgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileID(pub u32);

pub type Block = Vec<Statement>;
