//! The intermediate representation every kernel is built into and every
//! backend compiles from.
//!
//! A [`Kernel`] is a tree of structured statements over scalar values. Values
//! are assigned once; what changes over time lives in [`Local`] variables,
//! shared (workgroup) arrays and buffers. Vectors and structures exist only in
//! the kernel language: here they are already split into scalars, which is what
//! every target computes with.

mod builder;
mod evaluate;
mod gather;
mod kernel;
pub(crate) mod loops;
mod operation;
mod optimize;
mod scalar;
mod statement;
mod validate;

pub use kernel::{Access, HandleKind, Interface, Kernel, Local, Parameter, Shared, Stage, Tile, Varying};
pub use operation::{
    Address, AtomicOp, BinaryOp, Builtin, CompareOp, LevelOfDetail, MemoryPlace, Op, Root, SubgroupOp, TextureOp,
    TextureShape, UnaryOp,
};
pub use scalar::{Constant, Scalar};
pub use statement::{Statement, TileUse};

pub use builder::{Builder, HalfCast, Target, TextureModel, TileShape};
pub use gather::Gatherer;
pub use optimize::Optimizer;
use std::hash::Hash;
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
