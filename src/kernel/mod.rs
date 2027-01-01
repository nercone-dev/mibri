//! The kernel language: what the body of a `#[kernel]` computes with.
//!
//! A kernel is recorded, not run: its values are [`Expr`]s, and computing with
//! them adds operations to the kernel ([`crate::ir::Builder`]).

mod array;
mod expr;
mod grid;
mod math;
mod merge;
mod primitive;
mod types;
mod vector;
mod view;

pub use array::Array;
pub use expr::Expr;
pub use grid::{Bounds, Grid};
pub use merge::{Lift, Merge};
pub use primitive::{AtomicInteger, Bits, Float, Integer, Number, Primitive, Signed};
pub use types::{KernelType, Layout};
pub use vector::{Float2, Float3, Float4, Int2, Int3, Int4, Real, UInt2, UInt3, UInt4, Vector2, Vector3, Vector4};
pub use view::{Atomic, View, ViewMut};
