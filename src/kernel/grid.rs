use super::{Expr, Vector3};
use crate::ir::{Axis, Builder, Operation};

/// The grid of invocations that a kernel runs in.
#[derive(Debug)]
pub struct Grid;

impl Grid {
    fn vector(operation: impl Fn(Axis) -> Operation) -> Vector3<Expr<u32>> {
        let part = |axis| Expr::from_value(Builder::with(|builder| builder.compute(operation(axis))));
        Vector3 { x: part(Axis::X), y: part(Axis::Y), z: part(Axis::Z) }
    }

    /// The position of this invocation.
    pub fn id() -> Vector3<Expr<u32>> {
        Self::vector(Operation::Id)
    }

    /// The number of invocations along each direction.
    pub fn size() -> Vector3<Expr<u32>> {
        Self::vector(Operation::Size)
    }
}

/// The checks of indices.
#[derive(Debug)]
pub struct Bounds;

impl Bounds {
    /// Records `work` without checks of the indices of buffers and arrays.
    ///
    /// # Safety
    ///
    /// Every index that `work` uses has to be inside, in every invocation that the
    /// kernel is ever run with. One outside reads or writes memory that belongs to
    /// something else.
    pub unsafe fn unchecked<R>(work: impl FnOnce() -> R) -> R {
        struct Scope;
        impl Drop for Scope {
            fn drop(&mut self) {
                // SAFETY: this only turns the checks on again.
                Builder::with(|builder| unsafe { builder.set_unchecked(false) });
            }
        }
        // SAFETY: the caller's promise.
        Builder::with(|builder| unsafe { builder.set_unchecked(true) });
        let _scope = Scope;
        work()
    }
}
