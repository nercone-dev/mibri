//! Where an invocation is, and the workgroup it belongs to.

use super::{Expr, KernelType, Scalar, UInt3, Value, Vector, View};
use crate::ir::{Builder, Builtin, Op, Statement};

impl Expr<u32> {
    /// What the device tells an invocation.
    pub(super) fn builtin(builtin: Builtin) -> Self {
        Self::new(Builder::with(|b| b.emit(Scalar::U32, Op::Builtin(builtin))))
    }
}

/// The position of an invocation among all invocations of the dispatch.
#[derive(Debug)]
pub struct Global;

impl Global {
    /// The position, per axis.
    pub fn id() -> Value<UInt3> {
        let size = Local::size();
        let (group, local) = (Group::id(), Local::id());
        Vector(std::array::from_fn(|axis| {
            if size[axis] == 1 { group.0[axis] } else { group.0[axis] * size[axis] + local.0[axis] }
        }))
    }

    /// The number of invocations asked for, per axis. `u32::MAX` for a
    /// dispatch whose size the device reads from a buffer. In shaders, the width
    /// and height of the targets, and one.
    pub fn size() -> Value<UInt3> {
        Vector(std::array::from_fn(|axis| Expr::new(Builder::with(|b| b.dispatch_size(axis as u8)))))
    }
}

/// The position of an invocation in its workgroup.
#[derive(Debug)]
pub struct Local;

impl Local {
    /// The position, per axis.
    pub fn id() -> Value<UInt3> {
        let size = Self::size();
        let id = [0, 1, 2].map(|axis| Expr::builtin(Builtin::LocalID(axis)));
        Vector(std::array::from_fn(|axis| if size[axis] == 1 { 0u32.constant() } else { id[axis] }))
    }

    /// The position as one number: x first, then y, then z.
    pub fn index() -> Expr<u32> {
        let [x, y, _] = Self::size();
        let id = Self::id();
        id.0[0] + id.0[1] * x + id.0[2] * x.wrapping_mul(y)
    }

    /// Invocations in a workgroup, per axis.
    pub fn size() -> [u32; 3] {
        Builder::with(|b| b.kernel().workgroup)
    }
}

/// The workgroup: invocations that share memory and can wait for each other.
#[derive(Debug)]
pub struct Group;

impl Group {
    /// The position of the workgroup among all of the dispatch, per axis.
    pub fn id() -> Value<UInt3> {
        Vector([0, 1, 2].map(|axis| Expr::new(Builder::with(|b| b.group_id(axis)))))
    }

    /// The number of workgroups in the dispatch, per axis.
    pub fn count() -> Value<UInt3> {
        Vector([0, 1, 2].map(|axis| Expr::new(Builder::with(|b| b.group_count(axis)))))
    }

    /// Waits until every invocation of the workgroup is here; then what each
    /// wrote before is visible to all of them. Every invocation must get here,
    /// so conditions and loops around it must go the same way for the whole
    /// workgroup.
    pub fn barrier() {
        Builder::with(|b| b.push(Statement::Barrier));
    }

    /// An array the workgroup shares. Its contents are undefined at first.
    pub fn shared<T: KernelType>(length: u32) -> View<T> {
        View::shared(length)
    }
}
