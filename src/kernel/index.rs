//! Where an invocation is.

use super::{Expr, KernelType, Number, UInt3, Vector, View};
use crate::ir::{BinaryOp, Builder, Builtin, Op, Scalar, Statement, SubgroupOp};

impl Expr<u32> {
    /// What the device tells an invocation.
    fn builtin(builtin: Builtin) -> Self {
        Self::new(Builder::with(|b| b.emit(Scalar::U32, Op::Builtin(builtin))))
    }
}

impl Vector<Expr<u32>, 3> {
    fn builtins(axis: impl Fn(u8) -> Builtin) -> Self {
        Self([0, 1, 2].map(|index| Expr::builtin(axis(index))))
    }
}

/// The position of an invocation among all invocations of the dispatch.
#[derive(Debug)]
pub struct Global;

impl Global {
    /// The position, per axis.
    pub fn id() -> <UInt3 as KernelType>::Value {
        let size = Builder::with(|b| b.kernel().workgroup);
        let (group, local) = (Group::id(), Local::id());
        Vector(std::array::from_fn(|axis| {
            if size[axis] == 1 { group.0[axis] } else { group.0[axis] * size[axis] + local.0[axis] }
        }))
    }

    /// The number of invocations asked for, per axis. `u32::MAX` for a
    /// dispatch whose size the device reads from a buffer. In shaders, the width
    /// and height of the targets, and one.
    pub fn size() -> <UInt3 as KernelType>::Value {
        Vector(std::array::from_fn(|axis| Expr::new(Builder::with(|b| b.dispatch_size(axis as u8)))))
    }
}

/// The position of an invocation in its workgroup.
#[derive(Debug)]
pub struct Local;

impl Local {
    /// The position, per axis.
    pub fn id() -> <UInt3 as KernelType>::Value {
        let size = Builder::with(|b| b.kernel().workgroup);
        let id = Vector::builtins(Builtin::LocalID);
        Vector(std::array::from_fn(|axis| if size[axis] == 1 { 0u32.constant() } else { id.0[axis] }))
    }

    /// The position as one number: x first, then y, then z.
    pub fn index() -> Expr<u32> {
        let [x, y, _] = Builder::with(|b| b.kernel().workgroup);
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
    pub fn id() -> <UInt3 as KernelType>::Value {
        Vector([0, 1, 2].map(|axis| Expr::new(Builder::with(|b| b.group_id(axis)))))
    }

    /// The number of workgroups in the dispatch, per axis.
    pub fn count() -> <UInt3 as KernelType>::Value {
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

/// The subgroup: invocations that run in lockstep, one per lane.
///
/// Its operations need every lane of the subgroup: under a condition that
/// only some lanes meet, their results are undefined. Lanes follow
/// [`Local::index`]: lane `n` of subgroup `s` is invocation
/// `s * size + n`. The workgroup size should be a multiple of the subgroup's.
#[derive(Debug)]
pub struct Subgroup;

impl Subgroup {
    /// The lane that the invocation runs in, from zero on.
    pub fn lane() -> Expr<u32> {
        Expr::builtin(Builtin::Lane)
    }

    /// Lanes in a subgroup, known while the kernel is built.
    pub fn size() -> u32 {
        Builder::with(|b| b.target().subgroup_size)
    }

    /// The position of the subgroup in its workgroup.
    pub fn id() -> Expr<u32> {
        Expr::builtin(Builtin::SubgroupID)
    }

    /// The number of subgroups in a workgroup.
    pub fn count() -> Expr<u32> {
        Expr::builtin(Builtin::SubgroupCount)
    }

    fn reduce<T: Number>(op: SubgroupOp, value: Expr<T>) -> Expr<T> {
        let (has_it, size) = Builder::with(|b| (b.target().reductions.contains(&T::SCALAR), b.target().subgroup_size));
        if has_it {
            return Expr::new(Builder::with(|b| b.emit(T::SCALAR, Op::Subgroup(op, value.id()))));
        }
        // All lanes have to get the same, so each may only use what others see of its value. Of a
        // half some targets keep more digits than that (`Shuffle` rounds), and a sum that is fused
        // with a product does so, too.
        if T::SCALAR == Scalar::F16 {
            return Self::reduce(op, value.cast::<f32>()).cast::<T>();
        }
        Builder::precisely(|| Self::reduce_by_shuffles(op, value, size))
    }

    fn reduce_by_shuffles<T: Number>(op: SubgroupOp, value: Expr<T>, size: u32) -> Expr<T> {
        let combine = match op {
            SubgroupOp::Add | SubgroupOp::InclusiveAdd | SubgroupOp::ExclusiveAdd => BinaryOp::Add,
            SubgroupOp::Mul => BinaryOp::Mul,
            SubgroupOp::Min => BinaryOp::Min,
            SubgroupOp::Max => BinaryOp::Max,
            SubgroupOp::And => BinaryOp::And,
            SubgroupOp::Or => BinaryOp::Or,
            SubgroupOp::Xor => BinaryOp::Xor,
        };
        let lane = Self::lane();
        let steps = (0..size.ilog2()).map(|step| 1u32 << step);
        if !matches!(op, SubgroupOp::InclusiveAdd | SubgroupOp::ExclusiveAdd) {
            let invocations: u32 = Local::size().iter().product();
            if !invocations.is_multiple_of(size) {
                // The last subgroup has fewer lanes. In place of the others
                // stands something that changes nothing: lane 0 is always
                // there, and more of the same matters to sums and products only.
                let (own, first) = (Self::shuffle(value, 0), Self::id() * size);
                let nothing = match op {
                    SubgroupOp::Add | SubgroupOp::Xor => T::from_f64(0.0).constant(),
                    SubgroupOp::Mul => T::from_f64(1.0).constant(),
                    _ => own,
                };
                return (1..size).fold(own, |all, lane| {
                    let exists = (first + lane).compare(crate::ir::CompareOp::Lt, invocations);
                    all.binary(combine, exists.select::<T>(Self::shuffle(value, lane), nothing))
                });
            }
            // The upper half first, as targets do it that have such an operation.
            return steps.rev().fold(value, |v, distance| v.binary(combine, Self::shuffle(v, lane ^ distance)));
        }
        let zero = T::from_f64(0.0);
        let below = |v: Expr<T>, distance: u32| {
            let source = Self::shuffle(v, (lane - distance) & (size - 1));
            lane.compare(crate::ir::CompareOp::Ge, distance).select::<T>(source, zero)
        };
        let first = if op == SubgroupOp::ExclusiveAdd { below(value, 1) } else { value };
        steps.fold(first, |v, distance| v + below(v, distance))
    }

    /// The sum over all lanes.
    pub fn add<T: Number>(value: Expr<T>) -> Expr<T> {
        Self::reduce(SubgroupOp::Add, value)
    }

    /// The product over all lanes.
    pub fn mul<T: Number>(value: Expr<T>) -> Expr<T> {
        Self::reduce(SubgroupOp::Mul, value)
    }

    /// The smallest value of all lanes. NaN counts as nothing.
    pub fn min<T: Number>(value: Expr<T>) -> Expr<T> {
        Self::reduce(SubgroupOp::Min, value)
    }

    /// The largest value of all lanes. NaN counts as nothing.
    pub fn max<T: Number>(value: Expr<T>) -> Expr<T> {
        Self::reduce(SubgroupOp::Max, value)
    }

    /// The bits that are one in all lanes.
    pub fn and<T: super::Integer>(value: Expr<T>) -> Expr<T> {
        Self::reduce(SubgroupOp::And, value)
    }

    /// The bits that are one in any lane.
    pub fn or<T: super::Integer>(value: Expr<T>) -> Expr<T> {
        Self::reduce(SubgroupOp::Or, value)
    }

    /// The bits that are one in an odd number of lanes.
    pub fn xor<T: super::Integer>(value: Expr<T>) -> Expr<T> {
        Self::reduce(SubgroupOp::Xor, value)
    }

    /// The sum over this lane and all lower ones.
    pub fn inclusive_add<T: Number>(value: Expr<T>) -> Expr<T> {
        Self::reduce(SubgroupOp::InclusiveAdd, value)
    }

    /// The sum over all lower lanes.
    pub fn exclusive_add<T: Number>(value: Expr<T>) -> Expr<T> {
        Self::reduce(SubgroupOp::ExclusiveAdd, value)
    }

    /// The value of the lane `lane`, which counts modulo the subgroup size. That of a lane
    /// that does not exist, in the last subgroup of a workgroup, is undefined.
    pub fn shuffle<T: Number>(value: Expr<T>, lane: impl super::IntoValue<u32>) -> Expr<T> {
        let (lane, last) = (lane.into_value(), Self::size() - 1);
        let lane = if Builder::with(|b| b.maximum(lane.id())) > last { lane & last } else { lane };
        Expr::new(Builder::with(|b| b.shuffle(value.id(), lane.id())))
    }

    /// Whether any lane has true.
    pub fn any(value: Expr<bool>) -> Expr<bool> {
        Expr::new(Builder::with(|b| b.emit(Scalar::Bool, Op::Any(value.id()))))
    }

    /// Whether all lanes have true.
    pub fn all(value: Expr<bool>) -> Expr<bool> {
        Expr::new(Builder::with(|b| b.emit(Scalar::Bool, Op::All(value.id()))))
    }
}
