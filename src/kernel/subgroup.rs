//! Invocations that run in lockstep, and what they compute together.

use super::{Expr, Integer, IntoValue, Local, Number, Scalar};
use crate::ir::{BinaryOp, Builder, Builtin, CompareOp, Op, SubgroupOp};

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
    pub fn and<T: Integer>(value: Expr<T>) -> Expr<T> {
        Self::reduce(SubgroupOp::And, value)
    }

    /// The bits that are one in any lane.
    pub fn or<T: Integer>(value: Expr<T>) -> Expr<T> {
        Self::reduce(SubgroupOp::Or, value)
    }

    /// The bits that are one in an odd number of lanes.
    pub fn xor<T: Integer>(value: Expr<T>) -> Expr<T> {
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
    pub fn shuffle<T: Number>(value: Expr<T>, lane: impl IntoValue<u32>) -> Expr<T> {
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

    fn reduce<T: Number>(op: SubgroupOp, value: Expr<T>) -> Expr<T> {
        if Builder::with(|b| b.target().reductions.contains(&T::SCALAR)) {
            return Expr::new(Builder::with(|b| b.emit(T::SCALAR, Op::Subgroup(op, value.id()))));
        }
        // All lanes have to get the same, so each may only use what others see of its value. Of a
        // half some targets keep more digits than that (`Shuffle` rounds), and a sum that is fused
        // with a product does so, too.
        if T::SCALAR == Scalar::F16 {
            return Self::reduce(op, value.cast::<f32>()).cast::<T>();
        }
        Builder::precisely(|| match op {
            SubgroupOp::InclusiveAdd => Self::scan(value),
            SubgroupOp::ExclusiveAdd => Self::scan(Self::below(value, 1)),
            _ => Self::reduce_by_shuffles(op, value),
        })
    }
}

/// The operations made of shuffles, for targets that do not have them for a type.
impl Subgroup {
    fn reduce_by_shuffles<T: Number>(op: SubgroupOp, value: Expr<T>) -> Expr<T> {
        let combine = match op {
            SubgroupOp::Add | SubgroupOp::InclusiveAdd | SubgroupOp::ExclusiveAdd => BinaryOp::Add,
            SubgroupOp::Mul => BinaryOp::Mul,
            SubgroupOp::Min => BinaryOp::Min,
            SubgroupOp::Max => BinaryOp::Max,
            SubgroupOp::And => BinaryOp::And,
            SubgroupOp::Or => BinaryOp::Or,
            SubgroupOp::Xor => BinaryOp::Xor,
        };
        let (size, lane) = (Self::size(), Self::lane());
        let invocations: u32 = Local::size().iter().product();
        if invocations.is_multiple_of(size) {
            // The upper half first, as targets do it that have such an operation.
            return Self::distances()
                .rev()
                .fold(value, |all, distance| all.binary(combine, Self::shuffle(all, lane ^ distance)));
        }
        // The last subgroup has fewer lanes. In place of the others stands something that changes
        // nothing: lane 0 is always there, and more of the same matters to sums and products only.
        let (own, first) = (Self::shuffle(value, 0), Self::id() * size);
        let nothing = match op {
            SubgroupOp::Add | SubgroupOp::Xor => T::from_f64(0.0).constant(),
            SubgroupOp::Mul => T::from_f64(1.0).constant(),
            _ => own,
        };
        (1..size).fold(own, |all, lane| {
            let exists = (first + lane).compare(CompareOp::Lt, invocations);
            all.binary(combine, exists.select::<T>(Self::shuffle(value, lane), nothing))
        })
    }

    /// The sum over this lane and all lower ones.
    fn scan<T: Number>(value: Expr<T>) -> Expr<T> {
        Self::distances().fold(value, |sum, distance| sum + Self::below(sum, distance))
    }

    /// The value of the lane `distance` below this one, or zero where there is none.
    fn below<T: Number>(value: Expr<T>, distance: u32) -> Expr<T> {
        let lane = Self::lane();
        let source = Self::shuffle(value, (lane - distance) & (Self::size() - 1));
        lane.compare(CompareOp::Ge, distance).select::<T>(source, T::from_f64(0.0))
    }

    /// 1, 2, 4 and so on, up to half of the subgroup.
    fn distances() -> impl DoubleEndedIterator<Item = u32> {
        (0..Self::size().ilog2()).map(|step| 1 << step)
    }
}
