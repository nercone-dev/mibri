//! Variables, branches and loops.

use super::condition::{Condition, Merge};
use super::place::{BaseOf, PlaceBase};
use super::types::Staged;
use super::{Expr, Integer, IntoValue, KernelType, PlaceRoot, View};
use crate::ir::{BinaryOp, Block, Builder, CompareOp, Constant, LocalID, Scalar, Statement, ValueID};

/// Statements of the kernel language.
#[derive(Debug)]
pub struct Flow;

/// Variables.
impl Flow {
    /// `let mut name = value;`
    pub fn variable<V: Staged>(value: V) -> <V::Type as KernelType>::Place {
        let mut leaves = Vec::new();
        V::Type::to_leaves(&value.stage(), &mut leaves);
        let base = Self::reserve::<V::Type>().get();
        Builder::with(|b| {
            let PlaceRoot::Local { first, .. } = base.root else { return };
            for (id, value) in (first.0..).zip(leaves) {
                b.push(Statement::StoreLocal { id: LocalID(id), index: None, value });
            }
        });
        // SAFETY: the variables were reserved for this type.
        unsafe { V::Type::place(base) }
    }

    /// Makes a variable for each leaf of the type, with undefined contents.
    pub(super) fn reserve<T: KernelType>() -> BaseOf<T> {
        let leaves = T::leaf_list();
        Builder::with(|b| {
            let ids: Vec<_> = leaves.iter().map(|leaf| b.local(leaf.scalar, None)).collect();
            let base = PlaceBase {
                root: PlaceRoot::Local { first: ids[0], index: None, block: b.innermost() },
                leaf: 0,
                kernel: b.serial(),
            };
            // SAFETY: there is a variable for each leaf, one after the other.
            unsafe { BaseOf::new(base) }
        })
    }

    /// The value whose scalars are all zero.
    ///
    /// # Safety
    ///
    /// The type must be [`PLAIN`](KernelType::PLAIN).
    pub(crate) unsafe fn zero<T: KernelType>() -> T::Value {
        let zeros: Vec<_> = Builder::with(|b| {
            T::leaf_list().iter().map(|leaf| b.constant(Constant { scalar: leaf.scalar, bits: 0 })).collect()
        });
        // SAFETY: passed on to the caller.
        unsafe { T::from_leaves(&zeros) }
    }

    /// `let mut name = [value; length];`
    pub fn array<V: Staged>(value: V, length: u32) -> View<V::Type> {
        let value = value.stage();
        let array = View::unfilled(length);
        array.fill(length, value);
        array
    }
}

/// Branches and loops.
impl Flow {
    /// What `body` records, as a block of its own instead of a part of the current one.
    pub(crate) fn block<R>(body: impl FnOnce() -> R) -> (R, Block) {
        Builder::with(Builder::open);
        let result = body();
        (result, Builder::with(Builder::close))
    }

    /// `if condition { then } else { otherwise }`
    pub fn if_else<R: Merge>(condition: impl Condition, then: impl FnOnce() -> R, otherwise: impl FnOnce() -> R) -> R {
        condition.choose(then, otherwise)
    }

    /// `if condition { then }`
    pub fn if_then(condition: impl Condition, then: impl FnOnce()) {
        condition.choose(then, || ());
    }

    /// `while condition { body }`
    pub fn while_loop<C: Condition>(condition: impl FnOnce() -> C, body: impl FnOnce()) {
        let (condition, head) = Self::block(|| condition().into_expr().id());
        let ((), body) = Self::block(body);
        Builder::with(|b| b.push(Statement::While { head, condition, body }));
    }

    /// `start..end`
    pub fn range<T: Integer>(start: impl IntoValue<T>, end: impl IntoValue<T>) -> KernelRange<T> {
        KernelRange { start: start.into_value(), end: end.into_value(), step: None, reversed: false }
    }

    /// `for index in range { body }`
    pub fn for_each<T: Integer>(range: KernelRange<T>, body: impl FnOnce(Expr<T>)) {
        let KernelRange { start, end, step, reversed } = range;
        if step.is_none() && !reversed {
            return Self::count(T::SCALAR, start.id(), end.id(), |index| body(Expr::new(index)));
        }
        // Counting the rounds instead of adding up the steps cannot overflow. There
        // may be more of them than a signed type can count.
        let step = step.unwrap_or(T::from_f64(1.0).constant());
        let unsigned = T::SCALAR.unsigned();
        let rounds = Self::rounds(start, end, step);
        let first = Builder::with(|b| b.constant(Constant::integer(unsigned, 0)));
        Self::count(unsigned, first, rounds, |round| {
            let round = Builder::with(|b| {
                let round = if reversed {
                    let one = b.constant(Constant::integer(unsigned, 1));
                    let last = b.binary(BinaryOp::Sub, rounds, one);
                    b.binary(BinaryOp::Sub, last, round)
                } else {
                    round
                };
                b.bitcast(round, T::SCALAR)
            });
            let index = start + Expr::<T>::new(round) * step;
            Self::limit(index.id(), end.id());
            body(index);
        });
    }

    /// How often a loop from `start` to `end` runs, as an unsigned number:
    /// `(end - start - 1) / step + 1`, or 0 if there is nothing between them.
    fn rounds<T: Integer>(start: Expr<T>, end: Expr<T>, step: Expr<T>) -> ValueID {
        let unsigned = T::SCALAR.unsigned();
        Builder::with(|b| {
            let is_empty = b.compare(CompareOp::Ge, start.id(), end.id());
            let one = b.constant(Constant::integer(unsigned, 1));
            let zero = b.constant(Constant::integer(unsigned, 0));
            let length = b.binary(BinaryOp::Sub, end.id(), start.id());
            let length = b.bitcast(length, unsigned);
            let last = b.binary(BinaryOp::Sub, length, one);
            let step = b.bitcast(step.id(), unsigned);
            let steps = b.binary(BinaryOp::Div, last, step);
            let rounds = b.binary(BinaryOp::Add, steps, one);
            b.select(is_empty, zero, rounds)
        })
    }

    /// The loop of the representation, which counts from `start` to `end` by ones.
    fn count(scalar: Scalar, start: ValueID, end: ValueID, body: impl FnOnce(ValueID)) {
        let index = Builder::with(|b| b.new_value(scalar));
        let ((), body) = Self::block(|| {
            Self::limit(index, end);
            body(index);
        });
        Builder::with(|b| b.push(Statement::For { index, start, end, body }));
    }

    /// Notes that an index is less than the end of its range.
    fn limit(index: ValueID, end: ValueID) {
        Builder::with(|b| {
            let end = b.maximum(end);
            if b.scalar(index) == Scalar::U32 && end < u32::MAX {
                b.limit(index, end.saturating_sub(1));
            }
        });
    }

    /// `break`
    pub fn break_loop() {
        Builder::with(|b| b.push(Statement::Break));
    }

    /// `continue`
    pub fn continue_loop() {
        Builder::with(|b| b.push(Statement::Continue));
    }

    /// `return` from the kernel: the invocation ends.
    pub fn return_kernel() {
        Builder::with(|b| b.push(Statement::Return));
    }
}

/// The numbers a loop of the kernel goes through.
#[derive(Clone, Copy, Debug)]
pub struct KernelRange<T> {
    start: Expr<T>,
    end: Expr<T>,
    step: Option<Expr<T>>,
    reversed: bool,
}

impl<T: Integer> KernelRange<T> {
    /// Every `step`th number. A step of zero is taken as one.
    pub fn step_by(self, step: impl IntoValue<T>) -> Self {
        let step = step.into_value().max(T::from_f64(1.0));
        if self.step.is_some() {
            Builder::with(|b| b.error("a range has one `step_by` only: multiply the steps"));
        }
        if self.reversed {
            Builder::with(|b| b.error("use `(a..b).step_by(n).rev()`, not `(a..b).rev().step_by(n)`"));
        }
        Self { step: Some(step), ..self }
    }

    /// The same numbers from the last to the first.
    pub fn rev(self) -> Self {
        Self { reversed: !self.reversed, ..self }
    }
}
