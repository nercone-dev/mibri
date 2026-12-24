use super::{Condition, Expr, Integer, IntoValue, KernelType, Merge, PlaceBase, PlaceRoot, Staged, View};
use crate::ir::{BinaryOp, Builder, CompareOp, Constant, Scalar, Statement, ValueID};

/// Statements of the kernel language.
pub struct Flow;

impl Flow {
    /// `let mut name = value;`
    pub fn variable<V: Staged>(value: V) -> <V::Type as KernelType>::Place {
        let value = value.stage();
        let mut leaves = Vec::new();
        V::Type::to_leaves(&value, &mut leaves);
        let base = Self::reserve::<V::Type>();
        Builder::with(|b| {
            let PlaceRoot::Local { first, .. } = base.root else { return };
            for (i, value) in leaves.into_iter().enumerate() {
                b.push(Statement::StoreLocal { id: crate::ir::LocalID(first.0 + i as u32), index: None, value });
            }
        });
        // SAFETY: the variables were reserved for this type.
        unsafe { V::Type::place(base) }
    }

    /// A variable that is assigned before it is read.
    pub fn uninitialized<T: KernelType>() -> T::Place {
        // SAFETY: the variables are reserved for this type.
        unsafe { T::place(Self::reserve::<T>()) }
    }

    fn reserve<T: KernelType>() -> PlaceBase {
        let leaves = T::leaf_list();
        Builder::with(|b| {
            let ids: Vec<_> = leaves.iter().map(|leaf| b.local(leaf.scalar, None)).collect();
            PlaceBase { root: PlaceRoot::Local { first: ids[0], index: None }, leaf: 0 }
        })
    }

    /// `let mut name = [value; length];`
    pub fn array<V: Staged>(value: V, length: u32) -> View<V::Type>
    where
        <V::Type as KernelType>::Value: IntoValue<V::Type>,
    {
        let value = value.stage();
        let array = View::<V::Type>::private(length);
        Self::for_each(Self::range::<u32>(0, length), |i| super::Variable::set(&array.at(i), value));
        array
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
        Builder::with(Builder::open);
        let condition = condition().into_expr();
        let head = Builder::with(Builder::close);
        Builder::with(Builder::open);
        body();
        Builder::with(|b| {
            let body = b.close();
            b.push(Statement::While { head, condition: condition.id(), body });
        });
    }

    /// `start..end`
    pub fn range<T: Integer>(start: impl IntoValue<T>, end: impl IntoValue<T>) -> KernelRange<T> {
        KernelRange { start: start.into_value(), end: end.into_value(), step: None, reversed: false }
    }

    /// The body of a function with `return` in it: `body` gets the variable
    /// that `return` writes the result to.
    pub fn function<T: KernelType>(body: impl FnOnce(T::Place) -> T::Value) -> T::Value
    where
        T::Value: IntoValue<T>,
    {
        let result = Self::uninitialized::<T>();
        Builder::with(Builder::open);
        let last = body(result);
        super::Variable::set(&result, last);
        Self::contain();
        super::Variable::get(&result)
    }

    /// The body of a function without a result but with `return` in it.
    pub fn procedure(body: impl FnOnce()) {
        Builder::with(Builder::open);
        body();
        Self::contain();
    }

    fn contain() {
        Builder::with(|b| {
            let block = b.close();
            let block = b.contain_exits(block);
            block.into_iter().for_each(|s| b.push(s));
        });
    }

    /// `for index in range { body }`
    pub fn for_each<T: Integer>(range: KernelRange<T>, body: impl FnOnce(Expr<T>)) {
        let KernelRange { start, end, step, reversed } = range;
        if step.is_none() && !reversed {
            return Self::count(start, end, body);
        }
        // Counting the steps instead of adding them up cannot overflow. There
        // may be more of them than a signed type can count.
        let step = step.unwrap_or(T::from_f64(1.0).constant());
        let unsigned = T::SCALAR.unsigned();
        let (trips, one) = Builder::with(|b| {
            let nothing = b.compare(CompareOp::Ge, start.id(), end.id());
            let one = b.constant(Constant::integer(unsigned, 1));
            let zero = b.constant(Constant::integer(unsigned, 0));
            let length = b.binary(BinaryOp::Sub, end.id(), start.id());
            let length = b.bitcast(length, unsigned);
            let last = b.binary(BinaryOp::Sub, length, one);
            let step = b.bitcast(step.id(), unsigned);
            let steps = b.binary(BinaryOp::Div, last, step);
            let trips = b.binary(BinaryOp::Add, steps, one);
            (b.select(nothing, zero, trips), one)
        });
        let first = Builder::with(|b| b.constant(Constant::integer(unsigned, 0)));
        Self::repeat(unsigned, first, trips, |trip| {
            let trip = Builder::with(|b| {
                if !reversed {
                    return b.bitcast(trip, T::SCALAR);
                }
                let last = b.binary(BinaryOp::Sub, trips, one);
                let trip = b.binary(BinaryOp::Sub, last, trip);
                b.bitcast(trip, T::SCALAR)
            });
            body(start + Expr::<T>::new(trip) * step);
        });
    }

    fn count<T: Integer>(start: Expr<T>, end: Expr<T>, body: impl FnOnce(Expr<T>)) {
        Self::repeat(T::SCALAR, start.id(), end.id(), |index| body(Expr::new(index)));
    }

    fn repeat(scalar: Scalar, start: ValueID, end: ValueID, body: impl FnOnce(ValueID)) {
        let index = Builder::with(|b| {
            let index = b.new_value(scalar);
            let last = b.maximum(end);
            if scalar == Scalar::U32 && last < u32::MAX {
                b.limit(index, last.saturating_sub(1));
            }
            b.open();
            index
        });
        body(index);
        Builder::with(|b| {
            let body = b.close();
            b.push(Statement::For { index, start, end, body });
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
#[derive(Clone, Copy)]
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
        if self.reversed {
            Builder::with(|b| b.error("use `(a..b).step_by(n).rev()`, not `(a..b).rev().step_by(n)`"));
        }
        Self { step: Some(step), ..self }
    }

    pub fn rev(self) -> Self {
        Self { reversed: !self.reversed, ..self }
    }
}
