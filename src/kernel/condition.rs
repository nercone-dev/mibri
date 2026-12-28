//! Conditions, and values that depend on them.

use super::{BaseOf, Expr, Flow, IntoValue, KernelType, Place, Staged, Variable, seal};
use crate::ir::{BinaryOp, Builder, Statement, UnaryOp};

/// What `if` and `while` test. A `bool` known while the kernel is built
/// chooses what goes into the kernel, an `Expr<bool>` is tested by it.
/// Only Mibri implements it.
pub trait Condition: seal::Condition + Copy {
    /// The type of `self && other`.
    type And<B: Condition>: Condition;

    /// A condition that is known already.
    fn from_bool(value: bool) -> Self;
    /// Records the branch that is taken, or both if only the device knows.
    fn choose<R: Merge>(self, then: impl FnOnce() -> R, otherwise: impl FnOnce() -> R) -> R;
    /// `self && other`. What `other` does only happens if `self` is true.
    fn and<B: Condition>(self, other: impl FnOnce() -> B) -> Self::And<B>;
    /// `self || other`. What `other` does only happens if `self` is false.
    fn or<B: Condition>(self, other: impl FnOnce() -> B) -> Self::And<B>;
    /// The condition as a value of the kernel.
    fn into_expr(self) -> Expr<bool>;
}

impl seal::Condition for bool {}
impl seal::Condition for Expr<bool> {}

impl Condition for bool {
    type And<B: Condition> = B;

    fn from_bool(value: bool) -> Self {
        value
    }

    fn choose<R: Merge>(self, then: impl FnOnce() -> R, otherwise: impl FnOnce() -> R) -> R {
        if self { then() } else { otherwise() }
    }

    fn and<B: Condition>(self, other: impl FnOnce() -> B) -> B {
        if self { other() } else { B::from_bool(false) }
    }

    fn or<B: Condition>(self, other: impl FnOnce() -> B) -> B {
        if self { B::from_bool(true) } else { other() }
    }

    fn into_expr(self) -> Expr<bool> {
        self.constant()
    }
}

impl Expr<bool> {
    /// `&&` and `||`: `other` is computed only if it decides, unless it is
    /// free of effects.
    fn lazily(self, op: BinaryOp, other: impl FnOnce() -> Self) -> Self {
        Builder::with(Builder::open);
        let other = other();
        let block = Builder::with(Builder::close);
        if block.iter().all(|s| matches!(s, Statement::Let(_, op) if op.is_pure())) {
            return Builder::with(|b| {
                block.into_iter().for_each(|s| b.push(s));
                Self::new(b.binary(op, self.id, other.id))
            });
        }
        let result: Place<bool> = Flow::variable(self);
        Builder::with(Builder::open);
        Builder::with(|b| block.into_iter().for_each(|s| b.push(s)));
        result.set(other);
        Builder::with(|b| {
            let then = b.close();
            let condition = if op == BinaryOp::And { self.id } else { b.unary(UnaryOp::Not, self.id) };
            b.push(Statement::If { condition, then, otherwise: Vec::new() });
        });
        result.get()
    }
}

impl Condition for Expr<bool> {
    type And<B: Condition> = Self;

    fn from_bool(value: bool) -> Self {
        value.constant()
    }

    fn choose<R: Merge>(self, then: impl FnOnce() -> R, otherwise: impl FnOnce() -> R) -> R {
        if let Some(known) = self.known() {
            return if known.bits == 1 { then() } else { otherwise() };
        }
        let slot = R::reserve();
        Builder::with(Builder::open);
        then().store(&slot);
        let then = Builder::with(Builder::close);
        Builder::with(Builder::open);
        otherwise().store(&slot);
        Builder::with(|b| {
            let otherwise = b.close();
            b.push(Statement::If { condition: self.id, then, otherwise });
        });
        // SAFETY: both branches stored a value.
        unsafe { R::load(&slot) }
    }

    fn and<B: Condition>(self, other: impl FnOnce() -> B) -> Self {
        self.lazily(BinaryOp::And, || other().into_expr())
    }

    fn or<B: Condition>(self, other: impl FnOnce() -> B) -> Self {
        self.lazily(BinaryOp::Or, || other().into_expr())
    }

    fn into_expr(self) -> Self {
        self
    }
}

/// What the branches of an `if` can give: nothing, values or tuples of them. Only Mibri
/// implements it.
pub trait Merge: seal::Merge + Sized {
    /// Variables both branches write their result to.
    type Slot;

    /// Whether what the variables hold at first is a value that is safe to use,
    /// see [`KernelType::PLAIN`].
    const PLAIN: bool;

    /// Makes the variables.
    fn reserve() -> Self::Slot;
    /// Writes a result to the variables.
    fn store(self, slot: &Self::Slot);
    /// # Safety
    ///
    /// A value must have been stored whenever the kernel gets here.
    unsafe fn load(slot: &Self::Slot) -> Self;
}

impl seal::Merge for () {}
impl<V: Staged + IntoValue<<V as Staged>::Type>> seal::Merge for V where V::Type: KernelType<Value = V> {}

impl Merge for () {
    type Slot = ();

    const PLAIN: bool = true;

    fn reserve() {}
    fn store(self, (): &()) {}
    unsafe fn load((): &()) {}
}

impl<V: Staged + IntoValue<<V as Staged>::Type>> Merge for V
where
    V::Type: KernelType<Value = V>,
{
    // (Not a plain base: what is stored would go wherever that of another type
    // leads.)
    type Slot = BaseOf<V::Type>;

    const PLAIN: bool = <V::Type as KernelType>::PLAIN;

    fn reserve() -> Self::Slot {
        Flow::reserve::<V::Type>()
    }

    fn store(self, slot: &Self::Slot) {
        // SAFETY: all leaves of the type exist there.
        unsafe { <V::Type as KernelType>::place(slot.get()) }.set(self);
    }

    unsafe fn load(slot: &Self::Slot) -> V {
        // SAFETY: as above.
        unsafe { <V::Type as KernelType>::place(slot.get()) }.get()
    }
}

macro_rules! merge_tuples {
    ($($($name:ident $index:tt),*;)*) => {
        $(
            impl<$($name: Merge),*> seal::Merge for ($($name,)*) {}

            impl<$($name: Merge),*> Merge for ($($name,)*) {
                type Slot = ($($name::Slot,)*);

                const PLAIN: bool = true $(&& $name::PLAIN)*;

                fn reserve() -> Self::Slot {
                    ($($name::reserve(),)*)
                }

                fn store(self, slot: &Self::Slot) {
                    $(self.$index.store(&slot.$index);)*
                }

                unsafe fn load(slot: &Self::Slot) -> Self {
                    // SAFETY: passed on to the caller.
                    unsafe { ($($name::load(&slot.$index),)*) }
                }
            }
        )*
    };
}

merge_tuples! {
    A 0, B 1;
    A 0, B 1, C 2;
    A 0, B 1, C 2, D 3;
    A 0, B 1, C 2, D 3, E 4;
    A 0, B 1, C 2, D 3, E 4, F 5;
}
