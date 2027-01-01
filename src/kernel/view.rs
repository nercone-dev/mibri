use super::{AtomicInteger, Expr, KernelType, Layout, Lift, Merge, Number};
use crate::ir::{AtomicOp, BinaryOp, Builder, Operation, Parameter, Repeat, Statement, Value};
use std::marker::PhantomData;

/// A buffer that a kernel reads: a parameter `&[T]`.
///
/// Reading outside of it gives zero.
pub struct View<T> {
    buffer: u32,
    marker: PhantomData<fn() -> T>,
}

/// A buffer that a kernel reads and writes: a parameter `&mut [T]`.
///
/// Reading outside of it gives zero, and writing there does nothing. All
/// invocations share the buffer: what one writes while another reads or writes the
/// same element is undefined, except with the atomic operations.
pub struct ViewMut<T> {
    buffer: u32,
    marker: PhantomData<fn() -> T>,
}

/// What both kinds of view do with their parameter.
struct Element;

impl Element {
    fn parameter<T: KernelType>(writable: bool) -> u32 {
        let stride = Layout::stride::<T>();
        Builder::with(|builder| builder.parameter(Parameter::Buffer { stride, writable }))
    }

    fn len(buffer: u32) -> Expr<u32> {
        Expr::from_value(Builder::with(|builder| builder.compute(Operation::Length(buffer))))
    }

    fn load<T: KernelType>(buffer: u32, index: Expr<u32>) -> T::Value {
        let scalars = Layout::of::<T>().into_iter();
        let loads = scalars
            .map(|(offset, scalar)| Builder::with(|builder| builder.load(buffer, index.value(), offset, scalar)));
        Layout::value::<T>(loads.collect::<Vec<_>>())
    }

    fn store<T: KernelType>(buffer: u32, index: Expr<u32>, mut value: T::Value) {
        for ((offset, _), scalar) in Layout::of::<T>().into_iter().zip(Layout::scalars(&mut value)) {
            Builder::with(|builder| builder.store(buffer, index.value(), offset, scalar));
        }
    }
}

macro_rules! view {
    ($name:ident $writable:literal) => {
        impl<T> Clone for $name<T> {
            fn clone(&self) -> Self {
                *self
            }
        }

        impl<T> Copy for $name<T> {}

        impl<T> std::fmt::Debug for $name<T> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, concat!(stringify!($name), "({})"), self.buffer)
            }
        }

        impl<T: KernelType> $name<T> {
            /// Adds the buffer to the parameters of the kernel that is being
            /// recorded.
            pub fn parameter() -> Self {
                Self { buffer: Element::parameter::<T>($writable), marker: PhantomData }
            }

            /// The number of elements.
            pub fn len(self) -> Expr<u32> {
                Element::len(self.buffer)
            }

            /// The element at `index`, or zero outside of the buffer.
            pub fn get(self, index: impl Into<Expr<u32>>) -> T::Value {
                Element::load::<T>(self.buffer, index.into())
            }
        }
    };
}

view!(View false);
view!(ViewMut true);

impl<T: KernelType> ViewMut<T> {
    /// Writes the element at `index`; outside of the buffer nothing happens.
    pub fn set(self, index: impl Into<Expr<u32>>, value: impl Into<T::Value>) {
        Element::store::<T>(self.buffer, index.into(), value.into());
    }
}

/// A number that buffers have atomic operations for.
pub trait Atomic: Number + KernelType<Value = Expr<Self>> {}

impl Atomic for u32 {}
impl Atomic for u64 {}
impl Atomic for i32 {}
impl Atomic for i64 {}
impl Atomic for f32 {}
impl Atomic for f64 {}

/// Atomic operations. Each gives the value from before, and orders nothing but
/// the element itself. Outside of the buffer they do nothing and give zero.
impl<T: Atomic> ViewMut<T> {
    fn atomic(self, op: AtomicOp, index: Expr<u32>, value: Expr<T>) -> Expr<T> {
        Expr::from_value(Builder::with(|builder| builder.atomic(op, self.buffer, index.value(), 0, value.value())))
    }

    /// Puts what `change` makes of the element in its place, and tries again if
    /// another invocation was faster.
    pub fn atomic_update(self, index: impl Into<Expr<u32>>, change: impl FnOnce(Expr<T>) -> Expr<T>) -> Expr<T> {
        let index = index.into();
        let mut old = [self.get(index).value()];
        let repeat = Builder::with(|builder| Repeat::new(builder, &mut old));
        let seen = self.compare_exchange(index, Expr::from_value(old[0]), change(Expr::from_value(old[0])));
        Builder::with(|builder| {
            // Bits are compared: a NaN is not equal to itself.
            let unsigned = T::SCALAR.unsigned();
            let (before, after) = (builder.bitcast(old[0], unsigned), builder.bitcast(seen.value(), unsigned));
            let same = builder.binary(BinaryOp::Eq, before, after);
            builder.open();
            repeat.leave(builder, &old, Statement::Break);
            let (leave, _) = builder.close();
            builder.push(Statement::If(same, leave, Vec::new()));
            old[0] = seen.value();
            repeat.finish(builder, &mut old);
        });
        Expr::from_value(old[0])
    }

    pub fn atomic_add(self, index: impl Into<Expr<u32>>, value: impl Into<Expr<T>>) -> Expr<T> {
        let value = value.into();
        match T::SCALAR.is_float() {
            true => self.atomic_update(index, |old| old + value),
            false => self.atomic(AtomicOp::Add, index.into(), value),
        }
    }

    pub fn atomic_min(self, index: impl Into<Expr<u32>>, value: impl Into<Expr<T>>) -> Expr<T> {
        let value = value.into();
        match T::SCALAR.is_float() {
            true => self.atomic_update(index, |old| old.min(value)),
            false => self.atomic(AtomicOp::Min, index.into(), value),
        }
    }

    pub fn atomic_max(self, index: impl Into<Expr<u32>>, value: impl Into<Expr<T>>) -> Expr<T> {
        let value = value.into();
        match T::SCALAR.is_float() {
            true => self.atomic_update(index, |old| old.max(value)),
            false => self.atomic(AtomicOp::Max, index.into(), value),
        }
    }

    /// Puts `value` in the place of the element.
    pub fn atomic_exchange(self, index: impl Into<Expr<u32>>, value: impl Into<Expr<T>>) -> Expr<T> {
        let value = value.into();
        match T::SCALAR.is_float() {
            true => self.atomic_update(index, |_| value),
            false => self.atomic(AtomicOp::Exchange, index.into(), value),
        }
    }

    /// Stores `new` if the element has the bits of `expected`.
    pub fn compare_exchange(
        self,
        index: impl Into<Expr<u32>>,
        expected: impl Into<Expr<T>>,
        new: impl Into<Expr<T>>,
    ) -> Expr<T> {
        let (index, expected, new) = (index.into().value(), expected.into().value(), new.into().value());
        Expr::from_value(Builder::with(|builder| builder.compare_exchange(self.buffer, index, 0, expected, new)))
    }
}

impl<T: Atomic + AtomicInteger> ViewMut<T> {
    pub fn atomic_and(self, index: impl Into<Expr<u32>>, value: impl Into<Expr<T>>) -> Expr<T> {
        self.atomic(AtomicOp::And, index.into(), value.into())
    }

    pub fn atomic_or(self, index: impl Into<Expr<u32>>, value: impl Into<Expr<T>>) -> Expr<T> {
        self.atomic(AtomicOp::Or, index.into(), value.into())
    }

    pub fn atomic_xor(self, index: impl Into<Expr<u32>>, value: impl Into<Expr<T>>) -> Expr<T> {
        self.atomic(AtomicOp::Xor, index.into(), value.into())
    }
}

impl<T> Lift for View<T> {
    type Kernel = Self;

    fn lift(self) -> Self {
        self
    }
}

impl<T> Lift for ViewMut<T> {
    type Kernel = Self;

    fn lift(self) -> Self {
        self
    }
}

impl<T> Merge for View<T> {
    fn each(&mut self, _: &mut dyn FnMut(&mut Value)) {}

    fn places(&self, visit: &mut dyn FnMut(u32)) {
        visit(self.buffer);
    }

    fn dead() -> Self {
        Self { buffer: u32::MAX, marker: PhantomData }
    }
}

impl<T> Merge for ViewMut<T> {
    fn each(&mut self, _: &mut dyn FnMut(&mut Value)) {}

    fn places(&self, visit: &mut dyn FnMut(u32)) {
        visit(self.buffer);
    }

    fn dead() -> Self {
        Self { buffer: u32::MAX, marker: PhantomData }
    }
}
