use super::{Expr, KernelType, Layout, Lift, Merge, Primitive};
use crate::ir::{self, Builder, Repeat, Value};
use std::marker::PhantomData;

/// An array of `N` elements that each invocation has for itself: what
/// `let mut a = [0.0f32; 16];` makes in a kernel.
///
/// Reading outside of it gives zero, and writing there does nothing.
#[derive(Debug)]
pub struct Array<T, const N: usize> {
    /// An array for each scalar of the element.
    scalars: Vec<ir::Array>,
    marker: PhantomData<fn() -> T>,
}

impl<T: KernelType, const N: usize> Array<T, N> {
    /// Up to this many elements are filled one by one, more in a loop.
    const UNROLLED: usize = 32;

    fn length() -> u32 {
        u32::try_from(N).expect("an array has less than 2^32 elements")
    }

    fn empty() -> Self {
        let scalars = Layout::of::<T>().into_iter();
        let scalars = scalars.map(|(_, scalar)| Builder::with(|builder| builder.array(scalar, Self::length())));
        Self { scalars: scalars.collect(), marker: PhantomData }
    }

    /// An array whose elements are all `value`.
    pub fn filled(value: impl Into<T::Value>) -> Self {
        let array = Self::empty();
        let mut value = value.into();
        let scalars = Layout::scalars(&mut value);
        if N <= Self::UNROLLED {
            for index in 0..Self::length() {
                array.store(Expr::new(index).value(), &scalars);
            }
            return array;
        }
        Builder::with(|builder| {
            let (start, end) = (builder.constant(ir::Scalar::U32, 0), builder.constant(ir::Scalar::U32, N as u64));
            let repeat = Repeat::counted(builder, start, end, &mut []);
            for (scalar, value) in array.scalars.iter().zip(&scalars) {
                builder.store_element(*scalar, repeat.counter(), *value);
            }
            repeat.finish(builder, &mut []);
        });
        array
    }

    /// An array with the elements of `values`.
    pub fn from_values<V: Into<T::Value>>(values: [V; N]) -> Self {
        let array = Self::empty();
        for (index, value) in (0..Self::length()).zip(values) {
            array.store(Expr::new(index).value(), &Layout::scalars(&mut value.into()));
        }
        array
    }

    fn store(&self, index: Value, scalars: &[Value]) {
        for (array, value) in self.scalars.iter().zip(scalars) {
            Builder::with(|builder| builder.store_element(*array, index, *value));
        }
    }

    /// The number of elements.
    pub fn len(&self) -> Expr<u32> {
        Expr::new(Self::length())
    }

    /// The element at `index`, or zero outside of the array.
    pub fn get(&self, index: impl Into<Expr<u32>>) -> T::Value {
        let index = index.into().value();
        let loads = self.scalars.iter().map(|array| Builder::with(|builder| builder.load_element(*array, index)));
        Layout::value::<T>(loads.collect::<Vec<_>>())
    }

    /// Writes the element at `index`; outside of the array nothing happens.
    pub fn set(&self, index: impl Into<Expr<u32>>, value: impl Into<T::Value>) {
        self.store(index.into().value(), &Layout::scalars(&mut value.into()));
    }
}

impl<T, const N: usize> Merge for Array<T, N> {
    fn each(&mut self, _: &mut dyn FnMut(&mut Value)) {}

    fn places(&self, visit: &mut dyn FnMut(u32)) {
        self.scalars.iter().for_each(|array| visit(array.0));
    }

    fn dead() -> Self {
        Self { scalars: Vec::new(), marker: PhantomData }
    }
}

impl<T, const N: usize> Lift for Array<T, N> {
    type Kernel = Self;

    fn lift(self) -> Self {
        self
    }
}

impl<T: KernelType, const N: usize> Lift for [T; N]
where
    T: Into<T::Value>,
{
    type Kernel = Array<T, N>;

    fn lift(self) -> Array<T, N> {
        match self.split_first() {
            // (By their bits: `0.0 == -0.0`, and they are not the same.)
            Some((first, rest)) if rest.iter().all(|value| Layout::bits(value) == Layout::bits(first)) => {
                Array::filled(*first)
            }
            _ => Array::from_values(self),
        }
    }
}

impl<T: Primitive + KernelType<Value = Expr<T>>, const N: usize> Lift for [Expr<T>; N] {
    type Kernel = Array<T, N>;

    fn lift(self) -> Array<T, N> {
        match self.split_first() {
            Some((first, rest)) if rest.iter().all(|value| value.value() == first.value()) => Array::filled(*first),
            _ => Array::from_values(self),
        }
    }
}
