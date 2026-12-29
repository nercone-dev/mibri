//! Slices of memory, and what indexes them.

use super::place::PlaceBase;
use super::{Element, Expr, Flow, IntoValue, KernelType, PlaceRoot, Variable};
use crate::ir::{Access, Address, BinaryOp, Builder, CompareOp, LocalID, Root, Scalar, SharedID, ValueID};
use std::marker::PhantomData;

/// Consecutive elements inside a kernel: a buffer, a part of one, an array
/// shared by a workgroup or an array of the invocation.
///
/// An index beyond the end of a buffer reads as zero and writes nothing; in
/// shared and private arrays it means the last element. A device created
/// without checks leaves both undefined.
pub struct View<T> {
    root: ViewRoot,
    /// Elements skipped, for a part of a buffer.
    start: Option<ValueID>,
    length: ValueID,
    /// The kernel it belongs to, see [`Builder::serial`].
    kernel: u64,
    of: PhantomData<fn() -> T>,
}

impl<T> std::fmt::Debug for View<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("View").field("root", &self.root).field("length", &self.length).finish_non_exhaustive()
    }
}

impl<T> Clone for View<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for View<T> {}

impl<T: KernelType> View<T> {
    pub(super) fn new(b: &Builder, root: ViewRoot, length: ValueID) -> Self {
        Self { root, start: None, length, kernel: b.serial(), of: PhantomData }
    }

    /// Adds a buffer parameter to the kernel being built.
    pub fn parameter(access: Access) -> Self
    where
        T: Element,
    {
        Builder::with(|b| {
            let (root, offset) = b.buffer_parameter(size_of::<T>() as u32, T::ALIGN, access);
            let length = b.argument(Scalar::U32, offset + 8);
            Self::new(b, ViewRoot::Buffer(root), length)
        })
    }

    /// An array shared by the workgroup, with undefined contents.
    pub fn shared(length: u32) -> Self {
        const { assert!(T::PLAIN, "textures and samplers cannot be in shared memory") };
        let leaves = T::leaf_list();
        Builder::with(|b| {
            let ids: Vec<_> = leaves.iter().map(|leaf| b.shared(leaf.scalar, length)).collect();
            let length = b.u32(length);
            Self::new(b, ViewRoot::Shared(ids[0]), length)
        })
    }

    /// An array of the invocation, whose elements are zero. [`Flow::array`] makes one
    /// with other values.
    pub fn private(length: u32) -> Self {
        const { assert!(T::PLAIN, "textures and samplers need a value: use `Flow::array`") };
        let array = Self::unfilled(length);
        // SAFETY: the type is plain.
        array.fill(length, unsafe { Flow::zero::<T>() });
        array
    }

    /// Sets the `length` elements of the array.
    pub(super) fn fill(self, length: u32, value: T::Value) {
        Flow::for_each(Flow::range::<u32>(0, length), |i| self.at(i).set(value));
    }

    /// An array of the invocation, with undefined contents.
    pub(super) fn unfilled(length: u32) -> Self {
        let leaves = T::leaf_list();
        Builder::with(|b| {
            let ids: Vec<_> = leaves.iter().map(|leaf| b.local(leaf.scalar, Some(length))).collect();
            let length = b.u32(length);
            Self::new(b, ViewRoot::Local(ids[0], b.innermost()), length)
        })
    }

    /// Number of elements, at most `u32::MAX`.
    pub fn len(self) -> Expr<u32> {
        Expr::new(self.length)
    }

    /// Whether there are no elements.
    pub fn is_empty(self) -> Expr<bool> {
        self.len().compare(CompareOp::Eq, 0)
    }

    /// The element at `index`: what `view[index]` means in a kernel. Outside of a buffer it reads as zero and is
    /// not written; in other arrays the index is held to the last element.
    pub fn at(self, index: impl IntoIndex) -> T::Place {
        let index = index.into_index().id();
        let root = Builder::with(|b| {
            b.expect_own(self.kernel);
            let inside = match b.constant_of(self.length) {
                Some(length) => (b.maximum(index) as u64) < length.bits,
                None => false,
            };
            let checked = b.is_checked() && !inside;
            match self.root {
                ViewRoot::Buffer(root) => PlaceRoot::Buffer(Address {
                    root,
                    base: self.start,
                    index,
                    stride: size_of::<T>() as u32,
                    offset: 0,
                    bound: checked.then_some(self.length),
                }),
                ViewRoot::Shared(first) => PlaceRoot::Shared { first, index: self.clamped(b, index, checked) },
                ViewRoot::Local(first, block) => {
                    PlaceRoot::Local { first, index: Some(self.clamped(b, index, checked)), block }
                }
            }
        });
        // SAFETY: the elements have the type `T`, and the index is checked.
        unsafe { T::place(PlaceBase { root, leaf: 0, kernel: self.kernel }) }
    }

    fn clamped(self, b: &mut Builder, index: ValueID, checked: bool) -> ValueID {
        if !checked {
            return index;
        }
        let one = b.u32(1);
        let last = b.binary(BinaryOp::Sub, self.length, one);
        b.binary(BinaryOp::Min, index, last)
    }

    /// The `length` elements from `start` on, or as many as there are. Only
    /// buffers have parts.
    pub fn slice(self, start: impl IntoValue<u64>, length: impl IntoValue<u32>) -> Self {
        let (start, length) = (start.into_value(), length.into_value());
        if !matches!(self.root, ViewRoot::Buffer(_)) {
            Builder::with(|b| b.error("only a buffer can be sliced"));
            return self;
        }
        let checked = Builder::with(|b| {
            b.expect_own(self.kernel);
            b.is_checked()
        });
        let (start, length) = if checked {
            let all = self.len().cast::<u64>();
            let start = start.min(all);
            let length = length.cast::<u64>().min(all - start).cast::<u32>();
            // Element 0 of every view must exist, even of an empty one.
            (start.min(all - 1), length)
        } else {
            (start, length)
        };
        let start = match self.start {
            Some(before) => Expr::<u64>::new(before) + start,
            None => start,
        };
        Self { start: Some(start.id()), length: length.id(), ..self }
    }
}

/// What the elements of a view are in.
#[derive(Clone, Copy, Debug)]
pub(super) enum ViewRoot {
    Buffer(Root),
    /// The first of the arrays, one for each leaf.
    Shared(SharedID),
    /// The same, and the block they were declared in.
    Local(LocalID, u32),
}

/// What can index a buffer or array: a `u32` of the kernel or a constant.
pub trait IntoIndex {
    /// The index as a value of the kernel.
    fn into_index(self) -> Expr<u32>;
}

impl IntoIndex for Expr<u32> {
    fn into_index(self) -> Expr<u32> {
        self
    }
}

macro_rules! constant_index {
    ($($type:ty),*) => {
        $(
            impl IntoIndex for $type {
                fn into_index(self) -> Expr<u32> {
                    match u32::try_from(self) {
                        Ok(index) => index.constant(),
                        Err(_) => {
                            Builder::with(|b| b.error(format!("the constant index {self} is out of range")));
                            0u32.constant()
                        }
                    }
                }
            }
        )*
    };
}

constant_index!(u32, i32, usize);
