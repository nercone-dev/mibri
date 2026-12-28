//! Addresses of buffers that are stored in memory.

use super::view::ViewRoot;
use super::{Argument, Element, Expr, IntoValue, KernelType, Leaf, Place, PlaceBase, Staged, View};
use crate::ir::{Builder, Root, Scalar, ValueID};
use crate::program::Invocation;
use bytemuck::{Pod, Zeroable};
use std::marker::PhantomData;

/// The device address of a buffer's element, which kernels can follow. The
/// buffers it leads to must be named to the invocation
/// ([`Invocation::uses`](crate::Invocation::uses)).
#[repr(transparent)]
pub struct Pointer<T> {
    address: u64,
    of: PhantomData<fn() -> T>,
}

impl<T> std::fmt::Debug for Pointer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Pointer({:#x})", self.address)
    }
}

impl<T> Clone for Pointer<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Pointer<T> {}

// SAFETY: a transparent `u64`; the marker has no size.
unsafe impl<T: 'static> Zeroable for Pointer<T> {}
// SAFETY: as above, every bit pattern is a valid `u64`.
unsafe impl<T: 'static> Pod for Pointer<T> {}

impl<T> Pointer<T> {
    /// The pointer with this device address.
    pub fn from_address(address: u64) -> Self {
        Self { address, of: PhantomData }
    }

    /// The address in the memory of the device.
    pub fn address(self) -> u64 {
        self.address
    }
}

// SAFETY: a transparent `u64`.
unsafe impl<T: Element> KernelType for Pointer<T> {
    const ALIGN: u32 = Scalar::U64.size();

    type Value = PointerValue<T>;
    type Place = Place<Self>;

    fn leaves(offset: u32, out: &mut Vec<Leaf>) {
        out.push(Leaf { scalar: Scalar::U64, offset });
    }

    unsafe fn from_leaves(leaves: &[ValueID]) -> PointerValue<T> {
        PointerValue { address: Expr::new(leaves[0]), of: PhantomData }
    }

    fn to_leaves(value: &PointerValue<T>, out: &mut Vec<ValueID>) {
        out.push(value.address.id());
    }

    unsafe fn place(base: PlaceBase) -> Place<Self> {
        Place::new(base)
    }

    fn constant(self) -> PointerValue<T> {
        PointerValue { address: self.address.constant(), of: PhantomData }
    }
}

impl<T: Element> Argument for Pointer<T> {
    type Host<'a> = Self;

    fn bind(host: Self, invocation: &mut Invocation) {
        invocation.data(&host);
    }
}

/// A [`Pointer`] inside a kernel.
pub struct PointerValue<T> {
    address: Expr<u64>,
    of: PhantomData<fn() -> T>,
}

impl<T> std::fmt::Debug for PointerValue<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("PointerValue").field(&self.address).finish()
    }
}

impl<T> Clone for PointerValue<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for PointerValue<T> {}

impl<T: Element> IntoValue<Pointer<T>> for PointerValue<T> {
    fn into_value(self) -> Self {
        self
    }
}

impl<T: Element> Staged for PointerValue<T> {
    type Type = Pointer<T>;

    fn stage(self) -> Self {
        self
    }
}

impl<T: Element> PointerValue<T> {
    /// The pointer with this device address.
    pub fn from_address(address: Expr<u64>) -> Self {
        Self { address, of: PhantomData }
    }

    /// The address in the memory of the device.
    pub fn address(self) -> Expr<u64> {
        self.address
    }

    /// The `length` elements the pointer leads to.
    ///
    /// # Safety
    ///
    /// When the kernel runs, the pointer must lead to that many elements (at
    /// least one) of a live buffer that the invocation was told it uses. On a GPU
    /// each number in an element has to lie at a multiple of its size. Processors
    /// read and write numbers at any address, but for atomic operations they, too, need this.
    pub unsafe fn view(self, length: impl IntoValue<u32>) -> View<T> {
        let length = length.into_value().id();
        Builder::with(|b| View::new(b, ViewRoot::Buffer(Root::Pointer(self.address.id())), length))
    }
}
