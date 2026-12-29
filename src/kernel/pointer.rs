//! Addresses of buffers that are stored in memory.

use super::implement::{copy_and_debug, reference};
use super::view::ViewRoot;
use super::{Argument, Element, Expr, IntoValue, View};
use crate::invocation::Invocation;
use crate::ir::{Builder, Root};
use bytemuck::{Pod, Zeroable};
use std::fmt;
use std::marker::PhantomData;

/// The device address of a buffer's element, which kernels can follow. The
/// buffers it leads to must be named to the invocation
/// ([`Invocation::uses`](crate::Invocation::uses)).
#[repr(transparent)]
pub struct Pointer<T> {
    address: u64,
    of: PhantomData<fn() -> T>,
}

impl<T> Clone for Pointer<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Pointer<T> {}

impl<T> fmt::Debug for Pointer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Pointer({:#x})", self.address)
    }
}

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

reference! {
    impl[T: Element] Pointer<T> as PointerValue<T>;
    plain: true, bits: Pointer::address, wrap: PointerValue::from_address, unwrap: PointerValue::address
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

copy_and_debug!(PointerValue.address);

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
