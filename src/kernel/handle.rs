//! Textures and samplers in memory.

use super::implement::{copy_and_debug, reference};
use super::{Argument, Expr, KernelType};
use crate::invocation::Invocation;
use crate::ir::HandleKind;
use bytemuck::{Pod, Zeroable};
use std::marker::PhantomData;

/// What stands for a texture or sampler in buffers and structures, for kernels
/// that choose among many. [`crate::Texture::handle`] and
/// [`crate::Sampler::handle`] give it.
#[repr(transparent)]
pub struct Handle<T> {
    bits: u64,
    of: PhantomData<fn() -> T>,
}

copy_and_debug!(Handle.bits);

// SAFETY: a transparent `u64`; the marker has no size.
unsafe impl<T: 'static> Zeroable for Handle<T> {}
// SAFETY: as above, every bit pattern is a valid `u64`.
unsafe impl<T: 'static> Pod for Handle<T> {}

impl<T> Handle<T> {
    pub(crate) fn new(bits: u64) -> Self {
        Self { bits, of: PhantomData }
    }

    fn bits(self) -> u64 {
        self.bits
    }
}

reference! {
    impl[T: Resource] Handle<T> as HandleValue<T>;
    plain: true, bits: Handle::bits, wrap: HandleValue::new, unwrap: HandleValue::bits
}

impl<T: Resource> Argument for Handle<T> {
    type Host<'a> = Self;

    fn bind(host: Self, invocation: &mut Invocation) {
        invocation.data(&host);
    }
}

/// A [`Handle`] inside a kernel.
pub struct HandleValue<T> {
    bits: Expr<u64>,
    of: PhantomData<fn() -> T>,
}

copy_and_debug!(HandleValue.bits);

impl<T: Resource> HandleValue<T> {
    fn new(bits: Expr<u64>) -> Self {
        Self { bits, of: PhantomData }
    }

    fn bits(self) -> Expr<u64> {
        self.bits
    }

    /// The texture or sampler.
    ///
    /// # Safety
    ///
    /// When the kernel runs, the handle must be the one of a texture or
    /// sampler that the invocation was told it uses
    /// ([`Invocation::uses_texture`], [`Invocation::uses_sampler`]).
    pub unsafe fn open(self) -> T::Value {
        // SAFETY: passed on to the caller.
        unsafe { T::open(self.bits) }
    }
}

/// A type that stands for a resource of the device: a kind of texture or a
/// sampler.
pub trait Resource: KernelType {
    /// What an argument of this type is.
    const KIND: HandleKind;

    /// The value a kernel uses the resource by.
    ///
    /// # Safety
    ///
    /// When the kernel runs, `bits` must be the bits of a [`Handle`] of a
    /// resource of this kind that the invocation keeps.
    unsafe fn open(bits: Expr<u64>) -> Self::Value;
}

/// A kind of texture.
pub trait TextureParameter: Resource {}
