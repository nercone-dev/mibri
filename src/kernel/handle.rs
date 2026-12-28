//! Textures and samplers in memory.

use super::{Argument, Expr, IntoValue, KernelType, Leaf, Place, PlaceBase, Staged};
use crate::ir::{HandleKind, Scalar, ValueID};
use crate::program::Invocation;
use bytemuck::{Pod, Zeroable};
use std::fmt;
use std::marker::PhantomData;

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

/// What stands for a texture or sampler in buffers and structures, for kernels
/// that choose among many. [`crate::Texture::handle`] and
/// [`crate::Sampler::handle`] give it.
#[repr(transparent)]
pub struct Handle<T> {
    bits: u64,
    of: PhantomData<fn() -> T>,
}

impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Handle<T> {}

impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Handle").field(&self.bits).finish()
    }
}

// SAFETY: a transparent `u64`; the marker has no size.
unsafe impl<T: 'static> Zeroable for Handle<T> {}
// SAFETY: as above, every bit pattern is a valid `u64`.
unsafe impl<T: 'static> Pod for Handle<T> {}

impl<T> Handle<T> {
    pub(crate) fn new(bits: u64) -> Self {
        Self { bits, of: PhantomData }
    }
}

// SAFETY: a transparent `u64`.
unsafe impl<T: Resource> KernelType for Handle<T> {
    const ALIGN: u32 = Scalar::U64.size();

    type Value = HandleValue<T>;
    type Place = Place<Self>;

    fn leaves(offset: u32, out: &mut Vec<Leaf>) {
        out.push(Leaf { scalar: Scalar::U64, offset });
    }

    unsafe fn from_leaves(leaves: &[ValueID]) -> HandleValue<T> {
        HandleValue { bits: Expr::new(leaves[0]), of: PhantomData }
    }

    fn to_leaves(value: &HandleValue<T>, out: &mut Vec<ValueID>) {
        out.push(value.bits.id());
    }

    unsafe fn place(base: PlaceBase) -> Place<Self> {
        Place::new(base)
    }

    fn constant(self) -> HandleValue<T> {
        HandleValue { bits: self.bits.constant(), of: PhantomData }
    }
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

impl<T> std::fmt::Debug for HandleValue<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("HandleValue").field(&self.bits).finish()
    }
}

impl<T> Clone for HandleValue<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for HandleValue<T> {}

impl<T: Resource> HandleValue<T> {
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

impl<T: Resource> IntoValue<Handle<T>> for HandleValue<T> {
    fn into_value(self) -> Self {
        self
    }
}

impl<T: Resource> Staged for HandleValue<T> {
    type Type = Handle<T>;

    fn stage(self) -> Self {
        self
    }
}
