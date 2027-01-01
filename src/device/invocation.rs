use super::{Buffer, Device};
use crate::backend::Memory;
use crate::ir::{Digest, Scalar};
use crate::kernel::{KernelType, Layout, Vector2, Vector3, Vector4, View, ViewMut};
use crate::support::Support;
use std::any::TypeId;
use std::sync::Arc;

/// What a device keeps a compiled kernel under: what records it, and the values of
/// its constants.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Key {
    kernel: TypeId,
    /// The type of the closure that records the kernel. Each closure has its own,
    /// for each choice of the generic parameters of the function and of an `impl`
    /// or trait around it.
    body: TypeId,
    constants: [u8; 32],
}

/// A value that can be a `#[constant]` of a kernel: every value of it gives a
/// kernel of its own.
pub trait Constant: Clone + 'static {
    /// Writes everything that tells this value from all others of its type.
    fn digest(&self, digest: &mut Digest);
}

macro_rules! constant {
    ($($type:ident)*) => {$(
        impl Constant for $type {
            fn digest(&self, digest: &mut Digest) {
                digest.write(&self.to_le_bytes());
            }
        }
    )*};
}

constant!(u8 u16 u32 u64 u128 i8 i16 i32 i64 i128 f32 f64);

impl Constant for usize {
    fn digest(&self, digest: &mut Digest) {
        digest.write_u64(*self as u64);
    }
}

impl Constant for isize {
    fn digest(&self, digest: &mut Digest) {
        digest.write_u64(*self as u64);
    }
}

impl Constant for bool {
    fn digest(&self, digest: &mut Digest) {
        digest.write_u8(*self as u8);
    }
}

impl Constant for char {
    fn digest(&self, digest: &mut Digest) {
        digest.write_u32(*self as u32);
    }
}

impl Constant for String {
    fn digest(&self, digest: &mut Digest) {
        digest.write_run(self.as_bytes());
    }
}

impl Constant for &'static str {
    fn digest(&self, digest: &mut Digest) {
        digest.write_run(self.as_bytes());
    }
}

impl<T: Constant> Constant for Vec<T> {
    fn digest(&self, digest: &mut Digest) {
        digest.write_u64(self.len() as u64);
        self.iter().for_each(|value| value.digest(digest));
    }
}

impl<T: Constant, const N: usize> Constant for [T; N] {
    fn digest(&self, digest: &mut Digest) {
        self.iter().for_each(|value| value.digest(digest));
    }
}

impl<T: Constant> Constant for Option<T> {
    fn digest(&self, digest: &mut Digest) {
        digest.write_u8(self.is_some() as u8);
        self.iter().for_each(|value| value.digest(digest));
    }
}

macro_rules! constant_vector {
    ($($type:ident: $($part:ident)+;)*) => {$(
        impl<T: Constant> Constant for $type<T> {
            fn digest(&self, digest: &mut Digest) {
                $(self.$part.digest(digest);)+
            }
        }
    )*};
}

constant_vector! {
    Vector2: x y;
    Vector3: x y z;
    Vector4: x y z w;
}

impl<A: Constant, B: Constant> Constant for (A, B) {
    fn digest(&self, digest: &mut Digest) {
        self.0.digest(digest);
        self.1.digest(digest);
    }
}

impl<A: Constant, B: Constant, C: Constant> Constant for (A, B, C) {
    fn digest(&self, digest: &mut Digest) {
        self.0.digest(digest);
        self.1.digest(digest);
        self.2.digest(digest);
    }
}

/// Something of a device that kernels take by reference: a buffer, an image.
///
/// A parameter `&R` of a kernel takes a `&R` of the host and is an `R::Read` inside
/// of the kernel; `&mut R` takes the same and is an `R::Write`. (`&[T]` and
/// `&mut [T]` stand for `&Buffer<T>` and `&mut Buffer<T>`.)
pub trait Resource {
    /// What a kernel reads it through.
    type Read;
    /// What a kernel reads and writes it through.
    type Write;

    /// Adds the arguments that the resource is made of.
    fn pass(&self, invocation: Invocation, writable: bool) -> Invocation;

    /// Declares the parameters of the kernel that is being recorded, in the order
    /// of [`Resource::pass`], for a kernel that reads.
    fn read() -> Self::Read;

    /// As [`Resource::read`], for a kernel that also writes.
    fn write() -> Self::Write;
}

impl<T: KernelType> Resource for Buffer<T> {
    type Read = View<T>;
    type Write = ViewMut<T>;

    fn pass(&self, invocation: Invocation, writable: bool) -> Invocation {
        invocation.buffer(self, writable)
    }

    fn read() -> View<T> {
        View::parameter()
    }

    fn write() -> ViewMut<T> {
        ViewMut::parameter()
    }
}

/// A value among resources: `Uniform(camera)` passes `camera` as a value where a
/// [`Resource`] is asked for, as in the bindings of shaders.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Uniform<T>(pub T);

impl<T: KernelType> Resource for Uniform<T> {
    type Read = T::Value;
    type Write = T::Value;

    fn pass(&self, invocation: Invocation, _: bool) -> Invocation {
        invocation.value(self.0)
    }

    fn read() -> T::Value {
        Support::value::<T>()
    }

    fn write() -> T::Value {
        Support::value::<T>()
    }
}

impl Resource for () {
    type Read = ();
    type Write = ();

    fn pass(&self, invocation: Invocation, _: bool) -> Invocation {
        invocation
    }

    fn read() {}

    fn write() {}
}

/// Several resources as one.
macro_rules! resources {
    ($($name:ident $index:tt),+) => {
        impl<$($name: Resource),+> Resource for ($($name,)+) {
            type Read = ($($name::Read,)+);
            type Write = ($($name::Write,)+);

            fn pass(&self, invocation: Invocation, writable: bool) -> Invocation {
                $(let invocation = self.$index.pass(invocation, writable);)+
                invocation
            }

            fn read() -> Self::Read {
                ($($name::read(),)+)
            }

            fn write() -> Self::Write {
                ($($name::write(),)+)
            }
        }
    };
}

resources!(A 0);
resources!(A 0, B 1);
resources!(A 0, B 1, C 2);
resources!(A 0, B 1, C 2, D 3);
resources!(A 0, B 1, C 2, D 3, E 4);
resources!(A 0, B 1, C 2, D 3, E 4, F 5);

/// An argument of a kernel.
pub(crate) enum Argument {
    /// One scalar of a value.
    Scalar(Scalar, u64),
    Buffer(Binding),
}

/// A buffer as an argument.
pub(crate) struct Binding {
    pub device: Device,
    pub memory: Arc<dyn Memory>,
    /// Where the first element lies in the memory, in bytes.
    pub offset: u64,
    /// In elements of `stride` bytes.
    pub length: usize,
    pub stride: u32,
    pub writable: bool,
}

/// A kernel with its arguments: what calling a `#[kernel]` function gives, and
/// what [`Device::run`] takes.
///
/// A kernel without the macro is made of the same parts: a type that names it, its
/// constants, its arguments in the order of the parameters, and a body that
/// declares the parameters ([`crate::kernel::View::parameter`] and the like) and
/// then computes with them.
pub struct Invocation {
    kernel: TypeId,
    constants: Digest,
    pub(crate) arguments: Vec<Argument>,
    pub(crate) body: Box<dyn FnOnce()>,
    body_type: TypeId,
}

impl Invocation {
    /// A kernel that `K` names. Kernels with the same `K`, the same type of body and
    /// the same constants have to be the same: a device compiles the first one, and
    /// runs it for all. (A closure has a type of its own, so `K` can be `()`; a
    /// boxed closure or a function pointer has not.)
    pub fn new<K: 'static>() -> Self {
        let (constants, arguments) = (Digest::new(), Vec::new());
        Self { kernel: TypeId::of::<K>(), constants, arguments, body: Box::new(|| {}), body_type: TypeId::of::<()>() }
    }

    /// Adds the value of a constant, which the body has to use by itself.
    pub fn constant(mut self, value: &impl Constant) -> Self {
        value.digest(&mut self.constants);
        self
    }

    /// Adds the argument of a parameter that is a value.
    pub fn value<T: KernelType>(mut self, value: T) -> Self {
        let scalars = Layout::of::<T>().into_iter().zip(Layout::bits(&value));
        self.arguments.extend(scalars.map(|((_, scalar), bits)| Argument::Scalar(scalar, bits)));
        self
    }

    /// Adds the arguments of a parameter `&R`: something that kernels read.
    pub fn shared<R: Resource>(self, resource: &R) -> Self {
        resource.pass(self, false)
    }

    /// Adds the arguments of a parameter `&mut R`: something that kernels read and
    /// write.
    pub fn exclusive<R: Resource>(self, resource: &R) -> Self {
        resource.pass(self, true)
    }

    fn buffer<T: KernelType>(mut self, buffer: &Buffer<T>, writable: bool) -> Self {
        self.arguments.push(Argument::Buffer(Binding {
            device: buffer.device().clone(),
            memory: buffer.memory().clone(),
            offset: buffer.offset(),
            length: buffer.len(),
            stride: Layout::stride::<T>(),
            writable,
        }));
        self
    }

    /// Adds the argument of a parameter `&[T]`.
    pub fn read<T: KernelType>(self, buffer: &Buffer<T>) -> Self {
        self.buffer(buffer, false)
    }

    /// Adds the argument of a parameter `&mut [T]`.
    pub fn write<T: KernelType>(self, buffer: &Buffer<T>) -> Self {
        self.buffer(buffer, true)
    }

    /// Sets what records the kernel. It runs when a device meets the kernel for
    /// the first time.
    pub fn body<F: FnOnce() + 'static>(mut self, body: F) -> Self {
        self.body_type = TypeId::of::<F>();
        self.body = Box::new(body);
        self
    }

    pub(crate) fn key(&self) -> Key {
        Key { kernel: self.kernel, body: self.body_type, constants: self.constants.clone().finish() }
    }
}

impl std::fmt::Debug for Invocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Invocation").field("kernel", &self.kernel).field("arguments", &self.arguments.len()).finish()
    }
}
