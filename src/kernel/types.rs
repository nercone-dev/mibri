//! Types that kernels compute with.

use super::condition::Merge;
use super::place::PlaceBase;
use super::{Bits, Expr, Place, Scalar, Variable, seal};
use crate::invocation::Invocation;
use crate::ir::{Builder, Constant, ValueID};
use half::f16;
use std::fmt;

/// A type kernels can compute with. Structures get it from
/// `#[derive(KernelType)]`.
///
/// Kernels use [`constant`](Self::constant) and the two types. The other functions are for
/// Mibri and its macros: they take a type apart into its scalars, the leaves, and may change
/// in any version.
///
/// # Safety
///
/// `leaves` must list scalars that lie inside of the type's memory, at multiples
/// of their size and without overlapping, and always the same ones. The size of
/// the type is a multiple of [`ALIGN`](Self::ALIGN). `from_leaves`, `to_leaves`
/// and `place` must follow that order. A type that has a texture or sampler in it must
/// not be [`PLAIN`](Self::PLAIN).
pub unsafe trait KernelType: Copy + Send + Sync + 'static {
    /// Whether any bits make a value of the type that is safe to use. Those of
    /// textures and samplers are not: they have to come from an argument.
    const PLAIN: bool = true;

    /// What the type's addresses are multiples of on every device: the size of
    /// its largest scalar. Processors with 32 bits may ask for less.
    const ALIGN: u32;

    /// What a value of the type is inside a kernel.
    type Value: Copy + IntoValue<Self> + Merge + Staged<Type = Self> + 'static;
    /// What a variable or buffer element of the type is inside a kernel.
    type Place: Variable<Type = Self>;

    /// Lists the scalars of the type, the first at `offset`.
    fn leaves(offset: u32, out: &mut Vec<Leaf>);
    /// The value made of one value per leaf.
    ///
    /// # Safety
    ///
    /// The leaves must be those of a value of the type, unless it is
    /// [`PLAIN`](Self::PLAIN).
    unsafe fn from_leaves(leaves: &[ValueID]) -> Self::Value;
    /// The leaves of a value.
    fn to_leaves(value: &Self::Value, out: &mut Vec<ValueID>);
    /// # Safety
    ///
    /// All leaves of the type must exist at `base`.
    unsafe fn place(base: PlaceBase) -> Self::Place;
    /// `self` as a constant of the kernel.
    fn constant(self) -> Self::Value;

    /// The scalars of the type, the first at the start.
    fn leaf_list() -> Vec<Leaf> {
        let mut out = Vec::new();
        Self::leaves(0, &mut out);
        out
    }

    /// The number of scalars in the type.
    fn leaf_count() -> usize {
        Self::leaf_list().len()
    }
}

/// One scalar of a type, and where it is in the type's memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Leaf {
    /// Its type.
    pub scalar: Scalar,
    /// Bytes from the start of the memory.
    pub offset: u32,
}

/// What a kernel computes with for a type.
pub(crate) type Value<T> = <T as KernelType>::Value;

/// A kernel type that can be in a buffer: plain data without padding.
pub trait Element: KernelType + bytemuck::Pod {}

impl<T: KernelType + bytemuck::Pod> Element for T {}

/// A type a parameter that is not a slice can have.
pub trait Argument: KernelType {
    /// What the caller passes.
    type Host<'a>;

    /// Adds what the caller passed to the arguments.
    fn bind(host: Self::Host<'_>, invocation: &mut Invocation);

    /// Takes it from the arguments of the kernel being built.
    fn parameter() -> Self::Value {
        let leaves = Self::leaf_list();
        let ids: Vec<_> = Builder::with(|b| {
            let offset = b.data_parameter(size_of::<Self>() as u32, Self::ALIGN);
            leaves.iter().map(|leaf| b.argument(leaf.scalar, offset + leaf.offset)).collect()
        });
        // SAFETY: the caller of the kernel gave a value of the type.
        unsafe { Self::from_leaves(&ids) }
    }
}

/// Anything that can stand for a value of the type `T` in a kernel: the value
/// itself or a constant.
pub trait IntoValue<T: KernelType>: Copy {
    /// The value.
    fn into_value(self) -> T::Value;
}

impl<T: KernelType> IntoValue<T> for T {
    fn into_value(self) -> T::Value {
        self.constant()
    }
}

/// The reverse of [`IntoValue`]: something whose kernel type is known.
pub trait Staged: Copy {
    /// The type of the value.
    type Type: KernelType;

    /// The value.
    fn stage(self) -> <Self::Type as KernelType>::Value;
}

/// A type that is one scalar. Only Mibri implements it.
pub trait Primitive:
    seal::Primitive + KernelType<Value = Expr<Self>, Place = Place<Self>> + Default + PartialEq + fmt::Debug
{
    /// The scalar that the type is.
    const SCALAR: Scalar;

    /// `self` as the representation holds constants.
    fn to_constant(self) -> Constant;
}

/// A number of any type, on which `+`, `-`, `*` and `/` work.
pub trait Number: Primitive + for<'a> Argument<Host<'a> = Self> + bytemuck::Pod + PartialOrd {
    /// The nearest value of the type.
    fn from_f64(value: f64) -> Self;
}

/// A number without a fraction.
pub trait Integer: Number + Bits {}

/// A number with a fraction: `f16`, `f32` or `f64`.
pub trait Float: Number {}

/// The floats that every target computes exponentials, sines and the like of.
pub trait Real: Float {}

macro_rules! primitive {
    ($type:ty, $scalar:ident, |$value:ident| $constant:expr) => {
        // SAFETY: the type is its only leaf.
        unsafe impl KernelType for $type {
            const ALIGN: u32 = Scalar::$scalar.size();

            type Value = Expr<Self>;
            type Place = Place<Self>;

            fn leaves(offset: u32, out: &mut Vec<Leaf>) {
                out.push(Leaf { scalar: Scalar::$scalar, offset });
            }

            unsafe fn from_leaves(leaves: &[ValueID]) -> Self::Value {
                Expr::new(leaves[0])
            }

            fn to_leaves(value: &Self::Value, out: &mut Vec<ValueID>) {
                out.push(value.id());
            }

            unsafe fn place(base: PlaceBase) -> Self::Place {
                Place::new(base)
            }

            #[track_caller]
            fn constant(self) -> Self::Value {
                Expr::new(Builder::with(|b| b.constant(self.to_constant())))
            }
        }

        impl seal::Primitive for $type {}

        impl Primitive for $type {
            const SCALAR: Scalar = Scalar::$scalar;

            fn to_constant(self) -> Constant {
                let $value = self;
                $constant
            }
        }

        impl Staged for $type {
            type Type = Self;

            fn stage(self) -> Expr<Self> {
                self.constant()
            }
        }
    };
}

macro_rules! numbers {
    ($($type:ident $kind:ident |$from:ident| $convert:expr;)*) => {
        $(
            impl Number for $type {
                fn from_f64($from: f64) -> Self {
                    $convert
                }
            }

            impl $kind for $type {}

            impl From<$type> for Expr<$type> {
                fn from(value: $type) -> Self {
                    value.constant()
                }
            }

            impl Argument for $type {
                type Host<'a> = Self;

                fn bind(host: Self, invocation: &mut Invocation) {
                    invocation.data(&host);
                }
            }
        )*
    };
}

primitive!(bool, Bool, |v| Constant::bool(v));
primitive!(i8, I8, |v| Constant::integer(Scalar::I8, v as i128));
primitive!(u8, U8, |v| Constant::integer(Scalar::U8, v as i128));
primitive!(i16, I16, |v| Constant::integer(Scalar::I16, v as i128));
primitive!(u16, U16, |v| Constant::integer(Scalar::U16, v as i128));
primitive!(i32, I32, |v| Constant::integer(Scalar::I32, v as i128));
primitive!(u32, U32, |v| Constant::integer(Scalar::U32, v as i128));
primitive!(i64, I64, |v| Constant::integer(Scalar::I64, v as i128));
primitive!(u64, U64, |v| Constant::integer(Scalar::U64, v as i128));
primitive!(f16, F16, |v| Constant { scalar: Scalar::F16, bits: v.to_bits() as u64 });
primitive!(f32, F32, |v| Constant { scalar: Scalar::F32, bits: v.to_bits() as u64 });
primitive!(f64, F64, |v| Constant { scalar: Scalar::F64, bits: v.to_bits() });

numbers! {
    i8 Integer |v| v as Self;
    u8 Integer |v| v as Self;
    i16 Integer |v| v as Self;
    u16 Integer |v| v as Self;
    i32 Integer |v| v as Self;
    u32 Integer |v| v as Self;
    i64 Integer |v| v as Self;
    u64 Integer |v| v as Self;
    f16 Float |v| Constant::nearest_half(v);
    f32 Float |v| v as Self;
    f64 Float |v| v;
}

impl Real for f16 {}
impl Real for f32 {}
