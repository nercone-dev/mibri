//! Implementations that many types of the kernel language share.

/// `Clone`, `Copy` and `Debug` of a type with a parameter that only says what it
/// stands for. (A derived one would ask the same of `T`.)
macro_rules! copy_and_debug {
    ($type:ident.$field:ident) => {
        impl<T> Clone for $type<T> {
            fn clone(&self) -> Self {
                *self
            }
        }

        impl<T> Copy for $type<T> {}

        impl<T> std::fmt::Debug for $type<T> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_tuple(stringify!($type)).field(&self.$field).finish()
            }
        }
    };
}

/// [`KernelType`](super::KernelType) of pointers, handles, textures and samplers. In memory
/// each is a `u64` that says where something is, and in a kernel a type of its own around an
/// `Expr<u64>`.
///
/// `bits` gives the `u64` of the host, `wrap` makes the value of a kernel of an
/// `Expr<u64>`, and `unwrap` takes it out again. `plain` is
/// [`KernelType::PLAIN`](super::KernelType::PLAIN): false if a value leads to its resource
/// without `unsafe`.
macro_rules! reference {
    (
        impl[$($generics:tt)*] $type:ty as $value:ty;
        plain: $plain:literal, bits: $bits:path, wrap: $wrap:path, unwrap: $unwrap:path
    ) => {
        // SAFETY: the type is one `u64`, its only leaf.
        unsafe impl<$($generics)*> $crate::kernel::KernelType for $type {
            const PLAIN: bool = $plain;
            const ALIGN: u32 = $crate::ir::Scalar::U64.size();

            type Value = $value;
            type Place = $crate::kernel::Place<Self>;

            fn leaves(offset: u32, out: &mut Vec<$crate::kernel::types::Leaf>) {
                <u64 as $crate::kernel::KernelType>::leaves(offset, out);
            }

            unsafe fn from_leaves(leaves: &[$crate::ir::ValueID]) -> $value {
                $wrap($crate::kernel::Expr::new(leaves[0]))
            }

            fn to_leaves(value: &$value, out: &mut Vec<$crate::ir::ValueID>) {
                out.push($unwrap(*value).id());
            }

            unsafe fn place(base: $crate::kernel::place::PlaceBase) -> Self::Place {
                $crate::kernel::Place::new(base)
            }

            fn constant(self) -> $value {
                $wrap($bits(self).constant())
            }
        }

        impl<$($generics)*> $crate::kernel::IntoValue<$type> for $value {
            fn into_value(self) -> Self {
                self
            }
        }

        impl<$($generics)*> $crate::kernel::types::Staged for $value {
            type Type = $type;

            fn stage(self) -> Self {
                self
            }
        }
    };
}

pub(super) use copy_and_debug;
pub(super) use reference;
