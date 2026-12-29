//! Vectors.

mod functions;
mod operators;

use super::place::PlaceBase;
use super::types::{Leaf, Staged};
use super::{Argument, Expr, IntoValue, KernelType, Number, Place, Primitive};
use crate::invocation::Invocation;
use crate::ir::ValueID;
use bytemuck::{Pod, Zeroable};
pub use functions::PerComponent;

/// `N` components. The same type holds numbers on the host and, as
/// `Vector<Expr<T>, N>`, values inside a kernel. In memory the components
/// follow each other without padding: a `Float3` takes 12 bytes everywhere.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Vector<T, const N: usize>(pub [T; N]);

/// Two `f32`.
pub type Float2 = Vector<f32, 2>;
/// Three `f32`, 12 bytes in memory.
pub type Float3 = Vector<f32, 3>;
/// Four `f32`.
pub type Float4 = Vector<f32, 4>;
/// Two `i32`.
pub type Int2 = Vector<i32, 2>;
/// Three `i32`, 12 bytes in memory.
pub type Int3 = Vector<i32, 3>;
/// Four `i32`.
pub type Int4 = Vector<i32, 4>;
/// Two `u32`.
pub type UInt2 = Vector<u32, 2>;
/// Three `u32`, 12 bytes in memory.
pub type UInt3 = Vector<u32, 3>;
/// Four `u32`.
pub type UInt4 = Vector<u32, 4>;

impl<T: Copy, const N: usize> Vector<T, N> {
    /// A vector whose components are all `value`.
    pub const fn splat(value: T) -> Self {
        Self([value; N])
    }

    /// The vector of what `f` makes of each component.
    pub fn map<U>(self, f: impl FnMut(T) -> U) -> Vector<U, N> {
        Vector(self.0.map(f))
    }

    /// The vector of what `f` makes of each pair of components.
    pub fn zip<U: Copy, V>(self, other: Vector<U, N>, mut f: impl FnMut(T, U) -> V) -> Vector<V, N> {
        Vector(std::array::from_fn(|i| f(self.0[i], other.0[i])))
    }
}

impl<T: Copy> Vector<T, 2> {
    /// A vector of these components.
    pub const fn new(x: T, y: T) -> Self {
        Self([x, y])
    }

    /// The same with a third component.
    pub fn extend(self, z: impl Into<T>) -> Vector<T, 3> {
        Vector([self.0[0], self.0[1], z.into()])
    }
}

impl<T: Copy> Vector<T, 3> {
    /// A vector of these components.
    pub const fn new(x: T, y: T, z: T) -> Self {
        Self([x, y, z])
    }

    /// The same with a fourth component.
    pub fn extend(self, w: impl Into<T>) -> Vector<T, 4> {
        Vector([self.0[0], self.0[1], self.0[2], w.into()])
    }
}

impl<T: Copy> Vector<T, 4> {
    /// A vector of these components.
    pub const fn new(x: T, y: T, z: T, w: T) -> Self {
        Self([x, y, z, w])
    }
}

/// `components: name indices, ...`: the methods that choose components.
macro_rules! swizzles {
    ($($n:literal: $($name:ident $($index:literal)*),*;)*) => {
        $(
            impl<T: Copy> Vector<T, $n> {
                $(swizzles!(@ $name $($index)*);)*
            }
        )*
    };
    (@ $name:ident $index:literal) => {
        /// One component.
        pub fn $name(self) -> T {
            self.0[$index]
        }
    };
    (@ $name:ident $($index:literal)*) => {
        /// Some of the components, in this order.
        pub fn $name(self) -> Vector<T, { [$($index),*].len() }> {
            Vector([$(self.0[$index]),*])
        }
    };
}

swizzles! {
    2: x 0, y 1, r 0, g 1, xy 0 1, yx 1 0, xx 0 0, yy 1 1, rg 0 1;
    3: x 0, y 1, z 2, r 0, g 1, b 2, xy 0 1, xz 0 2, yz 1 2, yx 1 0, zx 2 0, zy 2 1, xyz 0 1 2, xzy 0 2 1,
       yxz 1 0 2, yzx 1 2 0, zxy 2 0 1, zyx 2 1 0, xxx 0 0 0, yyy 1 1 1, zzz 2 2 2, rg 0 1, gb 1 2, rgb 0 1 2,
       bgr 2 1 0;
    4: x 0, y 1, z 2, w 3, r 0, g 1, b 2, a 3, xy 0 1, xz 0 2, xw 0 3, yz 1 2, yw 1 3, zw 2 3, yx 1 0, wz 3 2,
       xyz 0 1 2, yzw 1 2 3, zyx 2 1 0, yzx 1 2 0, zxy 2 0 1, www 3 3 3, xyzw 0 1 2 3, wzyx 3 2 1 0, zwxy 2 3 0 1,
       rg 0 1, gb 1 2, ba 2 3, rgb 0 1 2, bgr 2 1 0, gba 1 2 3, rgba 0 1 2 3, bgra 2 1 0 3;
}

macro_rules! constructors {
    ($($name:ident $type:ident ($($part:ident),*);)*) => {
        $(
            /// Makes a vector inside a kernel.
            pub fn $name($($part: impl IntoValue<$type>),*) -> Vector<Expr<$type>, { [$(stringify!($part)),*].len() }> {
                Vector([$($part.into_value()),*])
            }
        )*
    };
}

constructors! {
    float2 f32 (x, y);
    float3 f32 (x, y, z);
    float4 f32 (x, y, z, w);
    int2 i32 (x, y);
    int3 i32 (x, y, z);
    int4 i32 (x, y, z, w);
    uint2 u32 (x, y);
    uint3 u32 (x, y, z);
    uint4 u32 (x, y, z, w);
}

// SAFETY: transparent over an array of plain data.
unsafe impl<T: Zeroable, const N: usize> Zeroable for Vector<T, N> {}
// SAFETY: as above.
unsafe impl<T: Pod, const N: usize> Pod for Vector<T, N> {}

impl<T: Default + Copy, const N: usize> Default for Vector<T, N> {
    fn default() -> Self {
        Self([T::default(); N])
    }
}

// SAFETY: transparent over an array of scalars.
unsafe impl<T: Number, const N: usize> KernelType for Vector<T, N> {
    const ALIGN: u32 = T::ALIGN;

    type Value = Vector<Expr<T>, N>;
    type Place = Place<Self>;

    fn leaves(offset: u32, out: &mut Vec<Leaf>) {
        const { assert!(N > 0, "a vector has at least one component") };
        out.extend((0..N as u32).map(|i| Leaf { scalar: T::SCALAR, offset: offset + i * T::SCALAR.size() }));
    }

    unsafe fn from_leaves(leaves: &[ValueID]) -> Self::Value {
        Vector(std::array::from_fn(|i| Expr::new(leaves[i])))
    }

    fn to_leaves(value: &Self::Value, out: &mut Vec<ValueID>) {
        out.extend(value.0.iter().map(|v| v.id()));
    }

    unsafe fn place(base: PlaceBase) -> Self::Place {
        Place::new(base)
    }

    fn constant(self) -> Self::Value {
        Vector(self.0.map(KernelType::constant))
    }
}

impl<T: Number, const N: usize> Argument for Vector<T, N> {
    type Host<'a> = Self;

    fn bind(host: Self, invocation: &mut Invocation) {
        invocation.data(&host);
    }
}

impl<T: Number, const N: usize> IntoValue<Vector<T, N>> for Vector<Expr<T>, N> {
    fn into_value(self) -> Self {
        self
    }
}

impl<T: Primitive, const N: usize> Staged for Vector<Expr<T>, N>
where
    Vector<T, N>: KernelType<Value = Self>,
{
    type Type = Vector<T, N>;

    fn stage(self) -> Self {
        self
    }
}
