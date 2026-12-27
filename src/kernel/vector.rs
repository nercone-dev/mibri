use super::{Argument, Expr, Integer, IntoValue, KernelType, Leaf, Number, Place, PlaceBase, Real, Staged};
use crate::ir::{BinaryOp, ValueID};
use crate::program::Invocation;
use bytemuck::{Pod, Zeroable};
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Rem, Shl, Shr, Sub};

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

impl<T: Copy> Vector<T, 4> {
    /// A vector of these components.
    pub const fn new(x: T, y: T, z: T, w: T) -> Self {
        Self([x, y, z, w])
    }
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

/// Constants where a value of the kernel is asked for by `Into`.
macro_rules! constants_into {
    ($($type:ty),*) => {
        $(
            impl From<$type> for Expr<$type> {
                fn from(value: $type) -> Self {
                    value.constant()
                }
            }
        )*
    };
}

constants_into!(f32, f64, u32, i32, u64, i64, u16, i16, u8, i8, half::f16);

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

impl<T: super::Primitive, const N: usize> Staged for Vector<Expr<T>, N>
where
    Vector<T, N>: KernelType<Value = Self>,
{
    type Type = Vector<T, N>;

    fn stage(self) -> Self {
        self
    }
}

/// Operators of vectors, per component. The other side is a vector of anything
/// that the components take, or one number.
macro_rules! vector_operators {
    ($bound:ident: $($trait:ident $method:ident),*) => {
        $(
            impl<A: $trait<B>, B, const N: usize> $trait<Vector<B, N>> for Vector<A, N> {
                type Output = Vector<A::Output, N>;

                fn $method(self, other: Vector<B, N>) -> Self::Output {
                    let mut others = other.0.into_iter();
                    Vector(self.0.map(|a| match others.next() {
                        Some(b) => a.$method(b),
                        None => unreachable!("both vectors have the same length"),
                    }))
                }
            }

            impl<T: $bound, const N: usize> $trait<Expr<T>> for Vector<Expr<T>, N> {
                type Output = Self;

                fn $method(self, other: Expr<T>) -> Self {
                    self.map(|a| a.$method(other))
                }
            }

            impl<T: $bound, const N: usize> $trait<T> for Vector<Expr<T>, N> {
                type Output = Self;

                fn $method(self, other: T) -> Self {
                    self.map(|a| a.$method(other))
                }
            }

            impl<T: $bound, const N: usize> $trait<Vector<Expr<T>, N>> for Expr<T> {
                type Output = Vector<Expr<T>, N>;

                fn $method(self, other: Vector<Expr<T>, N>) -> Self::Output {
                    other.map(|b| self.$method(b))
                }
            }
        )*
    };
}

/// Operators with a constant on the left, or without anything of a kernel.
/// Rust allows them for one type at a time only.
macro_rules! constant_operators {
    ($operators:tt: $($type:ty),*) => {
        $(constant_operators!(@ $type; $operators);)*
    };
    (@ $type:ty; [$($trait:ident $method:ident),*]) => {
        $(
            impl<const N: usize> $trait<$type> for Vector<$type, N> {
                type Output = Self;

                fn $method(self, other: $type) -> Self {
                    self.map(|a| a.$method(other))
                }
            }

            impl<const N: usize> $trait<Vector<Expr<$type>, N>> for $type {
                type Output = Vector<Expr<$type>, N>;

                fn $method(self, other: Vector<Expr<$type>, N>) -> Self::Output {
                    other.map(|b| self.$method(b))
                }
            }
        )*
    };
}

vector_operators!(Number: Add add, Sub sub, Mul mul, Div div);
vector_operators!(Integer: Rem rem, Shl shl, Shr shr, BitAnd bitand, BitOr bitor, BitXor bitxor);
constant_operators!([Add add, Sub sub, Mul mul, Div div]: f32, f64, half::f16, u32, i32, u64, i64, u16, i16, u8, i8);

impl<T: Neg<Output = T>, const N: usize> Neg for Vector<T, N> {
    type Output = Self;

    fn neg(self) -> Self {
        Self(self.0.map(|v| -v))
    }
}

/// One number or one per component.
pub trait PerComponent<T: Number, const N: usize> {
    /// A value for each component.
    fn components(self) -> [Expr<T>; N];
}

impl<T: Number, const N: usize> PerComponent<T, N> for Vector<Expr<T>, N> {
    fn components(self) -> [Expr<T>; N] {
        self.0
    }
}

impl<T: Number, const N: usize> PerComponent<T, N> for Vector<T, N> {
    fn components(self) -> [Expr<T>; N] {
        self.0.map(KernelType::constant)
    }
}

impl<T: Number, const N: usize> PerComponent<T, N> for Expr<T> {
    fn components(self) -> [Expr<T>; N] {
        [self; N]
    }
}

impl<T: Number, const N: usize> PerComponent<T, N> for T {
    fn components(self) -> [Expr<T>; N] {
        [self.constant(); N]
    }
}

/// Per component, like the operators.
impl<T: Number, const N: usize> Vector<Expr<T>, N> {
    fn with(self, op: BinaryOp, other: impl PerComponent<T, N>) -> Self {
        self.zip(Vector(other.components()), |a, b| a.binary(op, b))
    }

    /// The smaller of each two components.
    pub fn min(self, other: impl PerComponent<T, N>) -> Self {
        self.with(BinaryOp::Min, other)
    }

    /// The larger of each two components.
    pub fn max(self, other: impl PerComponent<T, N>) -> Self {
        self.with(BinaryOp::Max, other)
    }

    /// Each component held to the range from `low` to `high`.
    pub fn clamp(self, low: impl PerComponent<T, N>, high: impl PerComponent<T, N>) -> Self {
        self.max(low).min(high)
    }

    /// The components without their signs.
    pub fn abs(self) -> Self {
        self.map(Expr::abs)
    }

    /// Converts each component as `as` does.
    pub fn cast<U: Number>(self) -> Vector<Expr<U>, N> {
        self.map(Expr::cast)
    }

    /// The sum of the components.
    pub fn sum(self) -> Expr<T> {
        let [first, rest @ ..] = &self.0[..] else { return T::from_f64(0.0).constant() };
        rest.iter().fold(*first, |sum, v| sum + *v)
    }

    /// The scalar product.
    pub fn dot(self, other: Self) -> Expr<T> {
        (self * other).sum()
    }

    /// The component `index`, or the last one beyond the end.
    pub fn component(self, index: impl IntoValue<u32>) -> Expr<T> {
        let index = index.into_value();
        let last = self.0[N - 1];
        (0..N - 1)
            .rev()
            .fold(last, |other, i| index.compare(crate::ir::CompareOp::Eq, i as u32).select::<T>(self.0[i], other))
    }
}

impl<T: Integer, const N: usize> Vector<Expr<T>, N> {
    /// Whether all components are equal.
    pub fn equals(self, other: impl PerComponent<T, N>) -> Expr<bool> {
        let other = other.components();
        let mut result = true.constant();
        for (a, b) in self.0.into_iter().zip(other) {
            result = result & a.compare(crate::ir::CompareOp::Eq, b);
        }
        result
    }
}

impl<T: Real, const N: usize> Vector<Expr<T>, N> {
    /// The length of the vector.
    pub fn length(self) -> Expr<T> {
        self.dot(self).sqrt()
    }

    /// The distance between two points.
    pub fn distance(self, other: Self) -> Expr<T> {
        (self - other).length()
    }

    /// The vector of length one in the same direction. A zero vector gives NaN.
    pub fn normalize(self) -> Self {
        self * self.dot(self).recip_sqrt()
    }

    /// Each component rounded down.
    pub fn floor(self) -> Self {
        self.map(Expr::floor)
    }

    /// What each component has beyond the whole number below it.
    pub fn fract(self) -> Self {
        self.map(Expr::fract)
    }

    /// The square root of each component.
    pub fn sqrt(self) -> Self {
        self.map(Expr::sqrt)
    }

    /// Each component to the power of the one of `exponent`.
    pub fn powf(self, exponent: impl PerComponent<T, N>) -> Self {
        self.zip(Vector(exponent.components()), |a, b| a.powf(b))
    }

    /// `self * (1 - t) + other * t`
    pub fn mix(self, other: Self, t: impl IntoValue<T>) -> Self {
        let t = t.into_value();
        self.zip(other, |a, b| a.mix(b, t))
    }

    /// The direction of light coming along `self` off a surface with this
    /// normal.
    pub fn reflect(self, normal: Self) -> Self {
        self - normal * (self.dot(normal) * T::from_f64(2.0))
    }
}

impl<T: Number> Vector<Expr<T>, 3> {
    /// The vector product.
    pub fn cross(self, other: Self) -> Self {
        self.yzx() * other.zxy() - self.zxy() * other.yzx()
    }
}

impl<const N: usize> Vector<f32, N> {
    /// The scalar product.
    pub fn dot(self, other: Self) -> f32 {
        self.0.iter().zip(other.0).map(|(a, b)| a * b).sum()
    }

    /// The length of the vector.
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    /// The vector of length one in the same direction. A zero vector gives NaN.
    pub fn normalize(self) -> Self {
        self / self.length()
    }
}

impl Vector<f32, 3> {
    /// The vector product.
    pub fn cross(self, other: Self) -> Self {
        self.yzx() * other.zxy() - self.zxy() * other.yzx()
    }
}

/// A matrix of four columns, for transforming positions.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, mibri_macros::KernelType)]
pub struct Float4x4 {
    /// The columns, one after the other.
    pub columns: Vector<f32, 16>,
}

impl Float4x4 {
    /// The matrix that changes nothing.
    pub const IDENTITY: Self =
        Self { columns: Vector([1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.]) };

    /// A matrix of these columns.
    pub fn from_columns(columns: [[f32; 4]; 4]) -> Self {
        Self { columns: Vector(std::array::from_fn(|i| columns[i / 4][i % 4])) }
    }

    /// Moves positions by `by`.
    pub fn translation(by: Float3) -> Self {
        let mut matrix = Self::IDENTITY;
        matrix.columns.0[12..15].copy_from_slice(&by.0);
        matrix
    }

    /// Multiplies the axes with the components of `by`.
    pub fn scale(by: Float3) -> Self {
        let mut matrix = Self::IDENTITY;
        (0..3).for_each(|i| matrix.columns.0[i * 5] = by.0[i]);
        matrix
    }

    /// Turns by `angle` radians around `axis`, counter-clockwise when the axis
    /// points at the viewer.
    pub fn rotation(axis: Float3, angle: f32) -> Self {
        let Vector([x, y, z]) = axis.normalize();
        let (s, c) = angle.sin_cos();
        let t = 1.0 - c;
        Self::from_columns([
            [t * x * x + c, t * x * y + s * z, t * x * z - s * y, 0.0],
            [t * x * y - s * z, t * y * y + c, t * y * z + s * x, 0.0],
            [t * x * z + s * y, t * y * z - s * x, t * z * z + c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    /// A camera at `eye` looking at `target`, along negative z.
    pub fn look_at(eye: Float3, target: Float3, up: Float3) -> Self {
        let f = (target - eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        Self::from_columns([
            [s.x(), u.x(), -f.x(), 0.0],
            [s.y(), u.y(), -f.y(), 0.0],
            [s.z(), u.z(), -f.z(), 0.0],
            [-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
        ])
    }

    /// A perspective projection to depths from 0 at `near` to 1 at `far`.
    /// `fov` is the vertical field of view in radians.
    pub fn perspective(fov: f32, aspect: f32, near: f32, far: f32) -> Self {
        let f = 1.0 / (fov / 2.0).tan();
        Self::from_columns([
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, far / (near - far), -1.0],
            [0.0, 0.0, near * far / (near - far), 0.0],
        ])
    }

    /// Maps pixels, counted from the top left corner, to clip space.
    pub fn pixels(width: f32, height: f32) -> Self {
        Self::from_columns([
            [2.0 / width, 0.0, 0.0, 0.0],
            [0.0, -2.0 / height, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0, 1.0],
        ])
    }

    /// The product of the matrix and a column.
    pub fn transform(&self, v: Float4) -> Float4 {
        Vector(std::array::from_fn(|row| (0..4).map(|column| self.columns.0[column * 4 + row] * v.0[column]).sum()))
    }
}

impl Mul for Float4x4 {
    type Output = Self;

    /// The transformation that applies `other` first.
    fn mul(self, other: Self) -> Self {
        Self::from_columns(std::array::from_fn(|c| {
            self.transform(Vector(std::array::from_fn(|r| other.columns.0[c * 4 + r]))).0
        }))
    }
}

impl Float4x4Value {
    /// The product of the matrix and a column.
    pub fn transform(self, v: Vector<Expr<f32>, 4>) -> Vector<Expr<f32>, 4> {
        Vector(std::array::from_fn(|row| {
            let term = |column: usize| self.columns.0[column * 4 + row] * v.0[column];
            term(0) + term(1) + term(2) + term(3)
        }))
    }
}
