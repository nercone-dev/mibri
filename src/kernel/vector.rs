use super::{Expr, Float, KernelType, Lift, Merge, Number, Primitive};
use crate::ir::{Scalar, Value};
use std::ops;

/// A number with a square root: a float of the host or of a kernel.
pub trait Real:
    Copy + ops::Add<Output = Self> + ops::Sub<Output = Self> + ops::Mul<Output = Self> + ops::Div<Output = Self>
{
    fn sqrt(self) -> Self;
}

impl Real for f32 {
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
}

impl Real for f64 {
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
}

impl<T: Float> Real for Expr<T> {
    fn sqrt(self) -> Self {
        Expr::sqrt(self)
    }
}

macro_rules! vector {
    ($name:ident $count:literal: $($field:ident)+) => {
        /// A vector, without padding. Its parts are numbers of the host, or of a
        /// kernel (`Expr`).
        #[repr(C)]
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
        pub struct $name<T> {
            $(pub $field: T,)+
        }

        impl<T> $name<T> {
            pub const fn new($($field: T),+) -> Self {
                Self { $($field),+ }
            }

            /// Each part changed by `change`.
            pub fn map<U>(self, mut change: impl FnMut(T) -> U) -> $name<U> {
                $name { $($field: change(self.$field)),+ }
            }

            /// The parts of two vectors combined by `combine`.
            pub fn zip<U, V>(self, other: $name<U>, mut combine: impl FnMut(T, U) -> V) -> $name<V> {
                $name { $($field: combine(self.$field, other.$field)),+ }
            }
        }

        impl<T: Copy> $name<T> {
            /// All parts the same.
            pub const fn splat(value: T) -> Self {
                Self { $($field: value),+ }
            }

            pub const fn to_array(self) -> [T; $count] {
                [$(self.$field),+]
            }
        }

        impl<T: Copy + ops::Add<Output = T> + ops::Mul<Output = T>> $name<T> {
            /// The sum of the products of the parts.
            pub fn dot(self, other: Self) -> T {
                let [first, rest @ ..] = self.zip(other, |a, b| a * b).to_array();
                rest.into_iter().fold(first, |sum, product| sum + product)
            }
        }

        impl<T: Real> $name<T> {
            pub fn length(self) -> T {
                self.dot(self).sqrt()
            }

            /// The vector of length one in the same direction.
            pub fn normalize(self) -> Self {
                let length = self.length();
                self.map(|part| part / length)
            }
        }

        impl<T: Primitive> $name<Expr<T>> {
            /// A vector of a kernel, of values of the kernel or of the host.
            pub fn of($($field: impl Into<Expr<T>>),+) -> Self {
                Self { $($field: $field.into()),+ }
            }
        }

        impl<T: ops::Neg<Output = T>> ops::Neg for $name<T> {
            type Output = Self;

            fn neg(self) -> Self {
                self.map(|part| -part)
            }
        }

        vector!(@operators $name: Add add AddAssign add_assign, Sub sub SubAssign sub_assign,
            Mul mul MulAssign mul_assign, Div div DivAssign div_assign);
        vector!(@scaled $name: Mul mul, Div div);

        // SAFETY: the parts lie one after the other without padding (`repr(C)` of
        // one type), and take every pattern of bits.
        unsafe impl<T: Primitive + KernelType<Value = Expr<T>>> KernelType for $name<T> {
            type Value = $name<Expr<T>>;

            fn layout(offset: u32, visit: &mut dyn FnMut(u32, Scalar)) {
                for part in 0..$count {
                    visit(offset + part * T::SCALAR.bytes(), T::SCALAR);
                }
            }
        }

        impl<T: Merge> Merge for $name<T> {
            fn each(&mut self, visit: &mut dyn FnMut(&mut Value)) {
                $(self.$field.each(visit);)+
            }

            fn dead() -> Self {
                Self { $($field: T::dead()),+ }
            }
        }

        impl<T: Primitive> Lift for $name<Expr<T>> {
            type Kernel = Self;

            fn lift(self) -> Self {
                self
            }
        }

        impl<T: Primitive> From<$name<T>> for $name<Expr<T>> {
            fn from(value: $name<T>) -> Self {
                value.map(Expr::new)
            }
        }
    };
    (@operators $name:ident: $($trait:ident $method:ident $assign:ident $assign_method:ident),+) => {$(
        impl<T: ops::$trait<Output = T>> ops::$trait for $name<T> {
            type Output = Self;

            fn $method(self, other: Self) -> Self {
                self.zip(other, ops::$trait::$method)
            }
        }

        impl<T: Copy, R> ops::$assign<R> for $name<T>
        where
            Self: ops::$trait<R, Output = Self>,
        {
            fn $assign_method(&mut self, other: R) {
                *self = ops::$trait::$method(*self, other);
            }
        }
    )+};
    (@scaled $name:ident: $($trait:ident $method:ident),+) => {$(
        impl<T: Copy + ops::$trait<Output = T>> ops::$trait<T> for $name<T> {
            type Output = Self;

            fn $method(self, other: T) -> Self {
                self.map(|part| ops::$trait::$method(part, other))
            }
        }

        impl<T: Number> ops::$trait<T> for $name<Expr<T>> {
            type Output = Self;

            fn $method(self, other: T) -> Self {
                self.map(|part| ops::$trait::$method(part, other))
            }
        }
    )+};
}

vector!(Vector2 2: x y);
vector!(Vector3 3: x y z);
vector!(Vector4 4: x y z w);

impl<T: Copy + ops::Sub<Output = T> + ops::Mul<Output = T>> Vector3<T> {
    pub fn cross(self, other: Self) -> Self {
        Self {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }
}

impl<T> Vector3<T> {
    pub fn xy(self) -> Vector2<T> {
        Vector2 { x: self.x, y: self.y }
    }
}

impl<T> Vector4<T> {
    pub fn xy(self) -> Vector2<T> {
        Vector2 { x: self.x, y: self.y }
    }

    pub fn xyz(self) -> Vector3<T> {
        Vector3 { x: self.x, y: self.y, z: self.z }
    }
}

pub type Float2 = Vector2<f32>;
pub type Float3 = Vector3<f32>;
pub type Float4 = Vector4<f32>;
pub type Int2 = Vector2<i32>;
pub type Int3 = Vector3<i32>;
pub type Int4 = Vector4<i32>;
pub type UInt2 = Vector2<u32>;
pub type UInt3 = Vector3<u32>;
pub type UInt4 = Vector4<u32>;
