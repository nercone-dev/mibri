//! Matrices.

use super::{Expr, Float3, Float4, Vector};
use std::ops::Mul;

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
