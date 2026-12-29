//! Edge functions: on which side of its edges a place lies.
//!
//! Triangles are not clipped. Edge functions of homogeneous coordinates ("Triangle Scan Conversion
//! using 2D Homogeneous Coordinates", Olano and Greer 1997) are right for corners behind the viewer,
//! too. Their factors are computed from the corners in clip space as if with twice the digits, so
//! that edges stay where they are when corners are far away. The triangles on both sides of an edge
//! get exactly opposite factors: they never both cover a sample and never leave one out.

use crate::ir::CompareOp;
use crate::kernel::{
    Expr, Float2, Float3, Float4, KernelType, Language, Value, Variable, Vector, View, float3, float4,
};
use mibri_macros::function;

/// An edge from one corner to the next, as the factors of its function for x, for y and without any.
pub(super) struct Edge;

impl Edge {
    /// The factors of an edge. The edge the other way round gives exactly the negative.
    pub(super) fn between(a: Value<Float4>, b: Value<Float4>) -> Value<Float3> {
        float3(
            Self::difference(a.w(), b.y(), a.y(), b.w()),
            Self::difference(a.x(), b.w(), a.w(), b.x()),
            Self::difference(a.y(), b.x(), a.x(), b.y()),
        )
    }

    /// `a * b - c * d` with hardly more error than one rounding. Exchanging
    /// the products gives exactly the negative.
    fn difference(a: Expr<f32>, b: Expr<f32>, c: Expr<f32>, d: Expr<f32>) -> Expr<f32> {
        Language::precise(|| {
            let (first, second) = (a * b, c * d);
            let (lost_first, lost_second) = (a.mul_add(b, -first), c.mul_add(d, -second));
            (first - second) + (lost_first - lost_second)
        })
    }

    /// A power of two that brings a number near 1. It changes no digit of the factors, only their
    /// exponents.
    #[function]
    pub(super) fn scale(size: f32) -> f32 {
        let exponent = (size.bitcast::<u32>() >> 23).clamp(1, 253);
        ((254 - exponent) << 23).bitcast::<f32>()
    }

    /// Twice the area between a point and an edge, times the corners' w: of
    /// one sign on one side of the edge, of the other on the other.
    pub(super) fn side(at: Value<Float2>, edge: Value<Float3>) -> Expr<f32> {
        Language::precise(|| (edge.x() * at.x() + edge.y() * at.y()) + edge.z())
    }

    /// Whether samples right on an edge belong to the triangle that has the
    /// edge this way round, and not to the one that has it the other way.
    pub(super) fn owns(edge: Value<Float3>) -> Expr<bool> {
        let zero = 0.0f32.constant();
        let (x, y) = (edge.x(), edge.y());
        x.compare(CompareOp::Gt, zero) | (x.compare(CompareOp::Eq, zero) & y.compare(CompareOp::Lt, zero))
    }
}

/// How a triangle is stored. The first three rows have the factors of its three edges for x, for y
/// and without any, each with the z of a corner after them. The last one has the corners' w.
///
/// The edges are those opposite of the corners 0, 1 and 2, so that the side of an edge is the weight
/// of its corner.
pub(super) struct Shape;

impl Shape {
    pub(super) const ROWS: u32 = 4;
    /// The bit of the flags for triangles that go counter-clockwise. The lowest three say which
    /// edges own the samples right on them.
    const COUNTER_CLOCKWISE: u32 = 8;

    pub(super) fn store(
        shapes: View<Float4>,
        triangle: Expr<u32>,
        edges: [Value<Float3>; 3],
        z: [Expr<f32>; 3],
        w: [Expr<f32>; 3],
    ) {
        for (row, z) in (0u32..).zip(z) {
            let [first, second, third] = edges.map(|edge| edge.0[row as usize]);
            shapes.at(triangle * Self::ROWS + row).set(float4(first, second, third, z));
        }
        shapes.at(triangle * Self::ROWS + 3).set(float4(w[0], w[1], w[2], 0.0));
    }

    /// The first rows of a triangle.
    pub(super) fn load<const ROWS: usize>(shapes: View<Float4>, triangle: Expr<u32>) -> [Value<Float4>; ROWS] {
        std::array::from_fn(|row| shapes.at(triangle * Self::ROWS + row as u32).get())
    }

    /// The factors of an edge, from the first three rows.
    pub(super) fn edge(rows: &[Value<Float4>], edge: usize) -> Value<Float3> {
        Vector([0, 1, 2].map(|row| rows[row].0[edge]))
    }

    /// What there is to know about a triangle beside its shape, in one word.
    #[function]
    pub(super) fn flags(counter_clockwise: bool, bc: Float3, ca: Float3, ab: Float3) -> u32 {
        let owned = Edge::owns(bc).select::<u32>(1, 0)
            | Edge::owns(ca).select::<u32>(2, 0)
            | Edge::owns(ab).select::<u32>(4, 0);
        // Seen from the other side, the edges run the other way.
        counter_clockwise.select::<u32>((owned ^ 7) | Shape::COUNTER_CLOCKWISE, owned)
    }

    pub(super) fn is_counter_clockwise(flags: Expr<u32>) -> Expr<bool> {
        (flags & Self::COUNTER_CLOCKWISE).compare(CompareOp::Ne, 0)
    }

    /// Whether samples right on an edge belong to the triangle.
    pub(super) fn owns(flags: Expr<u32>, edge: usize) -> Expr<bool> {
        (flags & (1 << edge)).compare(CompareOp::Ne, 0)
    }
}
