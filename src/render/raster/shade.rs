//! Shade: what a triangle does to a pixel.

use super::Pipeline;
use super::batch::Batch;
use super::edges::{Edge, Shape};
use super::fill::{HeldTarget, SamplePlace};
use super::shader::InlineShader;
use crate::ir::{Builder, CompareOp, Interface, Scalar};
use crate::kernel::{
    Expr, Float2, Float4, Flow, KernelType, Subgroup, UInt2, Value, Variable, Vector, View, float2, float4,
};

impl Pipeline {
    /// Draws a triangle to a pixel, and tells whether that changed it. `inside` says whether the
    /// pixel may change, and `arguments` where those of the fragment shader are, if they are not
    /// among those of the kernel.
    pub(super) fn shade(
        &self,
        triangle: &Triangle,
        inside: Expr<bool>,
        arguments: Option<Expr<u64>>,
        samples: &[SamplePlace],
        held: &[HeldTarget],
    ) -> Expr<bool> {
        let shader = InlineShader::fragment(&self.fragment, triangle.batch, arguments);
        let weights: Vec<_> = samples.iter().map(|sample| triangle.weigh(*sample)).collect();
        let hits: Vec<_> = weights.iter().map(|weights| triangle.covers(inside, *weights)).collect();
        let changed = Flow::variable(false.constant());
        let any = hits.iter().fold(false.constant(), |any, hit| any | *hit);
        // Most triangles of a tile miss most of its pixels, and those behind
        // others need no colour.
        Flow::if_then(Subgroup::any(any), || {
            let mut covered = Vec::new();
            for (sample, (weights, hit)) in weights.iter().zip(hits).enumerate() {
                let mut hit = hit & triangle.is_between_planes(*weights);
                // (On a plane rounding may lead beyond it.)
                let depth = triangle.depth(*weights).max(0.0).min(1.0);
                if shader.interface.depth.is_none() {
                    hit = hit & self.passes_depth(depth, sample, held);
                }
                covered.push((hit, depth));
            }
            let any = covered.iter().fold(false.constant(), |any, (hit, _)| any | *hit);
            Flow::if_then(Subgroup::any(any), || {
                let center = if let [center] = weights[..] { center } else { triangle.weigh((0.5, 0.5)) };
                self.give_inputs(&shader.interface, triangle, any, Self::bounded(any, center));
                let discarded = Flow::variable(false.constant());
                let results = shader.discard_into(discarded).run();
                self.write_samples(&results, covered, discarded, held, |sample| {
                    changed.set(changed.get() | sample);
                });
            });
        });
        changed.get()
    }

    /// Writes what the fragment shader gave to the samples that are hit. `covered` has whether that
    /// is so and the depth, for each. `note` gets whether a sample changed.
    fn write_samples(
        &self,
        results: &Interface,
        covered: Vec<(Expr<bool>, Expr<f32>)>,
        discarded: <bool as KernelType>::Place,
        held: &[HeldTarget],
        note: impl Fn(Expr<bool>),
    ) {
        let load = |id| Expr::<f32>::new(InlineShader::load(id, Scalar::F32));
        let colors: Vec<Value<Float4>> = results.colors.iter().map(|color| Vector(color.map(load))).collect();
        let given = results.depth.map(|id| load(id).max(0.0).min(1.0));
        let (color_targets, depth_target) = held.split_at(self.state.colors.len());
        for (sample, (hit, depth)) in covered.into_iter().enumerate() {
            let mut passes = hit & !discarded.get();
            if let (Some(given), Some(id)) = (given, results.depth) {
                // What is no number is no depth.
                let (depth, zero) = (load(id), 0.0f32.constant());
                passes = passes & (depth.compare(CompareOp::Ge, zero) | depth.compare(CompareOp::Lt, zero));
                passes = passes & self.passes_depth(given, sample, held);
            }
            for (color, target) in colors.iter().zip(color_targets) {
                let old = target.get(sample);
                target.replace(sample, passes, self.state.draw.blend.mix(target.format, *color, old), old);
            }
            if let ([target], true) = (depth_target, self.state.draw.depth.is_some_and(|test| test.write)) {
                let old = target.get(sample);
                target.replace(sample, passes, float4(given.unwrap_or(depth), 0.0, 0.0, 1.0), old);
            }
            note(passes);
        }
    }

    /// Whether a depth passes the test of the draw, if there is one.
    fn passes_depth(&self, new: Expr<f32>, sample: usize, held: &[HeldTarget]) -> Expr<bool> {
        match (self.state.draw.depth, &held[self.state.colors.len()..]) {
            (Some(test), [target]) => test.compare.passes(new, target.get(sample).x()),
            _ => true.constant(),
        }
    }

    /// The weights that a shader runs with. `any` says whether the triangle is in the pixel.
    fn bounded(any: Expr<bool>, weights: [Expr<f32>; 3]) -> [Expr<f32>; 3] {
        // A square of four pixels that the triangle misses runs only because others
        // in the subgroup do. Beyond the triangle values grow without a limit, so
        // that a loop which counts up to one might never end: it gets those of a
        // corner. In a square that is hit, pixels beside the triangle need theirs for
        // derivatives, as everywhere.
        let lane = Subgroup::lane();
        let own = any.select::<u32>(1u32.constant(), 0u32.constant());
        let pair = own | Subgroup::shuffle(own, lane ^ 1);
        let square = (pair | Subgroup::shuffle(pair, lane ^ 2)).compare(CompareOp::Ne, 0);
        let corner_only = [1.0f32, 0.0, 0.0];
        [0, 1, 2].map(|i: usize| square.select::<f32>(weights[i], corner_only[i]))
    }

    /// Writes the variables that a fragment shader reads, for a place with these weights. `any` says
    /// whether the triangle is in the pixel.
    fn give_inputs(&self, interface: &Interface, triangle: &Triangle, any: Expr<bool>, weights: [Expr<f32>; 3]) {
        let whole = weights[0] + weights[1] + weights[2];
        for (n, (id, varying)) in (0u32..).zip(&interface.varyings) {
            let (varyings, first) = triangle.varyings;
            let value = |corner: u32| varyings.at(first + corner * self.varyings + n).get();
            if varying.scalar.is_float() {
                // What is the same at all corners stays the same.
                let [a, b, c] = [0, 1, 2].map(|corner| value(corner).bitcast::<f32>());
                let change = weights[1] * (b - a) + weights[2] * (c - a);
                InlineShader::store(*id, (a + change / whole).id());
            } else {
                let value = value(0).id();
                InlineShader::store(*id, Builder::with(|b| b.bitcast(value, varying.scalar)));
            }
        }
        if let Some(place) = interface.fragment_position {
            let divisor = whole / Triangle::sum(weights, triangle.w);
            // (Pixels beside the triangle keep what lies beyond the planes, for derivatives.)
            let depth = triangle.depth(weights);
            let depth = any.select::<f32>(depth.max(0.0).min(1.0), depth);
            let position = [triangle.pixel.x() + 0.5, triangle.pixel.y() + 0.5, depth, divisor];
            place.into_iter().zip(position).for_each(|(id, value)| InlineShader::store(id, value.id()));
        }
        if let Some(id) = interface.front_facing {
            InlineShader::store(id, triangle.counter_clockwise.id());
        }
        if let Some(id) = interface.depth {
            InlineShader::store(id, triangle.depth(weights).id());
        }
    }
}

/// A triangle as a pixel sees it. The weights of a place are the sides of the three edges: they say
/// whether the triangle covers it, and how much each corner counts there.
pub(super) struct Triangle {
    batch: Value<Batch>,
    /// Where the pixel begins.
    pixel: Value<Float2>,
    /// See [`Shape`].
    rows: [Value<Float4>; 4],
    flags: Expr<u32>,
    counter_clockwise: Expr<bool>,
    /// What the corners pass on, and the element it starts with.
    varyings: (View<u32>, Expr<u32>),
    zero: Expr<f32>,
    /// The w of the corners.
    w: [Expr<f32>; 3],
    /// The depth of a corner, and what the others have beyond it.
    base: Expr<f32>,
    rest: [Expr<f32>; 3],
}

impl Triangle {
    pub(super) fn new(
        batch: Value<Batch>,
        pixel: Value<UInt2>,
        rows: [Value<Float4>; 4],
        flags: Expr<u32>,
        varyings: (View<u32>, Expr<u32>),
    ) -> Self {
        let zero = 0.0f32.constant();
        let counter_clockwise = Shape::is_counter_clockwise(flags);
        let pixel = float2(pixel.x().cast::<f32>(), pixel.y().cast::<f32>());
        let z = [rows[0].w(), rows[1].w(), rows[2].w()];
        let w = [rows[3].x(), rows[3].y(), rows[3].z()];
        // Measured from one corner, so that a triangle of one depth has just
        // this depth everywhere: other triangles are compared with it. (Any number would do. That
        // of a corner just before the eye can be huge, and take all digits from the depths.)
        let base = w[0].compare(CompareOp::Gt, zero).select::<f32>((z[0] / w[0]).max(0.0).min(1.0), zero);
        let rest = [0, 1, 2].map(|i: usize| w[i].mul_add(-base, z[i]));
        Self { batch, pixel, rows, flags, counter_clockwise, varyings, zero, w, base, rest }
    }

    fn sum(weights: [Expr<f32>; 3], values: [Expr<f32>; 3]) -> Expr<f32> {
        weights[0] * values[0] + weights[1] * values[1] + weights[2] * values[2]
    }

    /// The weights of the corners at a place in the pixel, times w.
    pub(super) fn weigh(&self, (x, y): SamplePlace) -> [Expr<f32>; 3] {
        let at = Batch::clip(self.batch, self.pixel.x() + x, self.pixel.y() + y);
        [0, 1, 2].map(|edge| {
            let side = Edge::side(at, Shape::edge(&self.rows, edge));
            self.counter_clockwise.select::<f32>(-side, side)
        })
    }

    fn depth(&self, weights: [Expr<f32>; 3]) -> Expr<f32> {
        self.base + Self::sum(weights, self.rest) / Self::sum(weights, self.w)
    }

    /// Whether the depth at a place with these weights is from 0 to 1. This is asked before the
    /// division: what lies on a plane is not beyond it, however the quotient is rounded.
    fn is_between_planes(&self, weights: [Expr<f32>; 3]) -> Expr<bool> {
        // (Both sums are rounded alike, so one of smaller numbers is never the larger one.)
        let z = Self::sum(weights, [0, 1, 2].map(|i: usize| self.rows[i].w()));
        z.compare(CompareOp::Ge, self.zero) & z.compare(CompareOp::Le, Self::sum(weights, self.w))
    }

    /// Whether a place with these weights belongs to the triangle, if it is `inside` of the
    /// pixels that may change.
    fn covers(&self, inside: Expr<bool>, weights: [Expr<f32>; 3]) -> Expr<bool> {
        weights.into_iter().enumerate().fold(inside, |hit, (edge, weight)| {
            let is_within = weight.compare(CompareOp::Gt, self.zero);
            let is_on_edge = weight.compare(CompareOp::Eq, self.zero);
            hit & (is_within | (is_on_edge & Shape::owns(self.flags, edge)))
        })
    }
}
