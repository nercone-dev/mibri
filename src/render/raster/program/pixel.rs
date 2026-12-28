//! What a triangle does to a pixel.

use super::{Batch, Program, Rasterizer, Sample, Value};
use crate::ir::{Builder, CompareOp, Interface, LocalID, Scalar, Statement};
use crate::kernel::{
    Expr, Float2, Float4, Flow, FragmentContext, KernelType, Subgroup, UInt2, Variable, Vector, View, float2, float4,
};
use crate::render::{Blend, BlendFactor, DepthCompare};
use crate::texture::{Texels, TextureFormat};

/// A triangle as a pixel sees it.
struct Triangle {
    batch: Value<Batch>,
    /// Where the pixel begins.
    corner: Value<Float2>,
    /// The factors of the edges.
    shape: [Value<Float4>; 4],
    /// Bits that say how the triangle lies.
    lie: Expr<u32>,
    turned: Expr<bool>,
    zero: Expr<f32>,
    /// The w of the corners.
    w: [Expr<f32>; 3],
    /// The depth of a corner, and what the others have beyond it.
    base: Expr<f32>,
    rest: [Expr<f32>; 3],
}

impl Triangle {
    fn new(batch: Value<Batch>, pixel: Value<UInt2>, shape: [Value<Float4>; 4], lie: Expr<u32>) -> Self {
        let zero = 0.0f32.constant();
        let turned = (lie & Rasterizer::COUNTER_CLOCKWISE).compare(CompareOp::Ne, 0);
        let corner = float2(pixel.x().cast::<f32>(), pixel.y().cast::<f32>());
        let z = [shape[0].w(), shape[1].w(), shape[2].w()];
        let w = [shape[3].x(), shape[3].y(), shape[3].z()];
        // Measured from one corner, so that a triangle of one depth has just
        // this depth everywhere: other triangles are compared with it.
        let base = w[0].compare(CompareOp::Gt, zero).select::<f32>(z[0] / w[0], zero);
        let rest = [0, 1, 2].map(|i: usize| w[i].mul_add(-base, z[i]));
        Self { batch, corner, shape, lie, turned, zero, w, base, rest }
    }

    fn sum(weights: [Expr<f32>; 3], values: [Expr<f32>; 3]) -> Expr<f32> {
        weights[0] * values[0] + weights[1] * values[1] + weights[2] * values[2]
    }

    /// The weights of the corners at a place in the pixel, times w.
    fn weigh(&self, (x, y): Sample) -> [Expr<f32>; 3] {
        let at = Program::clip(self.batch, self.corner.x() + x, self.corner.y() + y);
        [0, 1, 2].map(|edge| {
            let factors = Vector([0, 1, 2].map(|row| self.shape[row].0[edge]));
            let side = Rasterizer::side(at, factors);
            self.turned.select::<f32>(-side, side)
        })
    }

    fn depth(&self, weights: [Expr<f32>; 3]) -> Expr<f32> {
        self.base + Self::sum(weights, self.rest) / Self::sum(weights, self.w)
    }

    /// Whether a place with these weights belongs to the triangle, if it is `inside` of the
    /// pixels that may change.
    fn covers(&self, inside: Expr<bool>, weights: [Expr<f32>; 3]) -> Expr<bool> {
        let zero = self.zero;
        let is_own = |edge: u32| (self.lie & edge).compare(CompareOp::Ne, 0);
        weights.into_iter().zip([1, 2, 4]).fold(inside, |hit, (weight, edge)| {
            hit & (weight.compare(CompareOp::Gt, zero) | (weight.compare(CompareOp::Eq, zero) & is_own(edge)))
        })
    }
}

impl Program {
    /// Draws a triangle to a pixel, and tells whether that changed it. `inside` says whether the
    /// pixel may change, `passed` holds what the corners pass on, for this triangle from `first`
    /// on, and `held` what the targets hold.
    pub(super) fn shade_pixel(
        &self,
        batch: Value<Batch>,
        pixel: Value<UInt2>,
        inside: Expr<bool>,
        shape: [Value<Float4>; 4],
        lie: Expr<u32>,
        passed: View<u32>,
        first: Expr<u32>,
        samples: &[Sample],
        held: &[Vec<<Float4 as KernelType>::Place>],
        arguments: Option<Expr<u64>>,
    ) -> Expr<bool> {
        let triangle = &Triangle::new(batch, pixel, shape, lie);
        let zero = triangle.zero;
        let fragment = &self.fragment;
        let (block, interface) = Self::inline(|| FragmentContext::with(|| Self::describe(fragment, batch, arguments)));
        let test = self.state.draw.depth;
        let depths = self.state.depth.map(|_| &held[held.len() - 1]);
        let test_depth = |new: Expr<f32>, sample: usize| match (test, depths) {
            (Some(test), Some(depths)) => Self::test_depth(test.compare, new, depths[sample].get().x()),
            _ => true.constant(),
        };
        let weights: Vec<_> = samples.iter().map(|sample| triangle.weigh(*sample)).collect();
        let hits: Vec<_> = weights.iter().map(|weights| triangle.covers(inside, *weights)).collect();
        let changed = Flow::variable(false.constant());
        let any = hits.iter().fold(false.constant(), |any, hit| any | *hit);
        // Most triangles of a tile miss most of its pixels, and those behind
        // others need no colour.
        Flow::if_then(Subgroup::any(any), || {
            let mut center = None;
            let mut covered = Vec::new();
            for (index, (weights, hit)) in weights.into_iter().zip(hits).enumerate() {
                let mut hit = hit;
                let depth = triangle.depth(weights);
                hit = hit & depth.compare(CompareOp::Ge, zero) & depth.compare(CompareOp::Le, 1.0f32.constant());
                if interface.depth.is_none() {
                    hit = hit & test_depth(depth, index);
                }
                if samples.len() == 1 {
                    center = Some(weights);
                }
                covered.push((hit, depth));
            }
            let any = covered.iter().fold(false.constant(), |any, (hit, _)| any | *hit);
            Flow::if_then(Subgroup::any(any), || {
                let weights = center.unwrap_or_else(|| triangle.weigh((0.5, 0.5)));
                let weights = Self::settle(any, weights);
                let whole = weights[0] + weights[1] + weights[2];
                self.give_inputs(&interface, triangle, weights, whole, passed, first);
                let gone = Flow::variable(false.constant());
                Self::push(Self::without_discard(block, gone));
                let colors: Vec<Value<Float4>> = interface
                    .colors
                    .iter()
                    .map(|color| Vector(color.map(|id| Expr::new(Self::load(id, Scalar::F32)))))
                    .collect();
                let given = interface.depth.map(|id| {
                    let depth = Expr::<f32>::new(Self::load(id, Scalar::F32));
                    depth.max(0.0).min(1.0)
                });
                for (sample, (hit, depth)) in covered.into_iter().enumerate() {
                    let mut passes = hit & !gone.get();
                    if let (Some(given), Some(id)) = (given, interface.depth) {
                        // What is no number is no depth.
                        let depth = Expr::<f32>::new(Self::load(id, Scalar::F32));
                        passes = passes & (depth.compare(CompareOp::Ge, zero) | depth.compare(CompareOp::Lt, zero));
                        passes = passes & test_depth(given, sample);
                    }
                    for ((color, held), format) in colors.iter().zip(held).zip(&self.state.colors) {
                        let old = held[sample].get();
                        let new = self.mix(*format, *color, old);
                        held[sample].set(passes.select::<Float4>(new, old));
                    }
                    if let (Some(depths), true) = (depths, test.is_some_and(|test| test.write)) {
                        let old = depths[sample].get();
                        let new = given.unwrap_or(depth);
                        depths[sample].set(passes.select::<Float4>(float4(new, 0.0, 0.0, 1.0), old));
                    }
                    changed.set(changed.get() | passes);
                }
            });
        });
        changed.get()
    }

    /// The weights that a shader runs with. `any` says whether the triangle is in the pixel.
    fn settle(any: Expr<bool>, weights: [Expr<f32>; 3]) -> [Expr<f32>; 3] {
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

    /// Writes the variables that a fragment shader reads. `whole` is the sum of the weights.
    fn give_inputs(
        &self,
        interface: &Interface,
        triangle: &Triangle,
        weights: [Expr<f32>; 3],
        whole: Expr<f32>,
        passed: View<u32>,
        first: Expr<u32>,
    ) {
        for (n, (id, varying)) in (0u32..).zip(&interface.varyings) {
            let value = |corner: u32| passed.at(first + corner * self.varyings + n).get();
            if varying.scalar.is_float() {
                // What is the same at all corners stays the same.
                let [a, b, c] = [0, 1, 2].map(|corner| value(corner).bitcast::<f32>());
                let change = weights[1] * (b - a) + weights[2] * (c - a);
                Self::store(*id, (a + change / whole).id());
            } else {
                let value = value(0).id();
                Self::store(*id, Builder::with(|b| b.bitcast(value, varying.scalar)));
            }
        }
        if let Some(place) = interface.fragment_position {
            let divisor = whole / Triangle::sum(weights, triangle.w);
            let position = [triangle.corner.x() + 0.5, triangle.corner.y() + 0.5, triangle.depth(weights), divisor];
            place.into_iter().zip(position).for_each(|(id, value)| Self::store(id, value.id()));
        }
        if let Some(id) = interface.front_facing {
            Self::store(id, triangle.turned.id());
        }
        if let Some(id) = interface.depth {
            Self::store(id, triangle.depth(weights).id());
        }
    }

    fn test_depth(compare: DepthCompare, new: Expr<f32>, old: Expr<f32>) -> Expr<bool> {
        let op = match compare {
            DepthCompare::Always => return true.constant(),
            DepthCompare::Less => CompareOp::Lt,
            DepthCompare::LessOrEqual => CompareOp::Le,
            DepthCompare::Equal => CompareOp::Eq,
            DepthCompare::GreaterOrEqual => CompareOp::Ge,
            DepthCompare::Greater => CompareOp::Gt,
        };
        new.compare(op, old)
    }

    /// What a target of this format holds after a colour was drawn to it.
    fn mix(&self, format: TextureFormat, color: Value<Float4>, old: Value<Float4>) -> Value<Float4> {
        let limited = |color: Value<Float4>| if format.is_unorm() { color.clamp(0.0, 1.0) } else { color };
        let blend = self.state.draw.blend;
        let new = limited(Self::blend(blend, limited(color), old));
        // The next triangle meets what a target can hold.
        if blend == Blend::Replace { new } else { Texels::round(format, new) }
    }

    fn blend(blend: Blend, new: Value<Float4>, old: Value<Float4>) -> Value<Float4> {
        let Some((source, target)) = blend.factors() else { return new };
        let one = 1.0f32.constant();
        let scaled = |color: Value<Float4>, factor: BlendFactor| match factor {
            BlendFactor::Zero => None,
            BlendFactor::One => Some(color),
            BlendFactor::SourceColor => Some(color * new),
            BlendFactor::OneMinusSourceColor => Some(color * (Float4::splat(1.0).constant() - new)),
            BlendFactor::SourceAlpha => Some(color * new.w()),
            BlendFactor::OneMinusSourceAlpha => Some(color * (one - new.w())),
            BlendFactor::TargetColor => Some(color * old),
            BlendFactor::OneMinusTargetColor => Some(color * (Float4::splat(1.0).constant() - old)),
            BlendFactor::TargetAlpha => Some(color * old.w()),
            BlendFactor::OneMinusTargetAlpha => Some(color * (one - old.w())),
        };
        match (scaled(new, source), scaled(old, target)) {
            (Some(new), Some(old)) => new + old,
            (Some(color), None) | (None, Some(color)) => color,
            (None, None) => Float4::splat(0.0).constant(),
        }
    }

    /// Makes `Discard` set a variable.
    fn without_discard(block: Vec<Statement>, gone: <bool as KernelType>::Place) -> Vec<Statement> {
        let crate::kernel::PlaceRoot::Local { first, .. } = gone.base().root else { return block };
        let yes = Builder::with(|b| b.constant(crate::ir::Constant::bool(true)));
        fn replace(block: Vec<Statement>, id: LocalID, value: crate::ir::ValueID) -> Vec<Statement> {
            let map = |statement| match statement {
                Statement::Discard => Statement::StoreLocal { id, index: None, value },
                Statement::If { condition, then, otherwise } => Statement::If {
                    condition,
                    then: replace(then, id, value),
                    otherwise: replace(otherwise, id, value),
                },
                Statement::For { index, start, end, body } => {
                    Statement::For { index, start, end, body: replace(body, id, value) }
                }
                Statement::While { head, condition, body } => {
                    Statement::While { head: replace(head, id, value), condition, body: replace(body, id, value) }
                }
                other => other,
            };
            block.into_iter().map(map).collect()
        }
        replace(block, first, yes)
    }
}
