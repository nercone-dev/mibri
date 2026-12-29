//! Setup: the kernel that prepares triangles.

use super::Pipeline;
use super::batch::{Batch, Source};
use super::edges::{Edge, Shape};
use super::masks::Masks;
use super::merge::MergedDraws;
use super::scratch::{Scratch, ScratchViews};
use super::shader::InlineShader;
use crate::invocation::Invocation;
use crate::ir::{Access, Builder, CompareOp, Scalar, Stage};
use crate::kernel::{
    Argument, Expr, Float2, Float3, Float4, Flow, Global, KernelType, Pointer, UInt4, Value, Variable, Vector, View,
    float2,
};
use crate::render::{Cull, Topology};
use mibri_macros::function;

impl Pipeline {
    /// The kernel for a batch of `count` triangles, with an invocation for each.
    pub(super) fn setup(&self, batch: Batch, count: u32, source: &Source, scratch: &Scratch) -> Invocation {
        let mut kernel = Invocation::new(Stage::Compute, "setup", concat!(module_path!(), "::setup"));
        kernel.constant(&(self.state.draw, self.state.samples, self.indexed, self.varyings, self.merged));
        kernel.data(&batch);
        scratch.bind(&mut kernel, &batch, count, self.varyings, Access::ReadWrite);
        if let Source::Single(Some(indices)) = source {
            kernel.memory_at::<u32>(&indices.memory, indices.offset, indices.count, Access::Read);
        }
        source.include(&mut kernel, &self.vertex);
        let pipeline = self.clone();
        kernel.body(move || pipeline.describe_setup());
        kernel
    }

    fn describe_setup(&self) {
        let batch = Batch::parameter();
        let scratch = ScratchViews::parameters(Access::ReadWrite);
        let indices = (self.indexed && !self.merged).then(|| View::<u32>::parameter(Access::Read));
        let draws = self.merged.then(MergedDraws::parameters);

        let id = Global::id().x();
        let draw = draws.map(|draws| draws.of(id));
        let (first, instance, triangles, first_vertex, scissor) = match &draw {
            Some(draw) => (id - draw.first, draw.instance, draw.triangles, draw.vertex, draw.scissor),
            None => (batch.first + id, batch.instance, batch.triangles, batch.vertex, batch.scissor),
        };
        let instance = instance + first / triangles;
        let number = first % triangles;
        let arguments = draw.as_ref().map(|draw| draw.vertex_arguments);

        let corners = Flow::array(Float4::splat(0.0).constant(), 3);
        Flow::for_each(Flow::range::<u32>(0, 3), |corner: Expr<u32>| {
            let place = self.place(number, corner);
            let vertex = match (indices, &draw) {
                (Some(indices), _) => indices.at(place).get(),
                // SAFETY: the draw says how many there are, the buffer is
                // among the resources, and a draw without any has no triangles.
                (None, Some(draw)) if self.indexed => unsafe {
                    let indices = <Pointer<u32> as KernelType>::from_leaves(&[draw.indices.id()]);
                    indices.view(draw.index_count).at(place).get()
                },
                _ => first_vertex + place,
            };
            let varyings = (scratch.varyings, (id * 3 + corner) * self.varyings);
            corners.at(corner).set(self.shade_vertex(batch, vertex, instance, arguments, varyings));
        });

        let [a, b, c] = [0u32, 1, 2].map(|i| corners.at(i).get());
        // The factors of edges multiply up to three of them, and only ratios matter.
        let scale = Edge::scale(a.w().abs().max(b.w().abs()).max(c.w().abs()));
        let (z, w) = ([a.z(), b.z(), c.z()], [a.w(), b.w(), c.w()]);
        let [a, b, c] = [a, b, c].map(|corner| corner * scale);
        let [bc, ca, ab] = [Edge::between(b, c), Edge::between(c, a), Edge::between(a, b)];
        Shape::store(scratch.shapes, id, [bc, ca, ab], z, w);

        let area = Self::area(a, b, c, bc, ca, ab);
        let counter_clockwise = area.compare(CompareOp::Lt, 0.0);
        let visible = Self::is_visible(self.state.draw.cull, area, a, b, c);
        Self::mark_tiles(self.state.samples, batch, scissor, scratch.masks, id, visible, a, b, c);
        scratch.flags.at(id).set(Shape::flags(counter_clockwise, bc, ca, ab));
    }

    /// The place of a triangle's corner among the vertices of its instance.
    fn place(&self, triangle: Expr<u32>, corner: Expr<u32>) -> Expr<u32> {
        match self.state.draw.topology {
            Topology::Triangles => triangle * 3 + corner,
            Topology::TriangleStrip => {
                // Every other triangle is turned around.
                let odd = (triangle & 1).compare(CompareOp::Eq, 1) & corner.compare(CompareOp::Ne, 0);
                triangle + odd.select::<u32>(3u32.constant() - corner, corner)
            }
        }
    }

    /// Runs the vertex shader, and gives the position. What it passes on is written to `varyings`,
    /// from the element with this number on.
    fn shade_vertex(
        &self,
        batch: Value<Batch>,
        vertex: Expr<u32>,
        instance: Expr<u32>,
        arguments: Option<Expr<u64>>,
        (varyings, first): (View<u32>, Expr<u32>),
    ) -> Value<Float4> {
        let numbers = [vertex, instance].map(|number| {
            let id = Builder::with(|b| b.local(Scalar::U32, None));
            InlineShader::store(id, number.id());
            id
        });
        let shader = InlineShader::vertex(&self.vertex, batch, arguments, numbers);
        let interface = shader.run();
        for (n, (id, varying)) in (0u32..).zip(&interface.varyings) {
            let value = InlineShader::load(*id, varying.scalar);
            let bits = Builder::with(|b| b.bitcast(value, Scalar::U32));
            varyings.at(first + n).set(Expr::<u32>::new(bits));
        }
        match interface.position {
            Some(position) => Vector(position.map(|id| Expr::new(InlineShader::load(id, Scalar::F32)))),
            None => {
                Builder::with(|b| b.error("the vertex shader gives no position"));
                Float4::splat(0.0).constant()
            }
        }
    }

    /// Something with the sign of the area on the target: negative for a triangle that goes
    /// counter-clockwise.
    #[function]
    fn area(a: Float4, b: Float4, c: Float4, bc: Float3, ca: Float3, ab: Float3) -> f32 {
        // Near the triangle numbers are small, and the area precise.
        let near = float2(a.x / a.w, a.y / a.w);
        let usable = a.w != 0.0 && near.x.abs() < 1.0e6 && near.y.abs() < 1.0e6;
        let near = usable.select::<Float2>(near, float2(0.0, 0.0));
        a.w * Edge::side(near, bc) + b.w * Edge::side(near, ca) + c.w * Edge::side(near, ab)
    }

    /// Whether anything of a triangle can be seen, wherever it lies.
    #[function]
    fn is_visible(#[constant] cull: Cull, area: f32, a: Float4, b: Float4, c: Float4) -> bool {
        let visible = area.abs() > 0.0 && area.abs() < f32::INFINITY && (a.w > 0.0 || b.w > 0.0 || c.w > 0.0);
        // What is covered is a sum of the corners, none of which counts negatively. So it is
        // beyond a plane if all of them are, whatever the signs of their w.
        let outside = (a.x > a.w && b.x > b.w && c.x > c.w)
            || (a.x < -a.w && b.x < -b.w && c.x < -c.w)
            || (a.y > a.w && b.y > b.w && c.y > c.w)
            || (a.y < -a.w && b.y < -b.w && c.y < -c.w)
            || (a.z > a.w && b.z > b.w && c.z > c.w)
            || (a.z < 0.0 && b.z < 0.0 && c.z < 0.0);
        let visible = visible && !outside;
        match cull {
            Cull::None => visible,
            Cull::Clockwise => visible & (area < 0.0),
            Cull::CounterClockwise => visible & !(area < 0.0),
        }
    }

    /// Marks a visible triangle in the masks of the tiles it may touch.
    #[function]
    fn mark_tiles(
        #[constant] samples: u32,
        batch: Batch,
        scissor: UInt4,
        masks: &mut [u32],
        triangle: u32,
        visible: bool,
        a: Float4,
        b: Float4,
        c: Float4,
    ) {
        let low_limit = scissor.xy.cast::<i32>();
        let high_limit = scissor.zw.cast::<i32>() - 1;
        let mut low = low_limit;
        let mut high = high_limit;
        if a.w > 0.0 && b.w > 0.0 && c.w > 0.0 {
            let p = Batch::pixels(batch, a);
            let q = Batch::pixels(batch, b);
            let r = Batch::pixels(batch, c);
            let (least, most) = (p.min(q).min(r), p.max(q).max(r));
            // With one sample only the centres of pixels count. A little more
            // is allowed for rounding.
            let inner = if samples == 1 { 0.49 } else { -0.01 };
            low = (least + inner).floor().cast::<i32>().max(low_limit);
            high = (most - inner).floor().cast::<i32>().min(high_limit);
        }
        if visible && low.x <= high.x && low.y <= high.y {
            let from = (low.cast::<u32>() / Batch::TILE) - batch.tiles.xy;
            let to = (high.cast::<u32>() / Batch::TILE) - batch.tiles.xy + 1;
            for x in from.x..to.x {
                Masks::mark(masks, batch, x, triangle);
            }
            for y in from.y..to.y {
                Masks::mark(masks, batch, batch.tiles.z + y, triangle);
            }
        }
    }
}
