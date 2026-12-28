//! The kernel that fills the pixels of a tile.

use super::{Batch, Members, Program, Rasterizer, Sample, Target, Value};
use crate::device::BackendKind;
use crate::ir::{Access, Builder, CompareOp};
use crate::kernel::{
    Expr, Float4, Flow, Group, KernelType, Local, Shader, Subgroup, UInt2, UInt4, Variable, Vector, View, float2, uint2,
};
use crate::render::Blend;
use crate::texture::{Texels, TextureFormat};

impl Program {
    /// The kernel that fills the pixels of a tile.
    pub(in crate::render::raster) fn fill(&self) {
        let batch = Shader::argument::<Batch>();
        let shapes = View::<Float4>::parameter(Access::Read);
        let lies = View::<u32>::parameter(Access::Read);
        let passed = View::<u32>::parameter(Access::Read);
        let masks = View::<u32>::parameter(Access::Read);
        let extent = Builder::with(|b| Rasterizer::narrows(b.target().backend));
        let extent = extent.then(|| View::<u32>::parameter(Access::Read));
        let formats: Vec<TextureFormat> = self.state.colors.iter().copied().chain(self.state.depth).collect();
        let targets: Vec<_> = formats.iter().map(|_| Shader::argument::<Target>()).collect();
        let members = self.together.then(Members::parameters);
        let samples = Rasterizer::samples(self.state.samples);

        // The bits of the number take turns for x and y, so that the lowest
        // two choose the pixel of a square of four.
        let local = Local::index();
        let bit = |from: u32, to: u32| ((local >> from) & 1) << to;
        let x = bit(0, 0) | bit(2, 1) | bit(4, 2);
        let y = bit(1, 0) | bit(3, 1) | bit(5, 2);
        let tile = Group::id();
        let tile = match extent {
            Some(extent) => uint2(tile.x() + extent.at(3).get(), tile.y() + extent.at(4).get()),
            None => uint2(tile.x(), tile.y()),
        };
        let x = (batch.tiles.x() + tile.x()) * Rasterizer::TILE + x;
        let y = (batch.tiles.y() + tile.y()) * Rasterizer::TILE + y;
        let less = |a: Expr<u32>, b: Expr<u32>| a.compare(CompareOp::Lt, b);
        let is_inside = |scissor: Value<UInt4>| {
            !less(x, scissor.x()) & !less(y, scissor.y()) & less(x, scissor.z()) & less(y, scissor.w())
        };
        let inside = is_inside(batch.scissor);
        let pixel = uint2(x, y);

        let size = batch.words + batch.summaries;
        let (column, row) = (tile.x() * size, (batch.tiles.z() + tile.y()) * size);
        let mask = |word: Expr<u32>| masks.at(column + word).get() & masks.at(row + word).get();
        // What the first subgroup found, how much it is, and the word of the
        // summary to go on with.
        let found = Group::shared::<u32>(Rasterizer::FOUND);
        let progress = Group::shared::<u32>(2);
        // Calls `body` for the triangles in a word of the summary, in order.
        let candidates = |summary: Expr<u32>, body: &dyn Fn(Expr<u32>)| {
            Self::each_bit(summary, mask(summary), |word| {
                Self::each_bit(word, mask(batch.summaries + word), |triangle| {
                    let edges = [0, 1, 2].map(|row| shapes.at(triangle * Rasterizer::ROWS + row).get());
                    let touches = Self::may_touch(batch, tile, edges, lies.at(triangle).get(), &samples);
                    Flow::if_then(touches, || body(triangle));
                });
            });
        };
        let find = |start: Expr<u32>| {
            let (count, next) = if Builder::with(|b| b.target().backend) == BackendKind::CPU {
                Self::find_alone(start, batch.summaries, found, &candidates)
            } else {
                Self::find_together(start, batch.summaries, found, &candidates)
            };
            progress.at(0).set(count);
            progress.at(1).set(next);
        };

        let index = |sample: usize| {
            let width =
                |target: &Value<Target>| Rasterizer::number(target.width, samples.len() as u32, x, y, sample as u32);
            targets.iter().map(width).collect::<Vec<_>>()
        };
        let places: Vec<_> = (0..samples.len()).map(index).collect();
        // What each target holds, sample by sample.
        let held: Vec<Vec<_>> = (0..formats.len())
            .map(|_| samples.iter().map(|_| Flow::variable(Float4::splat(0.0).constant())).collect())
            .collect();
        // Depth comes last. Without a test nobody asks for it.
        let test = self.state.draw.depth;
        let colors = self.state.colors.len();
        // A colour that replaces the old one has no use for it: only pixels that changed are
        // written. (With several samples some of them may stay.) A processor saves the time to
        // read them, but a GPU of AMD took longer without.
        let is_processor = Builder::with(|b| b.target().backend) == BackendKind::CPU;
        let keeps_nothing = is_processor && self.state.draw.blend == Blend::Replace && samples.len() == 1;
        let is_read = |target: usize| if target < colors { !keeps_nothing } else { test.is_some() };
        let written = if test.is_some_and(|test| test.write) { formats.len() } else { colors };
        let (next, is_held) = (Flow::variable(0u32.constant()), Flow::variable(false.constant()));
        let touched = Flow::variable(false.constant());
        Flow::while_loop(
            || less(next.get(), batch.summaries),
            || {
                Flow::if_then(Subgroup::id().compare(CompareOp::Eq, 0), || find(next.get()));
                Group::barrier();
                let count = progress.at(0).get();
                next.set(progress.at(1).get());
                Flow::if_then(count.compare(CompareOp::Ne, 0) & !is_held.get(), || {
                    is_held.set(true.constant());
                    Flow::if_then(inside, || {
                        for (target, held) in held.iter().enumerate().filter(|(target, _)| is_read(*target)) {
                            for (sample, held) in held.iter().enumerate() {
                                let place = places[sample][target];
                                held.set(Texels::decode_at(formats[target], targets[target].address, place));
                            }
                        }
                    });
                });
                Flow::for_each(Flow::range::<u32>(0, count), |i: Expr<u32>| {
                    let triangle = found.at(i).get();
                    let shape = [0, 1, 2, 3].map(|row| shapes.at(triangle * Rasterizer::ROWS + row).get());
                    let lie = lies.at(triangle).get();
                    let first = triangle * 3 * self.varyings;
                    let member = members.as_ref().map(|members| members.of(triangle));
                    let inside = member.as_ref().map_or(inside, |member| is_inside(member.scissor));
                    let arguments = member.map(|member| member.fragment_arguments);
                    let passes =
                        self.shade_pixel(batch, pixel, inside, shape, lie, passed, first, &samples, &held, arguments);
                    touched.set(touched.get() | passes);
                });
                // The others may still read what the first subgroup found.
                Flow::if_then(less(next.get(), batch.summaries), Group::barrier);
            },
        );
        Flow::if_then(touched.get(), || {
            for (target, held) in held.iter().enumerate().take(written) {
                for (sample, held) in held.iter().enumerate() {
                    let place = places[sample][target];
                    Texels::encode_at(formats[target], targets[target].address, place, held.get());
                }
            }
        });
    }

    /// Writes the triangles from a word of the summary on to `found`, until all
    /// words are done or there is no room for those of another word. Gives how
    /// many there are, and the word to go on with.
    ///
    /// All lanes do the same, which a processor does as fast as a single one.
    fn find_alone(
        start: Expr<u32>,
        summaries: Expr<u32>,
        found: View<u32>,
        candidates: &dyn Fn(Expr<u32>, &dyn Fn(Expr<u32>)),
    ) -> (Expr<u32>, Expr<u32>) {
        let (count, next) = (Flow::variable(0u32.constant()), Flow::variable(start));
        let has_room = || {
            let room = count.get().compare(CompareOp::Le, Rasterizer::FOUND - Rasterizer::SUMMARY);
            next.get().compare(CompareOp::Lt, summaries) & room
        };
        Flow::while_loop(has_room, || {
            let summary = next.get();
            candidates(summary, &|triangle| {
                found.at(count.get()).set(triangle);
                count.set(count.get() + 1);
            });
            next.set(summary + 1);
        });
        (count.get(), next.get())
    }

    /// The same as [`find_alone`](Self::find_alone), with a word of the summary
    /// for each lane: a GPU waits long for each, but gets many at a time. The
    /// lanes count first, to know where each has to write. Most find a few at
    /// most, which they remember; the others look again.
    fn find_together(
        start: Expr<u32>,
        summaries: Expr<u32>,
        found: View<u32>,
        candidates: &dyn Fn(Expr<u32>, &dyn Fn(Expr<u32>)),
    ) -> (Expr<u32>, Expr<u32>) {
        let summary = start + Subgroup::lane();
        let exists = summary.compare(CompareOp::Lt, summaries);
        let own = Flow::variable(0u32.constant());
        let remembered = [0u32, 1, 2, 3].map(|_| Flow::variable(0u32.constant()));
        Flow::if_then(exists, || {
            candidates(summary, &|triangle| {
                for (number, place) in (0u32..).zip(&remembered) {
                    let is_here = own.get().compare(CompareOp::Eq, number);
                    place.set(is_here.select::<u32>(triangle, place.get()));
                }
                own.set(own.get() + 1);
            });
        });
        let own = own.get();
        let first = Subgroup::exclusive_add(own);
        // The lanes with room are the first ones. That of the first has.
        let has_room = exists & (first + own).compare(CompareOp::Le, Rasterizer::FOUND);
        for (number, triangle) in (0u32..).zip(&remembered) {
            Flow::if_then(has_room & own.compare(CompareOp::Gt, number), || {
                found.at(first + number).set(triangle.get());
            });
        }
        let place = Flow::variable(first);
        Flow::if_then(has_room & own.compare(CompareOp::Gt, remembered.len() as u32), || {
            candidates(summary, &|triangle| {
                found.at(place.get()).set(triangle);
                place.set(place.get() + 1);
            });
        });
        let one = has_room.select::<u32>(1, 0);
        (Subgroup::add(own * one), start + Subgroup::add(one))
    }

    /// Whether a triangle may cover a sample of a tile: `false` only if all of
    /// them are on the other side of an edge.
    ///
    /// This takes the side of the sample place that is farthest on the
    /// triangle's own side, in the way [`shade_pixel`](Self::shade_pixel) does
    /// for each sample. Rounding never changes the order of two numbers, so no
    /// sample can have more than what comes out here, and nothing is lost.
    fn may_touch(
        batch: Value<Batch>,
        tile: Value<UInt2>,
        edges: [Value<Float4>; 3],
        lie: Expr<u32>,
        samples: &[Sample],
    ) -> Expr<bool> {
        let range = |of: fn(&Sample) -> f32| {
            let least = samples.iter().map(of).fold(f32::INFINITY, f32::min);
            let most = samples.iter().map(of).fold(f32::NEG_INFINITY, f32::max);
            (least, most + (Rasterizer::TILE - 1) as f32)
        };
        let ((left, right), (top, bottom)) = (range(|s| s.0), range(|s| s.1));
        let x = ((batch.tiles.x() + tile.x()) * Rasterizer::TILE).cast::<f32>();
        let y = ((batch.tiles.y() + tile.y()) * Rasterizer::TILE).cast::<f32>();
        let least = Self::clip(batch, x + left, y + bottom);
        let most = Self::clip(batch, x + right, y + top);
        let turned = (lie & Rasterizer::COUNTER_CLOCKWISE).compare(CompareOp::Ne, 0);
        let zero = 0.0f32.constant();
        (0..3).fold(true.constant(), |touches, edge| {
            let factors = Vector([0, 1, 2].map(|row| edges[row].0[edge]));
            let far = |axis: usize| {
                let grows = factors.0[axis].compare(CompareOp::Gt, zero);
                grows.compare(CompareOp::Ne, turned).select::<f32>(most.0[axis], least.0[axis])
            };
            let side = Rasterizer::side(float2(far(0), far(1)), factors);
            touches & !turned.select::<f32>(-side, side).compare(CompareOp::Lt, zero)
        })
    }

    /// Calls `body` with the number of every bit that is set in the word with
    /// this index, in order.
    fn each_bit(index: Expr<u32>, word: Expr<u32>, body: impl FnOnce(Expr<u32>)) {
        let left = Flow::variable(word);
        Flow::while_loop(
            || left.get().compare(CompareOp::Ne, 0),
            || {
                let bits = left.get();
                left.set(bits & (bits - 1));
                body(index * 32 + bits.trailing_zeros());
            },
        );
    }
}
