//! Search: which triangles of a batch a tile has.
//!
//! One subgroup of the tile's workgroup does it, for as many triangles at a time as there is room
//! for in shared memory. The others wait.

use super::batch::Batch;
use super::edges::{Edge, Shape};
use super::fill::SamplePlace;
use super::masks::Masks;
use super::scratch::ScratchViews;
use crate::device::BackendKind;
use crate::ir::{Builder, CompareOp};
use crate::kernel::{Expr, Flow, Group, KernelType, Subgroup, UInt2, Value, Variable, View, float2};

/// Finds the triangles of a tile.
pub(super) struct Search<'a> {
    batch: Value<Batch>,
    /// The tile, counted from the first of the batch.
    tile: Value<UInt2>,
    scratch: ScratchViews,
    samples: &'a [SamplePlace],
    /// Where the masks of the tile's column and row start.
    column: Expr<u32>,
    row: Expr<u32>,
    /// The triangles found last.
    found: View<u32>,
    /// How many these are, and the word of the summary to go on with.
    progress: View<u32>,
}

impl<'a> Search<'a> {
    /// Triangles that are found at a time, at most.
    const FOUND: u32 = 2 * Masks::SUMMARY;

    pub(super) fn new(
        batch: Value<Batch>,
        tile: Value<UInt2>,
        scratch: ScratchViews,
        samples: &'a [SamplePlace],
    ) -> Self {
        let size = batch.words + batch.summaries;
        let (column, row) = (tile.x() * size, (batch.tiles.z() + tile.y()) * size);
        let (found, progress) = (Group::shared(Self::FOUND), Group::shared(2));
        Self { batch, tile, scratch, samples, column, row, found, progress }
    }

    /// Finds triangles from the word `next` of the summary on, and sets it to the word to go on with.
    /// Gives how many there are. A barrier.
    pub(super) fn advance(&self, next: <u32 as KernelType>::Place) -> Expr<u32> {
        Flow::if_then(Subgroup::id().compare(CompareOp::Eq, 0), || {
            let start = next.get();
            let (count, end) = if Builder::with(|b| b.target().backend) == BackendKind::CPU {
                self.find_alone(start)
            } else {
                self.find_together(start)
            };
            self.progress.at(0).set(count);
            self.progress.at(1).set(end);
        });
        Group::barrier();
        let count = self.progress.at(0).get();
        next.set(self.progress.at(1).get());
        count
    }

    /// One of the triangles that [`advance`](Self::advance) found.
    pub(super) fn triangle(&self, i: Expr<u32>) -> Expr<u32> {
        self.found.at(i).get()
    }

    /// Writes the triangles from a word of the summary on to `found`, until all
    /// words are done or there is no room for those of another word. Gives how
    /// many there are, and the word to go on with.
    ///
    /// All lanes do the same, which a processor does as fast as a single one.
    fn find_alone(&self, start: Expr<u32>) -> (Expr<u32>, Expr<u32>) {
        let (count, next) = (Flow::variable(0u32.constant()), Flow::variable(start));
        let has_room = || {
            let room = count.get().compare(CompareOp::Le, Self::FOUND - Masks::SUMMARY);
            next.get().compare(CompareOp::Lt, self.batch.summaries) & room
        };
        Flow::while_loop(has_room, || {
            let summary = next.get();
            self.each_candidate(summary, |triangle| {
                self.found.at(count.get()).set(triangle);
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
    fn find_together(&self, start: Expr<u32>) -> (Expr<u32>, Expr<u32>) {
        let summary = start + Subgroup::lane();
        let exists = summary.compare(CompareOp::Lt, self.batch.summaries);
        let own = Flow::variable(0u32.constant());
        let remembered = [0u32, 1, 2, 3].map(|_| Flow::variable(0u32.constant()));
        Flow::if_then(exists, || {
            self.each_candidate(summary, |triangle| {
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
        let has_room = exists & (first + own).compare(CompareOp::Le, Self::FOUND);
        for (number, triangle) in (0u32..).zip(&remembered) {
            Flow::if_then(has_room & own.compare(CompareOp::Gt, number), || {
                self.found.at(first + number).set(triangle.get());
            });
        }
        let place = Flow::variable(first);
        Flow::if_then(has_room & own.compare(CompareOp::Gt, remembered.len() as u32), || {
            self.each_candidate(summary, |triangle| {
                self.found.at(place.get()).set(triangle);
                place.set(place.get() + 1);
            });
        });
        let one = has_room.select::<u32>(1, 0);
        (Subgroup::add(own * one), start + Subgroup::add(one))
    }

    /// Calls `body` for the tile's triangles in a word of the summary, in order.
    fn each_candidate(&self, summary: Expr<u32>, body: impl Fn(Expr<u32>)) {
        let masks = self.scratch.masks;
        let mask = |word: Expr<u32>| masks.at(self.column + word).get() & masks.at(self.row + word).get();
        Self::each_bit(summary, mask(summary), |word| {
            Self::each_bit(word, mask(self.batch.summaries + word), |triangle| {
                Flow::if_then(self.may_touch(triangle), || body(triangle));
            });
        });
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

    /// Whether a triangle may cover a sample of the tile: `false` only if all of
    /// them are on the other side of an edge.
    ///
    /// This takes the side of the sample place that is farthest on the
    /// triangle's own side, in the way [`Triangle::weigh`](super::shade::Triangle::weigh) does
    /// for each sample. Rounding never changes the order of two numbers, so no
    /// sample can have more than what comes out here, and nothing is lost.
    fn may_touch(&self, triangle: Expr<u32>) -> Expr<bool> {
        let edges: [_; 3] = Shape::load(self.scratch.shapes, triangle);
        let flags = self.scratch.flags.at(triangle).get();
        let range = |of: fn(&SamplePlace) -> f32| {
            let least = self.samples.iter().map(of).fold(f32::INFINITY, f32::min);
            let most = self.samples.iter().map(of).fold(f32::NEG_INFINITY, f32::max);
            (least, most + (Batch::TILE - 1) as f32)
        };
        let ((left, right), (top, bottom)) = (range(|s| s.0), range(|s| s.1));
        let x = ((self.batch.tiles.x() + self.tile.x()) * Batch::TILE).cast::<f32>();
        let y = ((self.batch.tiles.y() + self.tile.y()) * Batch::TILE).cast::<f32>();
        let least = Batch::clip(self.batch, x + left, y + bottom);
        let most = Batch::clip(self.batch, x + right, y + top);
        let turned = Shape::is_counter_clockwise(flags);
        let zero = 0.0f32.constant();
        (0..3).fold(true.constant(), |touches, edge| {
            let factors = Shape::edge(&edges, edge);
            let far = |axis: usize| {
                let grows = factors.0[axis].compare(CompareOp::Gt, zero);
                grows.compare(CompareOp::Ne, turned).select::<f32>(most.0[axis], least.0[axis])
            };
            let side = Edge::side(float2(far(0), far(1)), factors);
            touches & !turned.select::<f32>(-side, side).compare(CompareOp::Lt, zero)
        })
    }
}
