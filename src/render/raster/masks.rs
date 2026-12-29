//! Masks: which triangles may touch a column or a row of tiles.
//!
//! What a triangle may touch is a rectangle of tiles, which is where its columns and rows meet. So
//! there is a mask for each column, then one for each row ("lines"), and a tile takes the triangles
//! that are in both of its masks. A mask has a bit for each triangle of the batch. Before these lies
//! a summary with a bit for each word of the mask, which says whether the word has any.

use super::batch::Batch;
use crate::kernel::{UInt2, uint2};
use mibri_macros::{function, kernel};

/// The masks of a batch. A line takes `summaries + words` words, see [`Batch`].
pub(super) struct Masks;

impl Masks {
    /// Triangles in a word of a summary.
    pub(super) const SUMMARY: u32 = 1024;
    /// Numbers that [`measure`](Self::measure) gives.
    pub(super) const EXTENT: u32 = 5;

    /// Marks a triangle in the mask of a line.
    #[function]
    pub(super) fn mark(masks: &mut [u32], batch: Batch, line: u32, triangle: u32) {
        let base = line * (batch.words + batch.summaries);
        masks[base + batch.summaries + (triangle >> 5)].atomic_or(1u32 << (triangle & 31));
        masks[base + (triangle >> 10)].atomic_or(1u32 << ((triangle >> 5) & 31));
    }

    /// Finds the first and last marked column and row of tiles. `extent` gets
    /// the workgroups that fill what lies between, and the tile they start at.
    #[kernel(workgroup = 1)]
    pub(super) fn measure(batch: Batch, masks: &[u32], extent: &mut [u32]) {
        let columns = Masks::marked(masks, batch, 0, batch.tiles.z);
        let rows = Masks::marked(masks, batch, batch.tiles.z, batch.tiles.w);
        extent[0] = columns.y;
        extent[1] = rows.y;
        extent[2] = 1;
        extent[3] = columns.x;
        extent[4] = rows.x;
    }

    /// The first marked one of `count` lines, and how many there are up to the
    /// last.
    #[function]
    fn marked(masks: &[u32], batch: Batch, start: u32, count: u32) -> UInt2 {
        let mut first = 0u32;
        while first < count && !Masks::is_marked(masks, batch, start + first) {
            first += 1;
        }
        let mut end = count;
        while end > first && !Masks::is_marked(masks, batch, start + end - 1) {
            end -= 1;
        }
        uint2(first, end - first)
    }

    /// Whether a line has any triangle.
    #[function]
    fn is_marked(masks: &[u32], batch: Batch, line: u32) -> bool {
        let base = line * (batch.words + batch.summaries);
        let mut bits = 0u32;
        for i in 0..batch.summaries {
            bits |= masks[base + i];
        }
        bits != 0
    }
}
