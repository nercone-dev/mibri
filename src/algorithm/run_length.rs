//! Encode bytes as run starts and values, and expand the runs again.

use super::{Length, Operation, Scan};
use crate::buffer::Buffer;
use crate::commands::Commands;
use crate::device::BackendKind;
use crate::error::{Error, Result};
use crate::kernel::Global;
use mibri_macros::kernel;

/// Run-length coding of bytes. Each maximal run of equal bytes is
/// represented by its starting offset and one byte. The last run ends
/// at the original length. All positions count from zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunLength;

impl RunLength {
    /// On a GPU, limit the work of any one run to a single page.
    const PAGE: u32 = 4096;
    /// Extra invocations for each boundary between pages.
    const HELPERS: u32 = 128;

    /// Write the runs in order, and their total number to `count[0]`.
    /// If the two output arrays have room for fewer runs, only the first
    /// `min(starts.len(), values.len())` are stored. Check the count before
    /// using them. A slot per input byte always suffices.
    ///
    /// The four buffers must be disjoint. The input can have up to 2^31
    /// bytes. The output buffers need no initialization.
    pub fn encode(
        commands: &mut Commands,
        input: &Buffer<u8>,
        starts: &Buffer<u32>,
        values: &Buffer<u8>,
        count: &Buffer<u32>,
    ) -> Result<()> {
        let length = Length::of(input)?;
        let capacity = starts.len().min(values.len()).min(input.len());
        let (starts, values, count) = (starts.slice(..capacity), values.slice(..capacity), count.slice(..1));
        if input.overlaps(&starts)
            || input.overlaps(&values)
            || input.overlaps(&count)
            || starts.overlaps(&values)
            || starts.overlaps(&count)
            || values.overlaps(&count)
        {
            return Err(Error::Invalid("run-length encoding needs disjoint buffers".to_owned()));
        }
        // Scan one count per 16 bytes. Keep the boundary bits so the
        // second pass reads the input only at the start of each run.
        let blocks = length.div_ceil(16);
        let masks = Buffer::<u32>::scratch(commands.device(), blocks)?;
        let counts = Buffer::<u32>::scratch(commands.device(), blocks)?;
        commands.together(|commands| {
            let mark = if cfg!(target_endian = "little")
                && let Ok(words) = input.cast::<u32>()
            {
                Self::words(&words, &masks, &counts)
            } else {
                Self::bytes(input, &masks, &counts)
            };
            commands.dispatch(mark, blocks)?;
            Scan::inclusive(Operation::Sum).record(commands, &counts, &counts)?;
            commands.dispatch(Self::pack(input, &masks, &counts, &starts, &values, &count), blocks)?;
            Ok(())
        })
    }

    /// Expand the given runs into the entire output. Pass slices of
    /// exactly the run count. Starts must increase strictly from zero and
    /// lie inside the output. The kernel clips stores to the output, but
    /// does not validate the stream. The output must be disjoint from
    /// both inputs and may have up to 2^31 bytes.
    pub fn decode(
        commands: &mut Commands,
        starts: &Buffer<u32>,
        values: &Buffer<u8>,
        output: &Buffer<u8>,
    ) -> Result<()> {
        let length = Length::of(output)?;
        if starts.len() != values.len() || starts.len() > output.len() {
            return Err(Error::Invalid("each run needs a start, a value and at least one output byte".to_owned()));
        }
        if output.overlaps(starts) || output.overlaps(values) {
            return Err(Error::Invalid("run-length decoding cannot overwrite its input".to_owned()));
        }
        let runs = starts.len() as u32;
        // CPUs can fill a range directly. On Apple GPUs dispatching
        // extra lanes costs more than it saves until runs are long.
        // Elsewhere keep about four bytes per lane, with nearby lanes
        // writing adjacent bytes. The dispatch fits the output length.
        let average = length / runs;
        let lanes = match commands.device().info().backend {
            BackendKind::CPU => 1,
            BackendKind::Metal if average < 256 => 1,
            _ => 1 << (average / 4).clamp(1, 32).ilog2(),
        };
        // A nearly unchanged frame may contain megabytes of zeroes
        // beside many single-byte runs. Bound their cost independently
        // of the average. The helpers add at most 2^26 invocations.
        let split = commands.device().info().backend != BackendKind::CPU;
        let helpers = if split { (length - 1) / Self::PAGE * Self::HELPERS } else { 0 };
        commands.dispatch(Self::expand(lanes, split, starts, values, output), runs * lanes + helpers)?;
        Ok(())
    }

    /// For every 16 bytes a mask of those that start a run, and their count.
    #[kernel]
    fn words(input: &[u32], masks: &mut [u32], counts: &mut [u32]) {
        let block = Global::id().x;
        let first = block * 4;
        // A checked load before the beginning returns zero. The first
        // byte starts a run even when it too is zero.
        let mut previous = input[first - 1];
        let mut mask = (first == 0) as u32;
        #[unroll]
        for i in 0u32..4 {
            let word = input[first + i];
            let different = word ^ ((word << 8) | (previous >> 24));
            // One high bit for each nonzero byte. The low seven bits
            // plus 127 cannot carry into the next byte.
            let high = (((different & 0x7f7f7f7f) + 0x7f7f7f7f) | different) & 0x80808080;
            let bits = ((high >> 7) * 0x01020408) >> 24;
            mask |= bits << (4 * i);
            previous = word;
        }
        let valid = (input.len() - first).min(4) * 4;
        let mask = mask & ((1u32 << valid) - 1);
        masks[block] = mask;
        counts[block] = mask.count_ones();
    }

    /// The same as [`words`](Self::words), for input without words.
    #[kernel]
    fn bytes(input: &[u8], masks: &mut [u32], counts: &mut [u32]) {
        let block = Global::id().x;
        let first = block * 16;
        let mut previous = input[first - 1];
        let mut mask = (first == 0) as u32;
        #[unroll]
        for i in 0u32..16 {
            let byte = input[first + i];
            mask |= ((byte != previous) as u32) << i;
            previous = byte;
        }
        let valid = (input.len() - first).min(16);
        let mask = mask & ((1u32 << valid) - 1);
        masks[block] = mask;
        counts[block] = mask.count_ones();
    }

    /// Writes the starts in each mask to the places that the scanned counts give.
    #[kernel]
    fn pack(input: &[u8], masks: &[u32], counts: &[u32], starts: &mut [u32], values: &mut [u8], count: &mut [u32]) {
        let block = Global::id().x;
        let mut mask = masks[block];
        let mut run = counts[block - 1];
        while mask != 0 {
            let start = block * 16 + mask.trailing_zeros();
            starts[run] = start;
            values[run] = input[start];
            mask &= mask - 1;
            run += 1;
        }
        if block + 1 == counts.len() {
            count[0u32] = run;
        }
    }

    /// Fills runs, each with some lanes. With `split` a run ends at the boundary of
    /// a page, and helpers go on with it from there.
    #[kernel]
    fn expand(#[constant] lanes: u32, #[constant] split: bool, starts: &[u32], values: &[u8], output: &mut [u8]) {
        let id = Global::id().x;
        if split {
            let main = starts.len() * lanes;
            if id >= main {
                // Each page after the first can have at most one run
                // from a previous page. Find the last start at or before
                // the boundary. A run beginning exactly there belongs
                // entirely to the ordinary path for this page.
                let helper = id - main;
                let first = (helper / RunLength::HELPERS + 1) * RunLength::PAGE;
                let mut low = 0u32;
                let mut high = starts.len();
                while low + 1 < high {
                    let middle = low + (high - low) / 2;
                    if starts[middle] <= first {
                        low = middle;
                    } else {
                        high = middle;
                    }
                }
                if starts[low] < first {
                    let limit = output.len().min(first + RunLength::PAGE);
                    let stop = if high < starts.len() { limit.min(starts[high]) } else { limit };
                    let byte = values[low];
                    let mut i = first + helper % RunLength::HELPERS;
                    while i < stop {
                        output[i] = byte;
                        i += RunLength::HELPERS;
                    }
                }
                return;
            }
        }
        let run = id / lanes;
        let start = starts[run].min(output.len());
        let limit =
            if split { output.len().min((start / RunLength::PAGE + 1) * RunLength::PAGE) } else { output.len() };
        let end = if run + 1 < starts.len() { starts[run + 1].min(limit) } else { limit };
        let byte = values[run];
        if lanes == 1 {
            for i in start..end {
                output[i] = byte;
            }
        } else {
            let mut i = start + id % lanes;
            while i < end {
                output[i] = byte;
                i += lanes;
            }
        }
    }
}
