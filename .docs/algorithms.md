# Algorithms

`mibri::algorithm` is written in the kernel language, like the kernels of a user. Beside the public
API it uses memory that the device keeps (`Device::scratch`), and `Commands::together`, which takes
back what was recorded if one of several commands fails.

| File in `algorithm/` | |
|---|---|
| `operation.rs` | `Operation`: how two elements become one, also between lanes and in a workgroup |
| `reduce.rs`, `scan.rs`, `sort.rs` | Built on each other: a scan reduces, a sort scans |
| `run_length.rs` | Runs of equal bytes, with a scan |
| `luma.rs` | The brightness of pixels |
| `matmul.rs`, `matmul/` | Matrix products |

## Processors have kernels of their own

Kernels for GPUs make many invocations work together, with barriers and counts in shared memory. A
processor is better at one long loop. Where `Target::long_loops` is true, reductions, scans and
sorts therefore use other kernels (`long_*`, `LongLoops`), with blocks of 2^15 elements. Those of
scans and sorts have a single invocation for each workgroup, for which the CPU backend makes scalar
code. Sorts take digits of eight bits, in half as many passes. Together that takes a quarter of the
time that the kernels for GPUs take on a processor, and half for scans.

Such loops add up floats in short runs, and then the sums of the runs. Added one by one to what came
before, small numbers are lost once the sum is large: a running sum of ones stood still at 2^24 for
a whole block. Integer operations have no such rounding, so scans carry the prefix directly.

The interpreter gains nothing from a single invocation, as 31 of its 32 lanes would wait. It takes
the kernels for GPUs.

## Reductions, scans and sorts

**`Reduce`.** Each invocation of a workgroup of 256 adds up 16 elements, a subgroup operation adds
up lanes, and shared memory the subgroups. Passes repeat until one value is left.

**`Scan`.** One pass reduces blocks, their sums are scanned recursively, and a second pass scans
each block from its start. Scans in a single pass ("onesweep", chained scans) read memory once
instead of twice. They need a workgroup to wait for another one that must make progress meanwhile,
which Metal, Vulkan and a CPU with fewer threads than workgroups do not promise.

**`Sort`.** A stable radix sort with four bits for each pass, lowest first: count, scan, scatter.
Keys are mapped to unsigned numbers of the same order (`SortKey`), floats by the order of
`total_cmp`.

## Run lengths

`RunLength::encode` makes a 16-bit mask of the places where runs start, and a count of them, for
every 16 bytes. Both are stored as `u32`, which takes 8 bytes for each block, and only the counts
need a scan. Aligned whole words use byte comparisons within a word. The last block masks off
positions beyond the input before it counts. A second pass goes through the set bits in order, and
writes the starts and bytes.

`RunLength::decode` fills a run with bytes. On processors that is one byte fill for each run. On
GPUs a run has about one lane for every four bytes of an average run. Metal has a single one until
runs average 256 bytes, because more lanes cost Apple's GPUs more than they save. No run may keep a
few lanes writing megabytes, as an unchanged region in a frame would:

- A run ends at the next boundary of 4096 bytes.
- Each boundary has 128 extra invocations in the same dispatch. A binary search finds the run at
  that boundary. If it started earlier, these invocations finish its part of this page.
- A run that starts exactly on the boundary is written by the ordinary path.

## Luma

`Luma` has three kernels, for the widest reads that the image allows. `Luma::four` takes four pixels
at a time, on Metal and for images without gaps. `Luma::words` loads whole pixels, where rows start
on word boundaries. `Luma::bytes` takes everything else.

## Matrix products

`MatMul` divides a product among kernels (`matmul/cover.rs`). As much as possible is done with whole
tiles of the device's matrix units, by the largest shape first. The edges are covered by smaller
shapes, and then by the general kernels. What is left of the inner dimension is added afterwards by
one of these.

| Kernel | For | What a lane is |
|---|---|---|
| `MatMul::tiled` | Matrix units | Up to the unit |
| `MatMul::outer_kernel` | GPUs without a shape for the types, and edges | Columns of the output |
| `MatMul::inner_kernel` | Fewer columns than lanes, and a transposed `b` | Steps of the inner dimension |
| `MatMul::processor_kernel` | Processors | Columns of the output, for a block of the inner dimension at a time |

Comparisons with the end of a matrix subtract instead of adding (`part.rows - row >= panel.rows`):
these kernels run without checks, and the sum may not fit into 32 bits.

### Tiles

Matrix units are tensor operations or SIMD-group matrices on Metal, cooperative matrices on Vulkan,
WMMA with HIP on AMD's gfx12, `mma.sync` with CUDA, and vectors of full width on processors. The
backends list their shapes in `Target::tiles`.

**How many at once.** Tiles cannot be shared between invocations of different subgroups, so a
subgroup is the unit of work. On GPUs it computes 2 x 2 tiles, which share what is loaded for them,
or one if there would be fewer than `BUSY_TILES` subgroups. A thread of a processor takes up to 4 x
4, as it has a cache for them, if that leaves enough workgroups for all threads (`MatMul::SHARED`).

**From tiles to `c`.** There are two ways (`MatMul::stores_tiles`):

- On Metal and on processors tiles are stored there themselves, if `c` has the type of the sums.
- Elsewhere they go through shared memory and are written row by row. The lanes of AMD's units hold
  columns, and storing these took up to twice as long as the whole product should. The loop that
  writes is unrolled for GPUs, which start many loads at once, but not for processors, where
  compiling it took up to a second.

If the sums do not fit into shared memory, there are fewer tiles, or none (`MatMul::tiles_at_once`).
Vulkan allows a device to have 16 KiB, and a kernel that needs 64 fails only where a device has
less.

**On processors** tiles have to cover three quarters of a product (`MatMul::COVERED`). Products of
`f32` with sides of about 128 are still somewhat slower than without tiles, those from 256 on much
faster with AVX2. When a batch has at most 16 rows, shapes that leave fewer rows for a second kernel
come first; this is what the shape of 8 rows and 16 columns is for.

### The outer kernel

All lanes need the same elements of `a`. Each lane loads those for one step of the inner dimension,
and passes them on with `Subgroup::shuffle` when it is their turn. With 8 rows and 4 columns for
each lane, products of `f32` became three times as fast on an RX 9060 XT as when each lane loaded
everything itself.

A part of that comes from addresses. Where a row starts is the same in all lanes and goes into a
slice, so that only a small index differs (`Factors::starting_at`). With one index for both,
compilers do arithmetic of 64 bits for every load.

### The inner kernel

Lanes add up their sums at the end, so that rows are read as they lie in memory. Otherwise a matrix
times a vector keeps one lane of 32 busy. Like this it reads memory about as fast as the card can
(30 to 230 GB/s). A packed column vector is read like a transposed row, so that the inner index
moves by one element.

A row vector times a matrix gives few workgroups, each of which waits for its loads. If there are
fewer than `BUSY` subgroups, several of them share the inner dimension, and add up their parts in
shared memory (`Panel::parts`). That took the same product from 70 to 315 GB/s. The kernels describe
a product twice, for the inside and for the edge, but ask for shared memory once
(`MatMul::room_for_parts`).

### The processor kernel

It goes through the inner dimension in blocks of 256 (`MatMul::CACHED`), so that the rows of `b`
stay in the cache. Halves are converted to `f32` before (`MatMul::widened`), a block of both factors
at a time. Otherwise the kernel would convert each element many times.
