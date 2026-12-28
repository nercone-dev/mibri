# Algorithms

They are written in the kernel language. Beside the public API they use memory that the device keeps
(`Device::scratch`), and `Commands::together`.

## Processors

Kernels for GPUs make many invocations work together, with barriers and counts in shared memory. A
processor is better at one long loop. For the CPU backend reductions, scans and sorts therefore have
kernels of their own (`long_*`, where `Target::long_loops` is true), with blocks of 2^15 elements. Those of scans and sorts have a single
invocation for each workgroup, for which the CPU backend makes scalar code. They sort with digits of
eight bits, in half as many passes. Together that takes a quarter of the time, and half for scans.

Such loops add up floats in short runs, and then the sums of the runs. Added one by one to what came
before, small numbers are lost once the sum is large: a running sum of ones stood still at 2^24 for
a whole block. Integer operations have no such rounding. Scans carry the prefix directly
and reductions keep their partial sums until the end of the block.

The interpreter gains nothing from a single invocation: 31 of its 32 lanes would wait. It takes the
kernels for GPUs.

## Reduce

Each invocation of a workgroup of 256 adds up 16 elements, a subgroup operation adds up
lanes, and shared memory the subgroups. Passes repeat until one value is left.

## Scan

Reduce, then scan: one pass reduces blocks, the sums are scanned recursively, and a second
pass scans each block from its start. Scans in a single pass ("onesweep", chained scans) read
memory once instead of twice. They need a workgroup to wait for another one that must
make progress meanwhile, which Metal, Vulkan and a CPU with fewer threads than workgroups
do not promise.

## Sort

A radix sort with four bits for each pass (eight on processors, see above), lowest first: count, scan, scatter. It is
stable. Keys are mapped to unsigned numbers of the same order; floats by the order of
`total_cmp`.

## RunLength

The encoder makes a 16-bit mask and a count for every 16 bytes. Both are stored
as `u32`. Only the counts need a scan. This takes 8 bytes per block plus the
recursive scan scratch. Aligned whole words use byte comparisons within a
word. The last block masks off positions beyond the input before counting.
A second pass walks the set bits in order and writes the starts and bytes.

On processors, each run becomes a byte fill. On GPUs the first part of a run
ends at the next 4096-byte boundary. Each boundary has 128 extra invocations
in the same dispatch. A binary search finds the run at that boundary. If
it started earlier, the extra invocations finish its part of this page.
Thus an unchanged region in a frame cannot leave one lane writing megabytes.
A run starting exactly on the boundary is written by the ordinary path.

## MatMul

Four kernels cover a product (`MatMul::cover`, `MatMul::general`):

- The **tile kernel** computes whole tiles with the device's matrix units: tensor operations or
  SIMD-group matrices on Metal, cooperative matrices on Vulkan, WMMA with HIP on AMD's gfx12,
  `mma.sync` with CUDA, and vectors of full width on processors (`ProcessorTile`). The largest shape
  comes first, and the edges are covered by the smaller ones. What is left of the inner dimension
  is added afterwards by one of the other kernels.
- The **outer kernel** is for GPUs without a shape for the types, and for edges. Lanes are columns of
  the output. All of them need the same elements of `a`, so each lane loads those for one step of the
  inner dimension and passes them on with `Subgroup::shuffle` when it is their turn. With 8 rows
  and 4 columns for each lane, products of `f32` became three times as fast on an RX 9060 XT as when
  each lane loaded everything itself. A part of that comes from addresses: where a row starts is the
  same in all lanes and goes into a slice, so that only a small index differs (`Factors::part`). With one
  index for both, compilers do arithmetic of 64 bits for every load.
- The **inner kernel** is for fewer columns than lanes, and for a transposed `b`. Lanes are steps of
  the inner dimension and add up their sums at the end, so that rows are read as they lie in memory.
  Otherwise a matrix times a vector keeps one lane of 32 busy; now it reads memory about as fast as the card
  can (30 to 230 GB/s).
- The **processor kernel** is the outer one for processors. It goes through the inner dimension in
  blocks of 256, so that the rows of `b` stay in the cache. Halves are converted to `f32` before
  (`MatMul::widened`), a block of both factors at a time:
  otherwise the kernel would convert each element many times.

Kernels ask for shared memory once, although they describe a product twice (`MatMul::room_for_parts`), and
take fewer tiles, or none, if their sums do not fit (`MatMul::stores_tiles`). Vulkan allows a device to have
16 KiB; before, 64 were needed, which only showed on one with 32.

A row vector times a matrix gives few workgroups, each of which waits for its loads. If there are
less than `BUSY` subgroups, several of them share the inner dimension and add up their parts in shared
memory (`Panel::parts`). That took the same product from 70 to 315 GB/s. The tile kernel takes one
tile instead of 2 x 2 for a subgroup below `MANY` for the same reason.

Sums get from tiles to `c` in two ways. On Metal and on processors tiles are stored there themselves, if
`c` has the type of the sums. Elsewhere they go through shared memory and are written row by row:
the lanes of AMD's units hold columns, and storing these took up to twice as long as the whole product
should. The loop that writes is unrolled for GPUs, which start many loads at once, but not for
processors, where compiling it took up to a second.

On processors the 8 x 64 x 16 shape also fits narrow products. When a batch
has at most 16 rows, shapes leaving fewer rows for a second kernel come first.
Packed column vectors are read like a transposed row so the inner index
has unit stride.

On a processor tiles have to cover three quarters of a product (`MatMul::COVERED`), and there should be
enough workgroups for all threads (`MatMul::SHARED`). Products of `f32` with sides of about 128 are still
somewhat slower than without tiles, those from 256 on much faster with AVX2.

Comparisons with the end of a matrix subtract instead of adding (`rows - first >= ROWS`): these
kernels run without checks, and the sum may not fit into 32 bits.

Tiles cannot be shared between invocations of different subgroups, so a subgroup is the
unit of work.
