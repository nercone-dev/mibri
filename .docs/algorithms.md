# Algorithms

They are written in the kernel language and use only the public API.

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

A radix sort with four bits for each pass, lowest first: count, scan, scatter. It is
stable. Keys are mapped to unsigned numbers of the same order; floats by the order of
`total_cmp`.

## MatMul

Two kernels cover a product:

- The **tile kernel** computes whole tiles with the device's matrix units: SIMD-group
  matrices on Metal, cooperative matrices on Vulkan, WMMA with HIP on AMD's gfx12, `mma.sync` with CUDA. It runs
  where the device has a shape for the types.
- The **general kernel** computes the rest, or everything on devices without units, with
  several rows and columns held in registers. On the CPU it goes through the inner
  dimension in blocks of 256, so that the rows of `b` stay in the cache.

Comparisons with the end of a matrix subtract instead of adding (`rows - first >= ROWS`): these
kernels run without checks, and the sum may not fit into 32 bits.

Tiles cannot be shared between invocations of different subgroups, so a subgroup is the
unit of work.
