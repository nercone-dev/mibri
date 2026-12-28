# Performance

Mibri compiles each kernel for the device, so the same source is a good start on all
of them. What decides is mostly how a kernel uses memory.

## Rules that hold everywhere

- **Submit work together.** Record several dispatches into one `Commands`. Starting
  work and waiting for it costs from some microseconds to a fraction of a millisecond.
- **Reuse recurring work.** A [plan](devices.md#reusable-plans) pays for argument
  packing, validation and scheduling once. It holds on to its temporary allocations.
  Use `Commands::submit` directly for work that runs just once.
- **Record adjacent transfers in order.** Backends join copies whose sources and
  destinations are both contiguous in their respective buffers. Adjacent fills of
  the same word can also share one operation. A dependency barrier ends the run.
- **Leave data on the device.** Reading results after every step makes both sides
  wait. `fence.is_done()` asks without waiting.
- **Make things known early.** `#[constant]` parameters, generic types and `#[unroll]`
  let the compiler remove work. But each new value compiles another kernel, so use them
  for what has few values.
- **Prefer subgroups to shared memory, and both to atomic operations** on buffers.
- **Pick the narrowest type that suffices.** `f16`, `u8` and `u16` in buffers save
  memory traffic even where the arithmetic uses 32 bits.
- **Give indices a chance.** Checks are left out where Mibri sees that an index fits. Of an index that is
  a sum of positions, numbers of loops and values from outside of the loop, times constants, it is asked once before the loop
  whether it stays inside. So `row * width + x` is better than an index that is counted up in a variable, and
  `for` better than `while`. `Language::unchecked` hardly helps any more; measure first.
- **Keep checked stores out of inner loops** where you can: a checked load costs a
  comparison, a checked store or atomic operation also a branch.
- **Do not let lanes read shared memory a power of two apart.** The memory is made of
  banks that serve one lane at a time, and with rows of 64, 128 or 256 bytes all lanes
  ask the same one. A few unused elements between the rows can make a kernel half as fast
  again.
- **Use the algorithms.** `MatMul` uses the matrix units of the device. `Tile` gives
  kernels of your own the same units.
- **Let the size of a dispatch say how much there is to do,** and not loops of your own over
  invocations. Kernels whose invocations need nothing of each other are divided for you: a processor goes
  through whole rows of them in one loop, and a GPU fills its lanes, also with `workgroup = 1`.
- **Discard what a pass leaves over.** Depths, and samples that were averaged, need not go to memory
  ([rendering.md](rendering.md#targets)).
- **Do not draw for a window that nobody sees** ([rendering.md](rendering.md#windows)).
- **Read into memory that you have.** `Buffer::read` makes a new vector each time, and the system can take
  longer to give its pages than the copy takes. `Buffer::read_into` can be several times as fast.
- **Keep textures in one atlas or array, and draws in one call,** where nothing changes between
  them: instances cost next to nothing, a draw of its own about a microsecond.
- **Measure after a second of work.** Graphics cards raise their clocks under load, and
  how soon depends on the driver: the same card and kernel ran at 1.8 GHz through Vulkan
  and at 3 GHz through HIP for the first half second.

## Adapting to the device

A kernel can ask about its target while it is recorded, and choose without cost:

```rust
use mibri::prelude::*;

#[kernel(workgroup = 128)]
fn sums(values: &[f32], out: &mut [f32]) {
    let value = values[Global::id().x];
    let sum = Subgroup::add(value);
    if Subgroup::size() == 128 {
        out[Group::id().x] = sum;
    } else {
        let parts = Group::shared::<f32>(128);
        parts[Subgroup::id()] = sum;
        Group::barrier();
        if Local::index() == 0 {
            let mut total = 0.0f32;
            for i in 0..Subgroup::count() {
                total += parts[i];
            }
            out[Group::id().x] = total;
        }
    }
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let values = device.buffer_from(&[0.5f32; 256])?;
let out = device.buffer::<f32>(2)?;
device.run(sums(&values, &out), 256)?;
assert_eq!(out.read()?, [64.0, 64.0]);
# Ok(())
# }
```

Subgroups have 32 lanes on NVIDIA, Apple and most AMD GPUs, 8 to 32 on Intel, and by
default 8 on the CPU, or 32 where it interprets (`DeviceOptions::cpu_subgroup_size`).

## Matrix units

`Tile::shapes()` lists the products that a device has instructions for:

| | Shapes (rows x inner x columns) |
|---|---|
| Metal | 8 x 8 x 8 of `f32` or `f16`. From the M5 on also 32 x 32 x 32 of `f16`, and of `i8` and `u8` with sums of 32 bits, and 16 x 32 x 32 of `f32`, which are much faster (macOS 26.2 or newer) |
| Vulkan | What the driver reports (`VK_KHR_cooperative_matrix`), of floats and 8-bit integers |
| HIP on AMD's gfx1200 and gfx1201 | 16 x 16 x 16 of `f16` with sums of `f32`, and of `i8` with sums of `i32` |
| CPU with AVX2 and FMA, or AArch64, or any that interprets | 12 x 64 x 32 and 8 x 64 x 16 of `f32`, and of `f16` with sums of `f32`. On Apple's systems first 32 x 64 x 64 of `f32`, which Accelerate computes |
| CUDA from `sm_80` on | 16 x 16 x 8 of `f16` with sums of `f32`, and 16 x 32 x 8 of `i8` with sums of `i32` |

There may be none, and shapes need not be cubes. Tiles are loaded fastest if the numbers that
are multiplied with each other are neighbours in memory: the rows of the left factor
(`Tile::load`) and the columns of the right one (`Tile::load_transposed`).

## The CPU backend

Kernels without barriers, shared memory, subgroup operations, `Subgroup::lane()` and a `return` inside of a loop become plain loops over all
invocations of a row, as you would write them by hand, and are about as fast as that. The first and last rounds, where an index leaves its
buffer or a `min`, `max` or `if` for the edge of a picture matters, are divided from the rest, which does without. For all
other kernels, lanes of a subgroup become lanes of the processor's vectors. Workgroups are spread
over threads, one for each core (`DeviceOptions::threads`). A dispatch starts on one thread, and
others are asked for only if its work, as far as the last run of the kernel or the first workgroups
tell, lasts long enough for them (some ten microseconds each), so small dispatches cost little.
Threads look for more work before they sleep, for a tenth of a millisecond at most. How long depends on how soon work
followed before: a program that does a little sixty times a second does not keep processors awake in between.

When a row of independent dispatches each has only one workgroup, the CPU can
share those dispatches across threads. It times a few first to decide how many
helpers to wake. A barrier ends the row.

`Fence::wait`, and whatever else waits for results, runs work that nobody started yet on the
thread that calls it: that is sooner than to wake another. (Except with a time limit.) It
computes with the usual float mode there, and leaves the thread's own as it was.

Compile your kernels with the program ([precompiling.md](precompiling.md)): that code is up to twice as fast as what
is made while the program runs, and nothing is left to compile then. Where they are interpreted, each operation of a kernel is a step for 32 lanes at once. There, what matters is how many steps a kernel takes, and that all
lanes have something to do: use workgroups of whole subgroups, and `MatMul` or `Tile` for products,
which are as fast as ever.

Products of bytes (`dot4_signed`) are the fastest arithmetic of processors.
Memory that is read in order of `Global::id().x` is much faster than
memory that each lane reads from another place. Even distances are fine, too: fields of structures, channels of
pixels (`i * 4 + 2`), and pixels that share a colour with the next one (`x / 2 * 2`). Sums of integers in a loop
inside of a kernel become vectors. Sums of floats do not, as their order matters: let each invocation
have a sum of its own there.

A loop of the form `for i in start..end { out[i] = byte; }` with a checked
`u8` buffer, a `u32` index and a byte computed before the loop can use a single
range fill per active lane in precompiled and JIT kernels. Empty ranges and
out-of-bounds stores still do nothing.

## Rendering

Metal and Vulkan draw with the rendering hardware. On CPU, CUDA and HIP a rasterizer
written as kernels does the work. It is made for correct pictures on every device and
is well suited to offline pictures, pages and tests; for a game choose Metal or Vulkan. On the CPU a
draw costs what it covers. On CUDA and HIP each draw also looks at every tile inside of its scissor,
so narrow scissors help there. Small draws with the same shaders and
state that follow each other are done together, whatever their arguments are: sort them by shaders where
the order allows it. A draw
with many triangles needs memory for them, and takes several steps when
`DeviceOptions::raster_memory` is not enough.

## Measuring

```bash
cargo run --release -p benchmark
```

measures all devices of a machine. Always measure with `--release`: the
kernels of the CPU backend and the recording of kernels are part of your program.

`cargo run --release -p benchmark -- plans` measures 512 independent slices, with
two dependent dispatches of 64 invocations per slice. After warming up both paths
it alternates their order and reports the median of 11 runs per path, including
submission and waiting. The first path records afresh each time. The second
replays a plan, with the one-time recording and scheduling cost shown separately.
The benchmark checks the final values of all slices.

Use `-- workloads` to compare packed alpha compositing and byte run-length
coding with per-channel and per-byte kernels. The input to the latter is a
4 MiB mask with runs of 1 to 64 bytes. It also measures a list of 1,024
adjoining 4 KiB copies. Use `-- video` for two 1920 by 1080 workloads.

- Compare straight BGRA over white converted to luma with a handwritten
  kernel and time a separate round trip including upload and readback.
- Encode a screen update by taking the bitwise difference from the previous
  frame and storing its runs. Decode by expanding and applying the same
  difference again. A 256 by 96 rectangle changes. Reading the run count
  between the two plans is outside the timings.

These measurements include submission of a recorded plan and waiting for it.
They report the median and 95th percentile of 101 samples after ten warmups,
alternating between implementations. The benchmark verifies complete outputs
outside the timed sections. Use `MIBRI_BACKEND=cpu` and an additional
`precompiled` or `jit` argument to compare CPU engines.
