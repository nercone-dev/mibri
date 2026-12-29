# Performance

Mibri compiles each kernel for the device, so the same source is a good start on all of them. What
decides the speed is mostly how a kernel uses memory, and how often the host and the device wait for
each other.

The most important rules:

1. [Compile your kernels with the program](precompiling.md), above all for CPUs.
2. Submit work together, and leave data on the device.
3. Use the [algorithms](algorithms.md) where they fit. `MatMul`, for example, uses the matrix units
   of the device.
4. Measure with `--release`, and after the device has been busy for a second.

## Submitting work

- **Submit work together.** Record several dispatches into one `Commands`. Starting work and waiting
  for it costs from some microseconds to a fraction of a millisecond.
- **Leave data on the device.** If you read results after every step, both sides wait.
  `fence.is_done()` asks without waiting.
- **Reuse recurring work.** A [plan](commands.md#reusable-plans) packs arguments, checks them and
  schedules the work only once. It keeps its temporary memory, so use `Commands::submit` for work
  that runs just once.
- **Record adjacent copies in order.** Copies whose sources and destinations both follow each other
  in their buffers are joined into one. Adjacent fills with the same value can also be joined. A
  dependency between commands ends such a run.
- **Read into memory that you have.** `Buffer::read` makes a new vector each time, and the system
  can take longer to give its pages than the copy takes. `Buffer::read_into` can be several times as
  fast.

## Kernels

- **Make things known early.** `#[constant]` parameters, generic types and `#[unroll]` let the
  compiler remove work. Each new value compiles another kernel, so use them for what has few values.
- **Let the size of the dispatch say how much there is to do**, and do not write loops of your own
  over invocations. If the invocations of a kernel need nothing of each other, Mibri divides them
  for you: a CPU goes through whole rows of them in one loop, and a GPU fills its lanes, even with
  `workgroup = 1`.
- **Prefer subgroups to shared memory, and both to atomic operations** on buffers. Counting is an
  exception on processors, see [below](#the-cpu-backend).
- **Use the narrowest type that suffices.** `f16`, `u8` and `u16` in buffers save memory traffic,
  even where the arithmetic uses 32 bits.
- **Spread out rows in shared memory.** Shared memory consists of banks that serve one lane at a
  time. If lanes read rows of 64, 128 or 256 bytes, all of them ask the same bank. A few unused
  elements between the rows can make a kernel 1.5 times as fast.

### Indices and loops

Mibri [checks indices](kernels.md#indices), and leaves the check out where it sees that an index
fits.

Inside a loop, Mibri can ask once before the loop instead of in each round. This works for an index
that is a sum of positions, loop counters and values from outside of the loop, each times a
constant. Parts of it may be held within limits with `clamp`, `min`, `max` or `%`. On GPUs, a kernel
without loops asks once for all of its indices, too, if they do not depend on what it reads. So:

- Write `row * width + x`, and do not count an index up in a variable.
- Prefer `for` to `while`.
- Keep stores that need a check out of inner loops where you can. A checked load costs a comparison.
  A checked store or atomic operation also costs a branch.

`Language::unchecked` hardly helps any more. Measure before you use it.

## Rendering

- **Discard what a pass leaves over.** Depths, and samples that were averaged, need not go to memory
  ([rendering.md](rendering.md#targets)).
- **Do not draw for a window that nobody sees**
  ([rendering.md](rendering.md#windows-that-nobody-sees)).
- **Use one atlas or array of textures, and one draw,** where nothing else changes between objects.
  Instances cost next to nothing. A draw of its own costs about a microsecond.

Metal and Vulkan draw with the rendering hardware. On CPU, CUDA and HIP, a rasterizer written as
kernels does the work. It gives correct pictures on every device, and suits offline pictures, pages
and tests. For a game, choose Metal or Vulkan.

With this rasterizer:

- Consecutive draws with the same shaders and state are done together, whatever their arguments are.
  Sort draws by shaders where their order does not matter.
- On the CPU, a draw costs what it covers. On CUDA and HIP, each draw also looks at every tile
  inside of its scissor, so narrow scissors help there.
- A draw with many triangles needs memory for them. It takes several steps when
  `DeviceOptions::raster_memory` is not enough.

## Adapting to the device

A kernel can ask about its device while it is [recorded](kernels.md#constants-and-generic-kernels).
The choice costs nothing when the kernel runs:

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

| Device | Lanes of a subgroup |
|---|---|
| NVIDIA, Apple, most AMD GPUs | 32 |
| Intel GPUs | 8 to 32 |
| CPU | 8 by default, or 32 where it interprets (`DeviceOptions::cpu_subgroup_size`) |

### Matrix units

`Tile` gives your own kernels the matrix units that `MatMul` uses. `Tile::shapes()` lists the
products that a device has instructions for. There may be none, and shapes need not be cubes.

| Device | Shapes (rows x inner x columns) |
|---|---|
| Metal | 8 x 8 x 8 of `f32`, and of `f16` with sums of `f16` or `f32` |
| Metal, from the M5 on, with macOS 26.2 or newer | Also 32 x 32 x 32 of `f16` with sums of `f16` or `f32`, and of `i8` and `u8` with sums of 32 bits, and 16 x 32 x 32 of `f32`. These are much faster |
| Vulkan | What the driver reports (`VK_KHR_cooperative_matrix`), of floats and 8-bit integers |
| HIP on AMD's gfx1200 and gfx1201 | 16 x 16 x 16 of `f16` with sums of `f32`, and of `i8` with sums of `i32` |
| CUDA from `sm_80` on | 16 x 16 x 8 of `f16` with sums of `f32`, and 16 x 32 x 8 of `i8` with sums of `i32` |
| CPU with AVX2 and FMA, or AArch64, or any that interprets | 12 x 64 x 32 and 8 x 64 x 16 of `f32`, and of `f16` with sums of `f32`. On Apple's systems first 32 x 64 x 64 of the same, which Accelerate computes |

Tiles are loaded fastest if the numbers that are multiplied with each other are neighbours in
memory. These are the rows of the left factor (`Tile::load`) and the columns of the right one
(`Tile::load_transposed`).

## The CPU backend

**Simple kernels are the fastest.** A kernel becomes a plain loop over all invocations of a row,
about as fast as one written by hand, if it has none of these:

- barriers, shared memory or subgroup operations,
- `Subgroup::lane()`,
- a `return` inside of a loop.

The first and last rounds may need extra work, because an index leaves its buffer or a `min`, `max`
or `if` handles the edge of a picture. They are separated from the rest, which does without. For all
other kernels, the lanes of a subgroup become lanes of the processor's vectors.

Mibri estimates what suits a kernel best: one invocation after the other, where most of the work is
reading from places all over memory, or several side by side, where each has to wait for its own
results. This also holds for kernels with `workgroup = 1`: with eight workgroups or more in a row, a
thread computes eight or sixteen of them at once.

**Memory access:**

- Memory that is read in the order of `Global::id().x` is much faster than memory that each lane
  reads from another place.
- Even distances are fine too: fields of structures, channels of pixels (`i * 4 + 2`), and pixels
  that share a colour with the next one (`x / 2 * 2`).
- A loop that fills a range with one byte, `for i in start..end { out[i] = byte; }`, can become a
  single fill for each lane. It needs a checked `u8` buffer, a `u32` index, a byte computed before
  the loop, and a precompiled or JIT kernel.

**Arithmetic:**

- Products of bytes (`dot4_signed`) are the fastest arithmetic of processors.
- Sums of integers in a loop inside of a kernel become vectors. Sums of floats only do so in
  [`Language::any_order`](kernels.md#sums-in-any-order), because their order matters otherwise. Use
  it for dot products, norms and averages: these can be eight times as fast.
- Dividing by a number that is the same for all invocations, as in `i / width` and `i % width`,
  costs about as much as a few multiplications.
- Limit a float with `clamp` before it becomes an integer, if you know its limits:
  `(x.clamp(0.0, 1.0) * 255.0) as u8` needs no further question.

**Counting.** Atomic additions and other changes to a buffer are fast if the kernel does nothing
else with the buffer and does not use what the operation gives, as in a histogram. Each thread then
counts in memory of its own, which is added up at the end. This needs a buffer of up to 65,536
elements of 32 bits, at least 16 invocations for each of them, and a kernel without pointers and
textures. Otherwise threads that change the same elements wait for each other, and more of them can
be slower than one.

**Interpreted kernels:** each operation is a step for 32 lanes at once. So the number of steps
matters, and that all lanes have something to do. Use workgroups of whole subgroups. For products
use `MatMul` or `Tile`, which are as fast as in compiled kernels.

### Threads

Workgroups are spread over threads, one for each core by default (`DeviceOptions::threads`).

- A dispatch starts on one thread. Others help only if the work lasts long enough for them, some ten
  microseconds each. Mibri estimates that from the last run of the kernel or from the first
  workgroups. So small dispatches cost little.
- Consecutive independent dispatches with one workgroup each can be shared among threads too. Mibri
  times a few first to decide how many threads to wake. A barrier ends such a row.
- Threads look for more work before they sleep, for a tenth of a millisecond at most, and shorter if
  work rarely followed that soon. A program that does a little sixty times a second does not keep
  processors awake in between.
- A thread that waits for results, as in `Fence::wait`, runs work that nobody has started yet,
  because that is faster than waking another thread. (A wait with a time limit does not.) It
  computes in the usual float mode there, and restores the thread's own mode afterwards.

## Measuring

```bash
cargo run --release -p benchmark
```

This measures all devices of the machine. Always use `--release`, because the kernels of the CPU
backend and the code that records kernels are part of your program.

**Measure after a second of work.** Graphics cards raise their clocks under load, and how soon
depends on the driver. In the first half second, the same card and kernel ran at 1.8 GHz through
Vulkan and at 3 GHz through HIP.

Arguments after `--` choose what is measured, as in `cargo run --release -p benchmark -- plans`:

| Argument | Measures |
|---|---|
| `basics` | Single kernels and algorithms on many numbers |
| `matrices` | Products of matrices |
| `triangles` | Drawing 200,000 triangles |
| `handwritten` | Kernels on one thread of a processor, compared with the same work written by hand in Rust. On x86-64, set `RUSTFLAGS="-Ctarget-feature=+avx2,+fma,+f16c"` for a fair comparison |
| `overhead` | Many small pieces of work: what Mibri itself costs |
| `plans` | Recording work each time, compared with replaying a plan |
| `workloads` | Alpha compositing and run-length coding, compared with simpler kernels, and 1,024 adjoining copies |
| `video` | Luma of a camera frame, and encoding of a screen update, at 1920 by 1080 |
| `precompiled`, `jit`, `interpreter` | Only this engine |

The environment variable `MIBRI_BACKEND` limits the benchmark to one backend. To compare the engines
of the CPU, use `MIBRI_BACKEND=cpu` with one of the last three arguments.

How the comparisons are made:

- `plans` runs 512 independent slices, each with two dependent dispatches of 64 invocations. It
  reports the median of 11 runs for each way, including submission and waiting. The cost of
  recording and scheduling the plan once is shown separately.
- `workloads` uses a mask of 4 MiB with runs of 1 to 64 bytes for run-length coding. Compositing is
  compared with a kernel for each channel, and run-length coding with a kernel for each byte. The
  copies have 4 KiB each.
- `video` compares the conversion of straight BGRA over white to luma with a handwritten kernel, and
  times a round trip with upload and readback separately. For the screen update, a rectangle of 256
  by 96 changes. The encoder stores the runs of the bitwise difference from the previous frame, and
  the decoder applies the difference again. Reading the number of runs between the two plans is not
  timed.
- `workloads` and `video` submit recorded plans and wait for them. They report the median and the
  95th percentile of 101 samples after ten warmups.
- All comparisons alternate between the ways, and check the results outside of the timed sections.
