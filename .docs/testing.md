# Testing

## The tests

| File | What it checks |
|---|---|
| `tests/language.rs`, `tests/manual.rs` | The kernel language: what the macros make of Rust, and kernels built without them |
| `tests/math.rs` | The functions of floats, against Rust's standard library, in units of the last place |
| `tests/images.rs` | Pictures as arguments of kernels |
| `tests/random.rs` | Random kernels on the tested device, against the reference |
| `tests/operations.rs` | Every operation on the tested device, against its definition: with operands that are loaded, known, made of other types, or given by another operation |
| `tests/devices.rs` | What every device promises: grids, buffers, slices, the order of work, threads, contention, errors |
| `tests/algorithms.rs` | Every algorithm, against what its documentation says step by step |
| `tests/rust.rs`, `tests/safety.rs`, `tests/loops.rs` | What kernels have in common with Rust; that nothing reaches foreign memory; loops that were divided |
| `tests/surface.rs` | Pictures in windows, with a window that is a list of pictures |
| `tests/render.rs` | Triangles, against a rasterizer in plain Rust that follows the documentation |
| `tests/jit.rs`, `tests/metal.rs`, `tests/vulkan.rs`, `tests/stream.rs`, `tests/ptx.rs`, `tests/c.rs` | What is one engine's or backend's own |
| `tests/wgsl.rs`, `tests/webgpu.rs` | The translator to WGSL, and what is WebGPU's own |
| `tests/web/` | A page that runs the tests in a browser |
| `tests/precompiled/` | A crate with a build script: kernels that are compiled with the program |
| `docs/*.md` | Every example, as a doc test (`src/documentation.rs`) |

Tests are written from what the documentation promises, not from what the code does.

## Random kernels

`tests/common/random.rs` makes a kernel from a seed: operations of every type, conversions,
branches and loops that carry variables, arrays, atomic operations, and indices that go in steps
with loops and reach beyond their buffers. Each buffer is a part of a larger one, with elements
around it that are not zero: reading them, or writing them, changes the results.

The tested device is compared with the reference (`Devices::reference`): the processor with the
interpreter alone, which computes with the definition of every operation (`ir::Arithmetic`), runs
kernels whose loops are not divided, and gets them recorded without the simplifications of the
builder (`Builder::plainly`). So one comparison covers the builder, the passes and the engine.

```bash
MIBRI_SEEDS=0..50000 cargo test --release --test random
```

```bash
MIBRI_SHOW=17 cargo test --test random show_a_kernel -- --nocapture
```

The second prints the kernel of a seed as Rust, to look at.

## Devices

Tests run on the device that `Device::new` opens, so `MIBRI_BACKEND` chooses the backend:

```bash
MIBRI_BACKEND=metal cargo test --features metal
```

Engines of the processor are chosen in the tests themselves (`Devices::processor`), or for the
tested device with `MIBRI_ENGINE=jit` or `interpreter`.

Vulkan opens its first device, and lists hardware before software. To test another driver, let
the loader see it alone. Mesa's llvmpipe:

```bash
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json MIBRI_BACKEND=vulkan cargo test --features vulkan
```

`tests/vulkan.rs` runs random kernels and the work of a queue with the validation layer, where it
is installed. To see that the layer listens, make a mistake on purpose (an access flag that the
stages of the barrier in `backend/vulkan/queue.rs` do not have): these tests have to fail then.

Kernels that are compiled ahead to machine code for a GPU of AMD are tested where ROCm is installed:

```bash
MIBRI_HIP=gfx1200 cargo test --release -p mibri-precompiled-tests
```

CUDA runs on a GPU of AMD with [ZLUDA](https://github.com/vosen/ZLUDA), whose `libcuda.so` has to be
found first:

```bash
LD_LIBRARY_PATH=/path/to/zluda MIBRI_BACKEND=cuda cargo test --release --features cuda
```

**HIP: two processes at once, and no more, and none of CUDA beside them.** Cargo runs test programs
one after the other, which is fine. With more than about four processes the GPU can hang until the
machine is reset ([ROCm issue 17484](https://github.com/ROCm/rocm-systems/issues/17484)). Give tests a
time limit that kills them, and leave no process behind.

**Run `tests/stream.rs` alone.** One of its tests makes and drops buffers of gigabytes. While it did,
buffers of a test program beside it became zero, and two of that program's tests failed. The driver
does this to any program that uses HIP: one that holds 64 buffers and one that calls `hipMalloc` and
`hipFree` with 2 GB in a loop are enough to see it.

**WebGPU** is tested in a browser. This builds the tests for WebAssembly and serves a page that runs them,
each in an instance of its own; its results are printed in the terminal:

```bash
node tests/web/serve.mjs
```

Then open `http://localhost:8087/`. Several pages can share the work, and set variables:
`/?operations`, `/?random&MIBRI_SEEDS=0..500`. With `--stay` the server goes on after the first page, and
`--debug` builds faster. Test with two browsers: Chromium and Firefox translate WGSL with different
compilers, and each found faults that the other did not. Firefox gives no GPU when it runs headless.

Keep work for a GPU short. One batch that takes more than about two seconds is thrown away by
the driver of an RX 9060 XT, together with the work of other programs
([vulkan.md](vulkan.md#faults-of-drivers)).

## Processors that are not there

The machines of the JIT run on other processors through QEMU, and programs for x86 with 32 bits on
every x86-64 with Linux. With musl, `rust-lld` links them on any system, without a C compiler:

```bash
CARGO_TARGET_ARMV7_UNKNOWN_LINUX_MUSLEABIHF_LINKER=rust-lld RUSTFLAGS="-C target-feature=+crt-static -C link-self-contained=yes" cargo test --release --no-run --target armv7-unknown-linux-musleabihf
```

The same works for `i686-unknown-linux-musl` and `riscv64gc-unknown-linux-musl`. Docker Desktop runs
the programs in any container of Linux; elsewhere, use `qemu-arm` and `qemu-riscv64`.

`MIBRI_ENGINE=jit` makes every kernel that the JIT refuses an error. `QEMU_CPU` chooses the processor.
Run `operations`, `random` and `jit` with each of these, as the machines write other instructions for
them:

| Target | `QEMU_CPU` | |
|---|---|---|
| ARM | `max` | ARMv8: NEON, divisions, roundings |
| | `cortex-a15` | NEON and divisions |
| | `cortex-a8` | NEON alone |
| | `cortex-a9,neon=off,vfp-d32=off` | Neither |
| RISC-V | `max` | Zba and Zbb |
| | `rv64,zba=off,zbb=off` | Neither |

**RISC-V with 32 bits** has no standard library of Rust to download. Build it (`cargo +nightly -Zbuild-std`,
target `riscv32gc-unknown-linux-musl`) against a musl and an LLVM libunwind that clang compiled for
`--target=riscv32-linux-musl -march=rv32gc -mabi=ilp32d`, and run the programs with `qemu-riscv32`.

QEMU shows whether results are right, and hardly how fast code is: it translates instructions of
vectors and of floats to slower ones. It also forgives what processors do not, as caches that were not
renewed.

## After a change to `ir::Loops` or `ir::Checks`

These decide whether safe code can reach memory that is not its own. Tests alone have missed such
mistakes before. After a change:

- Run the random kernels with many seeds, on a device whose loops are divided.
- Break the proof on purpose (make the middle one round longer, drop a lower limit) and see that
  the tests fail.
- Have someone else attack it: indices near 2^31 and 2^32, buffers of more than 2^31 elements,
  steps that wrap, values that only look fixed.
