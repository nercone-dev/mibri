# Testing

`cargo test` runs every test on every device of the machine, and on processors that can both with machine code
and interpreted. `MIBRI_BACKEND` limits it to one backend.

| File | Subject |
|---|---|
| `tests/scalars.rs` | Arithmetic and conversions of every type, against Rust's own |
| `tests/compute.rs` | Control flow, workgroups, atomics, structures, queues, errors |
| `tests/textures.rs` | Formats, sampling, storage, handles |
| `tests/render.rs` | Coverage, interpolation, depth, blending, multisampling |
| `tests/algorithms.rs` | `mibri::algorithm`, against simple code on the host |
| `tests/language.rs` | What the macros make of Rust's syntax, and corners of the types |
| `tests/safety.rs` | Mistakes in safe code give errors or defined results |
| `tests/failures.rs` | Failures of the device reach the program |
| Documentation | Every example of `README.md` and `docs/` |

Tests state what the documentation or a specification promises (Rust's `as`, IEEE 754, the
rasterization rules of Vulkan), and not what a backend happens to do. Where a specification
leaves room, a test leaves it too.

`Devices::is_exact` marks llvmpipe, which breaks promises that Mibri makes: it rounds
`Fma` twice and flushes subnormal numbers.

## Machines

No single machine has all backends. A change of a translator or a backend has to be tested
on:

| Backend | Needs |
|---|---|
| Metal, CPU on AArch64 | A Mac |
| Vulkan, CPU on x86-64 | Linux with any GPU for Vulkan 1.3 (and once as 1.2, see backends.md). Install the validation layers: tests turn them on, and any message is a mistake to look into |
| HIP | An AMD GPU with ROCm |
| CUDA | An NVIDIA GPU, or an AMD GPU with [ZLUDA](https://github.com/vosen/ZLUDA) in `LD_LIBRARY_PATH` |

HIP takes minutes to compile the kernels of all tests. `MIBRI_TEST_CACHE=<directory>` keeps them for the
next run; the source is a part of the key, so that a change is never missed.

The shared CI runners have no such GPUs. They test the CPU backend, and what software
drivers offer.

Do not run the tests of HIP and of CUDA through ZLUDA at the same time. With some 18 processes on
one AMD GPU, about one run in ten stood still: ROCm 7.2 waited inside of `hipModuleLoadData` for
its own packet that clears the cache of code (`AqlQueue::ExecutePM4`), in every process at once.
Why is not known. One backend after the other was not seen to do it.

ZLUDA accepts PTX that NVIDIA refuses, so generated PTX should also go through NVIDIA's
`ptxas` (`ptxas --gpu-name sm_70`) for `sm_70` and a current architecture.

`cargo run --example window -- <backend> <frames>` checks windows, and
`cargo run --release --example benchmark` speed: all of it, or only `matrices` or `many` (small pieces of
work). `MIBRI_BACKEND` chooses the backend there, too.

## Other processors and systems

The CPU backend has to be tested where it is interpreted, too, above all with 32 bits, with the bytes of numbers
the other way round, and without atomic operations of 64 bits. On Linux with QEMU registered for foreign programs
(`binfmt_misc`), nothing else is needed for targets whose C library comes with Rust:

```bash
rustup target add armv7-unknown-linux-musleabihf
export CARGO_TARGET_ARMV7_UNKNOWN_LINUX_MUSLEABIHF_LINKER=rust-lld
export CARGO_TARGET_ARMV7_UNKNOWN_LINUX_MUSLEABIHF_RUSTFLAGS="-Ctarget-feature=+crt-static -Clink-self-contained=yes -Clinker-flavor=ld.lld"
cargo test --target armv7-unknown-linux-musleabihf --no-default-features --features cpu --tests
```

The same works for `i686-unknown-linux-musl`, `riscv64gc-unknown-linux-musl`, `powerpc64le-unknown-linux-musl` and
`loongarch64-unknown-linux-musl`. `s390x-unknown-linux-gnu` and `powerpc-unknown-linux-gnu` (big-endian) and
`armv5te-unknown-linux-gnueabi` need a C compiler for them, as Debian has, and `QEMU_LD_PREFIX`.

| System | How |
|---|---|
| Simulators of iOS, tvOS, watchOS, visionOS | `CARGO_TARGET_AARCH64_APPLE_IOS_SIM_RUNNER="xcrun simctl spawn <device>"`, and `cargo test --target aarch64-apple-ios-sim --tests` |
| Android | Push the test programs to `/data/local/tmp` with `adb` and run them there, with `TMPDIR` set to it |
| WebAssembly | `wasm32-wasip1` in Node.js (`node:wasi`). Tests that need threads or files fail |

32-bit programs run out of addresses when many tests open devices at the same time. Mesa's llvmpipe
then gives pointers that lead nowhere, and the program crashes: use `RUST_TEST_THREADS=2`.

Comparing the two ways of the CPU backend finds more than either alone: 15,000 random kernels with nested
loops, `break`, `return`, arrays and barriers gave the same results before the interpreter was first released.

## What was learned

- Validation layers that are not installed say nothing, and neither does Mibri. Look for them first
  (`vulkaninfo --summary`), or point `VK_LAYER_PATH` at some.
- The first run after a change of the MSL writer takes a hundred times as long: Metal keeps
  compiled shaders on disk.

- A test that computes its expected value with the library's own code finds nothing.
  References are written on the host, as simply as possible.
- Long chains of selections, each made of the one before, can keep Metal's compiler busy for ever.
  The sum over a subgroup with missing lanes was one of 32.
- Kernels that write a constant pass with broken indices. Results depend on the index.
- Rounding differs most in places nobody looks at: halves of `f16`, `f32` to `u64`, `-0.0`.
  `tests/scalars.rs` goes through such values for every pair of types.
