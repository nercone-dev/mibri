# Testing

`cargo test` runs every test on every device of the machine. `MIBRI_BACKEND` limits it to one backend. The CPU
is there up to three times: interpreting with 32 lanes and with 8, and with `jit` where that is possible. Each of these devices
may use only one engine (`Engines::only`), so that none hides the failure of another.

`tests/precompiled.sh` tests kernels that are compiled ahead, for the CPU and for GPUs: it notes the kernels of
all tests (`MIBRI_TEST_RECORD`), compiles them into the tests (`--cfg mibri_precompiled`), and runs these again. Devices are
then opened with `Engines::only(Engine::Precompiled)`, so that a kernel that is not found fails. A change of `RustWriter`, `lanes`,
`vectors` or `scalar.rs` has to be tested this way: `cargo test` alone does not compile what they give.

| File | Subject |
|---|---|
| `tests/scalars/` | Arithmetic and conversions of every type, against Rust's own |
| `tests/compute.rs` | Control flow, workgroups, atomics, structures, errors |
| `tests/queues.rs` | Order and concurrency of work, and threads that wait for it |
| `tests/plans.rs` | Cross-queue waits, simultaneous submissions, replay of kernels, scans, transfers and render passes |
| `tests/loops.rs` | Indices at and beyond the ends of buffers, in loops of every kind, and small workgroups |
| `tests/nests.rs` | Random loops inside of each other, against the interpreter. `MIBRI_TEST_SEEDS=<first>,<count>` tries others |
| `tests/textures.rs` | Formats, sampling, storage, handles |
| `tests/render/` | Coverage, interpolation, depth, blending, multisampling |
| `tests/algorithms.rs` | `mibri::algorithm`, against simple code on the host |
| `tests/language.rs` | What the macros make of Rust's syntax, and corners of the types |
| `tests/safety.rs` | Mistakes in safe code give errors or defined results |
| `tests/failures.rs` | Failures of the device reach the program |
| `tests/engines.rs` | Which engine a device takes, and that it takes no other |
| `tests/precompile.rs` | Build scripts find the kernels that devices ask for |
| `tests/pointers.rs` | Pointers of processors that lead to any address |
| `tests/random/` | Random kernels, against a simple interpreter of the representation |
| Documentation | Every example of `README.md` and `docs/` |

Each file or directory here is one test program, whose name `cargo test --test <name>` takes. In a directory, `main.rs` has what the
files beside it share. `tests/common` opens the devices for all of them.

Tests state what the documentation or a specification promises (Rust's `as`, IEEE 754, the
rasterization rules of Vulkan), and not what a backend happens to do. Where a specification
leaves room, a test leaves it too.

`Devices::is_exact` marks llvmpipe, which breaks promises that Mibri makes: it rounds
`Fma` twice and flushes subnormal numbers.

Run `cargo run --release -p benchmark -- workloads` and
`cargo run --release -p benchmark -- video` to check image, compression
and transfer paths on larger inputs. The frame delta includes very long
runs next to many single-byte runs. See [the measurement notes](../docs/performance.md#measuring).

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

Do not run the tests of HIP and of CUDA through ZLUDA at the same time, and run at most four test programs with HIP. With some 18 processes on
one AMD GPU, about one run in ten stood still: ROCm 7.2 waited inside of `hipModuleLoadData` for
its own packet that clears the cache of code (`AqlQueue::ExecutePM4`), in every process at once. Twelve processes of HIP alone did it once, too.
The GPU has too few queues for that: 4 for kernels (`num_cp_queues` in `/sys/class/kfd/kfd/topology/nodes/1/properties`) and 16 for copies, and one process of
the tests takes up to 6 (`/sys/class/kfd/kfd/proc/<pid>/queues`). Beyond these the scheduler in the GPU's firmware (MES) takes turns, and on `gfx1200` and `gfx1201` it may leave a process
without a turn for ever ([ROCm's report](https://github.com/ROCm/rocm-systems/issues/17484), open in December 2026). The kernel's log
says `No more SDMA queue to allocate (16 total queues)` at such times. Mibri cannot do anything about it.

ZLUDA accepts PTX that NVIDIA refuses, so generated PTX should also go through NVIDIA's
`ptxas` (`ptxas --gpu-name sm_70`) for `sm_70` and a current architecture.

The tests in `src/backend/vulkan/surface.rs` show pictures without a window (`VK_EXT_headless_surface`, which Mesa's drivers have). `cargo test --lib` runs them
with the validation layers, whose messages only show with `-- --nocapture`. `cargo run -p window -- <backend> <frames>` checks real windows, and
`cargo run --release -p benchmark` speed: all of it, or only `basics`, `workloads`, `video`, `matrices`, `many` (small pieces of work), `plans` (recording and replay) or `triangles`. `MIBRI_BACKEND` chooses the backend there, too.

The version for x86-64 without AVX2 needs a processor without it: `qemu-x86_64 -cpu Nehalem`.

Use v7-preview.27 of ZLUDA or a newer one. Before, `threads_that_end_can_wait` ended about every third run: ZLUDA looked at a thread-local
variable of its own that was gone ([fixed](https://github.com/vosen/ZLUDA/commit/9a951904)).

Without a GPU, Mesa's lavapipe runs the tests of Vulkan in any container for Linux that has it: `MIBRI_BACKEND=vulkan cargo test --tests`. It has four
lanes, no `Fma` that rounds once and little shared memory, and found mistakes that graphics cards hide.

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
| Simulators of iOS, tvOS, watchOS, visionOS | (Kernels that were noted on the Mac suit them, too.) `CARGO_TARGET_AARCH64_APPLE_IOS_SIM_RUNNER="xcrun simctl spawn <device>"`, and `cargo test --target aarch64-apple-ios-sim --tests` |
| Android | Push the test programs to `/data/local/tmp` with `adb` and run them there, with `TMPDIR` set to it |
| WebAssembly | `wasm32-wasip1` in Node.js (`node:wasi`). Tests that need threads or files fail |

Validation layers stop at the first thing they do not know, so take new ones. Layers older than `VK_KHR_shader_fma` say of each kernel
that it has an unknown capability, and nothing else. Set `VK_KHRONOS_VALIDATION_VALIDATE_SYNC=1` to have barriers checked, too. Layers from before October 2024
know no timeline semaphores there, and report every second queue as a race (`SYNC-HAZARD-*-RACING-*`). To see that the layers
look at all, leave out `Command::Barrier` once: that gives `SYNC-HAZARD-WRITE-AFTER-WRITE`.

32-bit programs run out of addresses when many tests open devices at the same time. Mesa's llvmpipe
then gives pointers that lead nowhere, and the program crashes: use `RUST_TEST_THREADS=2`.

Comparing the engines of the CPU backend finds more than either alone. Random kernels with nested
loops, `break`, `return`, arrays, barriers and operations of subgroups (about 1,200, with 4 to 32 lanes, on AArch64, AVX2 and
SSE2) gave the same results before compiled kernels were first released. Later 70,000 of all types against a simple
interpreter of the representation found one difference, and 1,200 on Metal two faults of Apple's compiler.

Take care with random kernels on a GPU that shows a desktop. Once three processes that ran 4,000 kernels each stopped an RX 9060 XT with RADV,
and the driver had to reset it. No kernel was at fault. The same version of Mibri ran the same 12,000 again in three processes, with RADV's cache of shaders and without,
and all gave the right results. The log of that day has `ring gfx_0.0.0 timeout` and `MES(0) failed to respond to msg=REMOVE_QUEUE`: the scheduler in the GPU's firmware
did not answer, as in [ROCm's report](https://github.com/ROCm/rocm-systems/issues/17484). Why it did not is not known. `amdgpu` resets the GPU after two seconds without
progress (`lockup_timeout`).

`tests/random` keeps such a comparison: the same kernels in every run, 200 of each kind on the CPU, and only 20 on a GPU, where
each has to be compiled. A failure names its seed. More seeds are worth a run after a change of the optimizer or a translator: raise the
numbers in `Trial::run_all`. Its interpreter must not use Mibri's arithmetic. To see that it notices mistakes, change one operation of
the interpreter at a time, with a time limit for each run: a wrong subtraction makes loops that never end.

It takes the remainder of floats from the kernel language: like `Atan2` and `Exp`, `BinaryOp::Rem` of floats is no operation of
Vulkan and CUDA, and `Format::write` refuses it there. This test found that Vulkan got the remainder of integers for it instead.

## Undefined behaviour

A test passes when the compiler happens to do what was meant. Whether it had to shows in [Miri](https://github.com/rust-lang/miri), which
runs a program step by step. It knows no driver, no code that is made while the program runs, and no inline assembly, so take a
target that Mibri has none for. It needs no such machine:

```bash
export MIRIFLAGS="-Zmiri-disable-isolation -Zmiri-permissive-provenance -Zmiri-ignore-leaks" MIBRI_BACKEND=cpu
cargo +nightly miri test --target riscv64gc-unknown-linux-gnu --no-default-features --features cpu --test pointers
```

That is the interpreter. For kernels that are compiled ahead, note them first, and compile them into the test:

```bash
MIBRI_TEST_RECORD=$PWD/target/kernels cargo test --test pointers
MIBRI_TEST_KERNELS=$PWD/target/kernels RUSTFLAGS="--cfg mibri_precompiled" cargo +nightly miri test --target riscv64gc-unknown-linux-gnu --no-default-features --features cpu --test pointers
```

Each takes some minutes. Both ended with an error before addresses were read as `Anywhere`, while the same tests passed without Miri. The second
one says nothing of tiles, which compiled kernels only have on some processors. They are moved by the same function in both.

## Comparing with code written by hand

The benchmark compares kernels of Mibri with each other, which says nothing about both. Write the same work as plain Rust
with threads, or in the language of the GPU, and compare on one thread first: that shows the code alone. What to take care of:

- Build plain Rust for x86-64 with the features that Mibri uses (`avx2,fma,f16c`). Without, `mul_add` is a call of the C library,
  and everything looks fast beside it.
- A factor of zero in the source is removed together with the work. Pass it as an argument.
- A number of rounds that is a constant in one version has to be one in the other.
- Record a kernel some 20 times in a row for a GPU, so that starting and waiting does not count.

## Measuring small programs

The benchmark measures devices under full load. What a small program costs shows only when it does a little and then waits: measure processor time
(`getrusage`) of a dispatch every few milliseconds, not only the time until it is done. The time that a GPU works for one process is told by
`accumulatedGPUTime` in `ioreg -r -c AGXDeviceUserClient -l` on macOS, and by `drm-engine-gfx` in `/proc/<pid>/fdinfo/*` on Linux, without special rights. The
usage of the whole GPU says little: clocks go down when there is little to do, so 1 % of work can look like 20.

Compare with a program that does the same with nothing but Metal or Vulkan, and run both in turns, several times. A first series
"showed" that an option of Metal's layers cost three quarters of the usage. In turns there was no difference: something else had been drawn on the screen.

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
  `tests/scalars` goes through such values for every pair of types.
