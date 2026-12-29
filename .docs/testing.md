# Testing

`cargo test` runs every test on every device of the machine. No single machine has all backends, so
a change has to run on several ([machines](#machines)). This page tells what the tests cover, how to
run them everywhere, and what else shows mistakes: [validation layers](#validation-layers), [random
kernels](#random-kernels), [Miri](#undefined-behaviour), and [comparing the code of two
versions](#showing-that-nothing-changed).

## The tests

Each file or directory in `tests/` is one test program, whose name `cargo test --test <name>` takes.
In a directory, `main.rs` has what the files beside it share.

| Program | Subject |
|---|---|
| `language/` | Kernels mean what the same Rust code means: control flow, functions, structures, constants, atomics, barriers, subgroups, and what the macros make of syntax |
| `scalars/` | Arithmetic, conversions and functions of every type, against Rust's own |
| `loops/` | Indices at and beyond the ends of buffers, in loops of every kind, and small workgroups. `nests.rs` has random loops inside of each other, against the interpreter, `proofs.rs` what decides whether a check is left out, and `sums.rs` what goes from round to round. After a change of `ir::loops`, break a condition there on purpose and see whether `proofs.rs` notices |
| `random/` | Random kernels, against a simple interpreter of the representation |
| `pointers.rs` | Pointers that kernels find in memory, and elements at any address |
| `tiles.rs` | Products of matrix units |
| `commands/` | Dispatches, copies, plans, the order of queues, and threads that wait |
| `textures/` | Formats, sampling, shapes and copies, against a reference on the host |
| `render/` | Coverage, depth, blending, draws, shaders and passes |
| `algorithms/` | `mibri::algorithm`, against simple code on the host |
| `safety/` | Mistakes in safe code give errors or defined results |
| `failures/` | Failures of the device reach the program, and devices that can do little are enough |
| `devices/` | Which engine a device takes, compiled kernels that are kept, and memory |
| `precompile.rs` | Kernels that are compiled ahead are the ones that devices ask for |

Further tests are beside the code that they are about, such as those of windows. The examples of
`README.md` and `docs/`, and what the macros refuse, are documentation tests
(`src/documentation.rs`).

`tests/common/` is shared by all programs. It opens the devices (`Devices`), and has random numbers,
directories, and the recording of kernels. The CPU is there up to four times: interpreting with 32
lanes and with 8, and with the JIT where that is possible, with 8 lanes and with 16. Each of these
devices may use only one engine (`Engines::only`), so that none hides the failure of another.

These variables change what is run:

| Variable | |
|---|---|
| `MIBRI_BACKEND` | Only this backend, also in the benchmark |
| `MIBRI_TEST_SEEDS=<first>,<count>` | Other random loops in `tests/loops/nests.rs` |
| `MIBRI_TEST_CACHE=<directory>` | Keeps kernels that HIP compiled for the next run. The source is a part of the key, so a change is never missed |
| `MIBRI_TEST_RECORD`, `MIBRI_TEST_KERNELS` | Used by `tests/precompiled.sh`, see below |

### Kernels that are compiled ahead

`tests/precompiled.sh` tests these, for the CPU and for GPUs. It notes the kernels of all tests
(`MIBRI_TEST_RECORD`), compiles them into the tests (`--cfg mibri_precompiled`), and runs these
again. Devices are then opened with `Engines::only(Engine::Precompiled)`, so that a kernel that is
not found fails.

A change of `RustWriter`, `lanes`, `vectors` or `scalar.rs` has to be tested this way: `cargo test`
alone does not compile what they give.

### Writing tests

Tests state what the documentation or a specification promises (Rust's `as`, IEEE 754, the
rasterization rules of Vulkan), and not what a backend happens to do. Where a specification leaves
room, a test leaves it too. `Devices::is_exact` is false for llvmpipe, which breaks promises that
Mibri makes: it rounds `Fma` twice, and flushes subnormal numbers.

- A test that computes its expected value with the library's own code finds nothing. References are
  written on the host, as simply as possible.
- Kernels that write a constant pass with broken indices. Results should depend on the index.
- Rounding differs most in places nobody looks at: halves of `f16`, `f32` to `u64`, `-0.0`.
  `tests/scalars/` goes through such values for every pair of types.
- Buffers need a guard on both sides. Without it, reading one element too many gives zero often
  enough to pass.

## Machines

A change of a translator or a backend has to be tested on:

| Backend | Needs |
|---|---|
| Metal, CPU on AArch64 | A Mac |
| Vulkan, CPU on x86-64 | Linux with any GPU for Vulkan 1.3, and once [as 1.2](backends/vulkan.md#devices-and-extensions). Install the validation layers |
| HIP | An AMD GPU with ROCm |
| CUDA | An NVIDIA GPU, or an AMD GPU with [ZLUDA](https://github.com/vosen/ZLUDA) in `LD_LIBRARY_PATH` |

The shared CI runners have no such GPUs. They test the CPU backend, and what software drivers offer.

**Vulkan without a GPU.** Mesa's lavapipe runs the tests in any container for Linux that has it:
`MIBRI_BACKEND=vulkan cargo test --tests`. It has four lanes, no `Fma` that rounds once and little
shared memory, and found mistakes that graphics cards hide.

**Metal.** The first run after a change of the MSL writer takes a hundred times as long, because
Metal keeps compiled shaders on disk.

**x86-64 without AVX2** needs a processor without it: `qemu-x86_64 -cpu Nehalem`.

**CUDA through ZLUDA.** Use v7-preview.27 or a newer one. Before, `threads_that_end_can_wait` ended
about every third run: ZLUDA looked at a thread-local variable of its own that was gone
([fixed](https://github.com/vosen/ZLUDA/commit/9a951904)). ZLUDA accepts PTX that NVIDIA refuses, so
generated PTX should also go through NVIDIA's `ptxas` (`ptxas --gpu-name sm_80`) for an old
and a current architecture. That of CUDA 13 knows none before `sm_75`. The tests write the PTX of all
their kernels into `MIBRI_TEST_RECORD`; one of them takes as much shared memory as the device says it
has, which is more with ZLUDA than NVIDIA allows.

### Few programs at once on an AMD GPU

HIP takes minutes to compile the kernels of all tests, so it is tempting to run much at once. Run at
most four test programs with HIP, and not together with those of CUDA through ZLUDA.

With some 18 processes on one GPU, about one run in ten stood still, and once with twelve of HIP
alone. ROCm 7.2 waited inside of `hipModuleLoadData` for its own packet that clears the cache of
code (`AqlQueue::ExecutePM4`), in every process at once. The GPU has too few queues for that: 4 for
kernels (`num_cp_queues` in `/sys/class/kfd/kfd/topology/nodes/1/properties`) and 16 for copies, and
one process of the tests takes up to 6 (`/sys/class/kfd/kfd/proc/<pid>/queues`). Beyond these the
scheduler in the GPU's firmware (MES) takes turns, and on `gfx1200` and `gfx1201` it may leave a
process without a turn for ever ([ROCm's report](https://github.com/ROCm/rocm-systems/issues/17484),
open in December 2026). The kernel's log says `No more SDMA queue to allocate (16 total queues)` at
such times. Mibri cannot do anything about it.

### Other processors and systems

The CPU backend has to be tested where it is interpreted, too, above all with 32 bits, with the
bytes of numbers the other way round, and without atomic operations of 64 bits. On Linux with QEMU
registered for foreign programs (`binfmt_misc`), nothing else is needed for targets whose C library
comes with Rust:

```bash
rustup target add armv7-unknown-linux-musleabihf
export CARGO_TARGET_ARMV7_UNKNOWN_LINUX_MUSLEABIHF_LINKER=rust-lld
export CARGO_TARGET_ARMV7_UNKNOWN_LINUX_MUSLEABIHF_RUSTFLAGS="-Ctarget-feature=+crt-static -Clink-self-contained=yes -Clinker-flavor=ld.lld"
cargo test --target armv7-unknown-linux-musleabihf --no-default-features --features cpu --tests
```

The same works for `i686-unknown-linux-musl`, `riscv64gc-unknown-linux-musl`,
`powerpc64le-unknown-linux-musl` and `loongarch64-unknown-linux-musl`. `s390x-unknown-linux-gnu` and
`powerpc-unknown-linux-gnu` (big-endian) and `armv5te-unknown-linux-gnueabi` need a C compiler for
them, as Debian has, and `QEMU_LD_PREFIX`.

| System | How |
|---|---|
| Simulators of iOS, tvOS, watchOS, visionOS | `CARGO_TARGET_AARCH64_APPLE_IOS_SIM_RUNNER="xcrun simctl spawn <device>"`, and `cargo test --target aarch64-apple-ios-sim --tests`. Kernels that were noted on the Mac suit them, too |
| Android | Push the test programs to `/data/local/tmp` with `adb` and run them there, with `TMPDIR` set to it |
| WebAssembly | `wasm32-wasip1` in Node.js (`node:wasi`). Tests that need threads or files fail |

32-bit programs run out of addresses when many tests open devices at the same time. Mesa's llvmpipe
then gives pointers that lead nowhere, and the program crashes: use `RUST_TEST_THREADS=2`.

### Windows

The tests in `src/backend/vulkan/surface/tests.rs` show pictures without a window
(`VK_EXT_headless_surface`, which Mesa's drivers have). `cargo test --lib` runs them with the
validation layers, whose messages only show with `-- --nocapture`.
`cargo run -p window -- <backend> <frames>` checks real windows.

## Validation layers

The tests turn Vulkan's layers on, and any message is a mistake to look into.

- Layers that are not installed say nothing, and neither does Mibri. Look for them first
  (`vulkaninfo --summary`), or point `VK_LAYER_PATH` at some.
- They stop at the first thing they do not know, so take new ones. Layers older than
  `VK_KHR_shader_fma` say of each kernel that it has an unknown capability, and nothing else.
- `VK_KHRONOS_VALIDATION_VALIDATE_SYNC=1` checks barriers, too. Layers from before October 2024 know
  no timeline semaphores there, and report every second queue as a race (`SYNC-HAZARD-*-RACING-*`).

**A run without messages needs a control.** The check of barriers does not see what kernels reach
through buffer addresses. Leave out `Command::Barrier` once: `algorithms` gives no message all the
same, but `commands`, `textures` and `render` give `SYNC-HAZARD-*`. If they do not, the layers do
not look at all. Barriers between kernels that only use buffers are covered by the results of the
tests alone.

**Metal has layers, too**, which the environment turns on: `MTL_DEBUG_LAYER=1`, with
`MTL_DEBUG_LAYER_ERROR_MODE=nslog` to go on after a message, and `MTL_SHADER_VALIDATION=1`. What
they say of unused bindings and of a depth state that is set twice is harmless. With the second one,
`tiles` seems to need too much memory for its workgroups, which it does not without.

## Random kernels

Comparing the engines of the CPU backend finds more than either alone, and a simple interpreter of
the representation finds what all of them have wrong. Before compiled kernels were first released,
about 1,200 random ones with nested loops, `break`, `return`, arrays, barriers and operations of
subgroups gave the same results on AArch64, AVX2 and SSE2, with 4 to 32 lanes. Later, 70,000 of all
types against the simple interpreter found one difference, and 1,200 on Metal two faults of Apple's
compiler.

**`tests/random/`** keeps this comparison: the same kernels in every run, 200 of each kind on the
CPU, and 20 where each has to be compiled by a driver or ahead. A failure names its seed. More seeds
are worth a run after a change of the optimizer or a translator: raise the numbers in
`Trial::run_all`. The interpreter (`Reference`) must not use Mibri's arithmetic. To see that it
notices mistakes, change one of its operations at a time, with a time limit for each run: a wrong
subtraction makes loops that never end.

It takes the remainder of floats from the kernel language. Like `Atan2` and `Exp`, `BinaryOp::Rem`
of floats is no operation of Vulkan and CUDA, and `Format::write` refuses it there. This test found
that Vulkan got the remainder of integers for it.

**`tests/loops/nests.rs`** does the same for loops, whose rearranging is the subject. The
interpreter is the measure, as it asks for each index and no loop is rearranged for it. Give other
seeds after a change of `ir::loops`:

```bash
MIBRI_BACKEND=cpu MIBRI_TEST_SEEDS=1000,20000 cargo test --release --test loops nests
```

**Take care on a GPU that shows a desktop.** Once three processes that ran 4,000 random kernels each
stopped an RX 9060 XT with RADV, and the driver had to reset it. No kernel was at fault: the same
version of Mibri ran the same 12,000 again in three processes, with RADV's cache of shaders and
without, and all gave the right results. The log of that day has `ring gfx_0.0.0 timeout` and
`MES(0) failed to respond to msg=REMOVE_QUEUE`: the scheduler in the GPU's firmware did not answer,
as in [ROCm's report](https://github.com/ROCm/rocm-systems/issues/17484). Why it did not is not
known. `amdgpu` resets the GPU after two seconds without progress (`lockup_timeout`).

## Showing that nothing changed

A restructuring should change no kernel, and that can be shown for all targets at once, without
their GPUs:

1. Replace the devices of `tests/common/` by an `IdleBackend` for the `Profile` of each target.
   Vulkan's has to be put together by hand, best one with everything and one with little. Wrap each
   in a `RecordingBackend` (both are in `backend::rehearsal`).
2. For each kernel that it sees, write `Format::write(kernel)` to a file named by its `Fingerprint`.
3. Let tests go on after a failed assertion, since nothing is computed.
4. Run the same tests on both versions, and compare the two directories.

This gives about 9,600 files and takes some seconds. The order in which a kernel is recorded is a
part of its fingerprint, so even one more constant shows. For processors `Format::write` gives the
Rust code, which says nothing about the JIT and the interpreter.

## Undefined behaviour

A test passes when the compiler happens to do what was meant. Whether it had to shows in
[Miri](https://github.com/rust-lang/miri), which runs a program step by step. It knows no driver, no
code that is made while the program runs, and no inline assembly, so take a target that Mibri has
none for. It needs no such machine:

```bash
export MIRIFLAGS="-Zmiri-disable-isolation -Zmiri-permissive-provenance -Zmiri-ignore-leaks" MIBRI_BACKEND=cpu
cargo +nightly miri test --target riscv64gc-unknown-linux-gnu --no-default-features --features cpu --test pointers
```

That is the interpreter. For kernels that are compiled ahead, note them first, and compile them into
the test:

```bash
MIBRI_TEST_RECORD=$PWD/target/kernels cargo test --test pointers
MIBRI_TEST_KERNELS=$PWD/target/kernels RUSTFLAGS="--cfg mibri_precompiled" cargo +nightly miri test --target riscv64gc-unknown-linux-gnu --no-default-features --features cpu --test pointers
```

Each takes some minutes. Both end with an error if addresses are read without `Anywhere`, while the
same tests pass without Miri. The second one says nothing of tiles, which compiled kernels only have
on some processors. They are moved by the same function in both.

## Measuring

`cargo run --release -p benchmark` measures every device under full load. Its arguments, and how to
read what it says, are in [the user documentation](../docs/performance.md#measuring). It also checks
results: run `workloads` and `video` after a change of image, compression or transfer code, as their
inputs are larger than those of the tests.

**A build script has to rehearse the same sizes as the run.** Kernels depend on sizes: many draws in
one pass are other kernels than one draw, for example. What the script did not see is missing, and
the JIT takes over without a word. Ask for `precompiled` alone to get an error instead.

**A fraction of a second is not enough for a GPU.** `Benchmark::time` takes the best of a third of a
second. An RX 9060 XT sorted 2^20 numbers in 1.3 ms there and in 0.47 in a longer run. So compare
old and new in turns, and look whether the kernels differ at all before you look for a reason
([below](#showing-that-nothing-changed)).

### Against code written by hand

Most of the benchmark compares kernels of Mibri with each other, which says nothing about both. Its
part `handwritten` has the same work as plain Rust, on one thread: that shows the code alone.
Compare with all threads next, as what threads take from each other shows only there: counting bytes
was fast with one and 85 times too slow with ten. For a GPU, compare with `Device::open_unchecked`,
which shows what checks cost, or with its own language. When you add a comparison, take care of
this:

- Build plain Rust for x86-64 with the features that Mibri uses (`avx2,fma,f16c`). Without,
  `mul_add` is a call of the C library, and everything looks fast beside it.
- A factor of zero in the source is removed together with the work. Pass it as an argument.
- A number of rounds that is a constant in one version has to be one in the other.
- Record a kernel some 20 times in a row for a GPU, so that starting and waiting does not count.

### Small programs

What a small program costs shows only when it does a little and then waits. Measure processor time
(`getrusage`) of a dispatch every few milliseconds, not only the time until it is done.

The time that a GPU works for one process is told by `accumulatedGPUTime` in
`ioreg -r -c AGXDeviceUserClient -l` on macOS, and by `drm-engine-gfx` in `/proc/<pid>/fdinfo/*` on
Linux, without special rights. The usage of the whole GPU says little: clocks go down when there is
little to do, so 1 % of work can look like 20.

Compare with a program that does the same with nothing but Metal or Vulkan, and run both in turns,
several times. A first series "showed" that an option of Metal's layers cost three quarters of the
usage. In turns there was no difference: something else had been drawn on the screen.

One small dispatch with HIP has two speeds. On an RX 9060 XT beside a Ryzen 9 5900XT a process got
either 0.012 ms or 0.022 ms, and kept that to its end. Which one it was depended on the half of the
processor that it ran on (`taskset -c 0-7,16-23` was mostly fast, the other half mostly slow), and
on the build: the same source gave the fast one in 15 of 24 runs with one codegen unit, and in 23 of
24 with four. So start many processes, in random order, and compare the least times. The median of a
few runs once "showed" that a version was half as fast.
