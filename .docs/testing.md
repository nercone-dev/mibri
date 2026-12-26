# Testing

`cargo test` runs every test on every device of the machine. `MIBRI_BACKEND` limits it to
one backend.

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
| Vulkan, CPU on x86-64 | Linux with any GPU for Vulkan 1.3. Install the validation layers: tests turn them on, and any message is a mistake to look into |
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
