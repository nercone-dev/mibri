# Platforms

## What each backend needs

| Backend | Needs |
|---|---|
| Metal | macOS 15, iOS 18, tvOS 18, visionOS 2 or Mac Catalyst 18, and a GPU of the Apple7 family (M1, A14) or newer |
| Vulkan | Version 1.3, or 1.2 with the extensions below; buffer addresses, 64-bit integers, descriptor indexing and subgroup operations |
| CUDA | A driver of NVIDIA, and a GPU of Volta (`sm_70`) or newer. CUDA's own toolkit is not needed |
| HIP | `libamdhip64` and `libhiprtc` of ROCm 6 or newer. On Windows the same of the driver, such as `amdhip64_6.dll` with `hiprtc0602.dll` |
| CPU | Rust's standard library |

A backend whose driver is missing or too old lists no devices. On Apple systems Vulkan is not used.

With Vulkan 1.2 a device needs `VK_KHR_synchronization2`, `VK_KHR_dynamic_rendering`,
`VK_EXT_subgroup_size_control` and `VK_EXT_shader_demote_to_helper_invocation`. [Matrix
units](performance.md#matrix-units) (`Tile`) are used from 1.3 on.

## The three engines of the CPU backend

[devices.md](devices.md#engines-how-kernels-run) says how to choose among the engines.

| | `Precompiled` | `JIT` | `Interpreter` |
|---|---|---|---|
| Which kernels | Those that a build script [found](precompiling.md) | All others, where this is possible | What is left |
| Where | Everywhere | x86-64 with SSE4.2 and AArch64, on Linux, Android, Windows, macOS, FreeBSD, NetBSD, OpenBSD and illumos, with the feature `jit` | Everywhere |
| Speed compared with `Precompiled`, on an M5 | | The same to half, for most kernels, and a tenth where bytes are all that is computed with | A quarter to a hundredth, and the same for products of large matrices |
| Lanes of a subgroup | 8 | 8 | 32, or 8 if kernels were compiled with the program |
| Vectors | On x86-64 AVX2 with FMA and F16C where the processor has them. Elsewhere what every processor of the architecture has | 128 bits | |

The results of the engines are the same, except for the last bits of:

- `sin`, `exp` and similar functions,
- sums of products, where not every engine has an instruction that rounds once,
- running sums of `f64` in subgroups.

### Where the JIT cannot run

Only the JIT makes code while the program runs.

- iOS, tvOS, watchOS and visionOS allow no program to do so. Hardened or sandboxed programs on other
  systems may not either. Mibri tries once, and interprets if the system refuses.
- On macOS, a program with the hardened runtime needs the entitlement
  `com.apple.security.cs.allow-jit` for the JIT. Apple asks for the hardened runtime to notarize a
  program.
- The JIT leaves a kernel to the interpreter if it would take long to compile (some thousands of
  operations with many barriers or branches) or needs more than 64 KiB of stack.

### Threads, stack and address space

- Where a program cannot start threads, as on `wasm32-unknown-unknown` and `wasm32-wasip1`, work is
  done when it is submitted, by the thread that submits it. Kernels that were compiled with the
  program, but without optimization, may then need megabytes of its stack.
- With little stack or address space, use fewer threads (`DeviceOptions::threads`).
- A 32-bit program can hold a few GiB in all, whatever `Device::memory` says about the machine.

## What was tested

Every test ran on all of these. On the first five lines, the tests also ran with kernels that were
compiled ahead.

| Backend | Hardware | System |
|---|---|---|
| Metal, CPU | Apple M5 | macOS 27 |
| CPU | Apple M5 | Simulators of iOS, tvOS, watchOS and visionOS 27 |
| Vulkan | Radeon RX 9060 XT with RADV; Mesa's llvmpipe | Fedora 45, programs with 64 bits (also as Vulkan 1.2 with extensions) and with 32 |
| HIP | Radeon RX 9060 XT | ROCm 7.2 |
| CUDA | Radeon RX 9060 XT through ZLUDA | ROCm 7.2 |
| CPU | Ryzen 9 5900XT | Fedora 45, programs with 64 and 32 bits |
| CPU | Emulated: Armv5, Armv7, RISC-V (RV64GC), PowerPC with 32 and 64 bits, LoongArch and s390x | Linux, in QEMU |

What was tested only in part, or not at all:

- **NVIDIA:** Mibri has not run on NVIDIA's own hardware and driver yet. The CUDA backend was tested
  through [ZLUDA](https://github.com/vosen/ZLUDA) (v7-preview.28), and its programs were given to
  NVIDIA's own assembler. If you use ZLUDA, take that version or a newer one. Before v7-preview.27,
  it ended the program if a thread waited for a device while its thread-local variables were
  dropped.
- **HIP on Windows** has not run. The names of its libraries there are those of AMD's build scripts.
- **Android** ran in its emulator only. The CPU backend passes every test there. The emulator's
  Vulkan driver works on top of another one that ignores requests for exact arithmetic, so some
  tests of rounding fail.
- **WebAssembly** (`wasm32-wasip1`) ran in Node.js, without the tests that need threads or files.
- **Windows, FreeBSD, NetBSD, illumos, OpenHarmony and Apple's own devices other than the Mac:**
  only the build was checked by hand. (Windows also runs the CPU's tests before each release.)
- **Simulators of Apple's systems** offer no GPU that Mibri can use. They run on the CPU.
- **Metal libraries that are compiled ahead** (`Profile::metal` with Xcode's Metal Toolchain) ran on
  the Mac, with and without matrix units.

## Differences

These differences between devices remain although the source is the same.

**Numbers**

| | |
|---|---|
| `f64` | Not on Metal |
| `f16` arithmetic | Done with 32 bits on CPU and CUDA, and on Vulkan devices without `shaderFloat16` |
| `f64` to `f16` | Rounded twice on Vulkan devices without `shaderFloat16` |
| Subnormal `f32` | Metal and Vulkan devices may take them for zero. So do atomic sums in buffers with CUDA |
| Division of floats | Vulkan devices may be wrong in the last two bits |
| `mul_add` | Vulkan devices without `VK_KHR_shader_fma` may round twice |
| Accuracy of `sin`, `exp`, ... | Differs in the last bits |
| `Subgroup::min` and `max` of nothing but NaN | NaN, but an infinity on some Vulkan devices |
| Byte order in textures and buffers | That of the host |

**Kernels**

| | |
|---|---|
| Order of invocations | Undefined, and really different |
| 64-bit atomics | See `DeviceInfo::atomic64`. Not on processors without such operations, as Armv5 and 32-bit PowerPC |
| Structures with 8-byte fields | On 32-bit x86, `#[derive(KernelType)]` refuses those whose `u64` or `f64` lies at an odd multiple of four bytes, which no device could read. Put large fields first |
| `Dispatch::Indirect` | On CUDA and HIP the submitting thread waits for the work before it, because these interfaces have no such dispatch |

**Rendering**

| | |
|---|---|
| Rendering | In hardware on Metal and Vulkan, by kernels on CPU, CUDA and HIP. Pixels at the very edge of a triangle can differ |
| Draws that a buffer describes | On Metal, and on Vulkan devices with `drawIndirectFirstInstance` (`DeviceInfo::indirect_draws`) |
| Corners of cube textures | With linear filtering CPU, CUDA and HIP take the mean of the three faces, as Vulkan recommends. Metal and Vulkan do what the hardware does |

**Failures**

| | |
|---|---|
| Work after a lost device | CUDA, HIP and Metal refuse all later work of the process. With Vulkan the device can be opened again |

## Limits of single backends



**Vulkan**

- Do not copy from a render target on one queue while another queue samples it, unless the device
  has `VK_KHR_unified_image_layouts`.
- Devices without `fullDrawIndexUint32`, which are rare, only draw vertices whose indices are below
  2^24.

**HIP**

- Do not run many programs at once on one GPU. One of AMD's GPUs has 4 queues for kernels and 16 for
  copies, and each process takes up to 6 of them. Beyond that, the GPU's own scheduler takes turns,
  and on the RX 9000 series it may leave a process [without its turn for
  ever](https://github.com/ROCm/rocm-systems/issues/17484). ROCm's variable `GPU_MAX_HW_QUEUES=1`
  makes a process take fewer.
- Let kernels count in memory of the device, and copy the result. Atomic operations on memory of the
  host (`HostWrite`, `HostRead`) need a computer whose PCIe slots pass them on. Those slots know no
  sums of `f32`, differences, minimum or maximum. GPUs before the RX 9000 leave out what is not
  possible, without an error.
