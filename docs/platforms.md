# Platforms

## What each backend needs

| Backend | Needs |
|---|---|
| CPU | Rust's standard library |
| Metal | macOS 15, iOS 18, tvOS 18 or visionOS 2, and a GPU with Metal 3 (M1, A14 and newer) |
| Vulkan | A driver for Vulkan 1.2 with buffer addresses, integers of 8, 16 and 64 bits, storage buffers of 8 and 16 bits, and floats that round to the nearest. No extension; to show windows, the ones of the window system |
| CUDA | A driver of NVIDIA and a GPU of Volta (compute capability 7.0) or newer. CUDA's toolkit is not needed |
| WebGPU | A browser with WebGPU, and [`mibri.js`](web.md). To wait as programs elsewhere do, JavaScript Promise Integration |
| HIP | `libamdhip64` and `libhiprtc` of ROCm 6 or 7. On Windows the same of the driver |

A backend whose driver is missing or too old lists no devices. On Apple's systems Vulkan is not
used.

## The three engines of the CPU backend

| | `Precompiled` | `JIT` | `Interpreter` |
|---|---|---|---|
| Which kernels | Those that a build script [found](precompiling.md) | All others, where this is possible | What is left |
| Where | Everywhere | The [processors below](#processors-with-the-jit), on systems that let programs make code, with the feature `jit` | Everywhere |
| Speed | That of Rust that is written by hand | The same to a third of it: one number at a time, without vectors | A tenth to a hundredth |

All of them give the same results.

### Processors with the JIT

| Processor | Needs | Systems |
|---|---|---|
| x86-64, and x86 with 32 bits | SSE4.1 and POPCNT: Intel's since 2008 (Atom since 2013), AMD's since 2011 | All |
| AArch64 | Nothing more | All |
| AArch32 | ARMv7-A with VFPv3, in a program for any 32-bit ARM | Linux and Android |
| RISC-V with 64 and 32 bits | The extensions M, A, F and D, in the program's target (as in `riscv64gc`) | Linux and Android |

More is used where a processor has it: NEON, divisions and the roundings of ARMv8 on AArch32, and Zba
and Zbb on RISC-V. On other processors, kernels that were not compiled ahead are interpreted.

Integers of 64 bits cost more where registers have 32: everything takes more instructions, and
quotients, and conversions from and to floats, call a function. Kernels that do with `u32` are faster
there. RISC-V with 32 bits has no atomic operations on 64 bits (`DeviceInfo::atomic64`).

Kernels that are compiled ahead use what the target of the program has. On x86 there is a copy for
AVX2 as well. Everywhere else, name what the processor has, as in
`RUSTFLAGS="-C target-cpu=cortex-a72"` or `"-C target-feature=+v"`.

### Where programs may make code

Only the JIT makes code while the program runs. iOS, tvOS, watchOS and visionOS allow no program to
do so, and hardened programs on other systems may not either: on macOS, a program with the hardened
runtime needs the entitlement `com.apple.security.cs.allow-jit`. Mibri notices when the system
refuses, and interprets.

## Where devices differ

Kernels give [the same bits](kernels.md#arithmetic) on every device, except for these:

| | |
|---|---|
| Which NaN an operation gives | Differs everywhere |
| Quotients and square roots of floats | Exact on CPU, CUDA and HIP. Metal, Vulkan and WebGPU may be wrong in the last places. RADV also gives zero for quotients by numbers near the largest one |
| Very small (subnormal) floats | Kept on CPU and HIP, and on Vulkan where the driver offers it (RADV does). Metal takes them for zero, and WebGPU may |

And in what they can do:

| | |
|---|---|
| `f64` | Not on Metal and WebGPU. On Vulkan where the device has it |
| Atomic operations on 64 bits | Not on Metal and WebGPU, and on processors not on RISC-V with 32 bits. On Vulkan where the device has them |
| Buffers of one kernel | 30 on Metal, 8 or more on WebGPU, 65,536 elsewhere |
| Arrays of one kernel | 64 KiB, and 8 KiB on WebGPU |

`DeviceInfo` says what a device has. A kernel that needs more is an `Error::Unavailable`.

`Matrix::product_in_any_order` is meant to differ: it uses whatever a device is fast with.

## Good to know

- **Kernels that run for seconds** are stopped by the drivers of some GPUs, since the screen waits
  for them (about 2 seconds with AMD's on Linux). The device counts as lost then. Divide long work
  into several runs.
- **Many invocations that change one element** with `atomic_add` on floats, or with
  `atomic_update`, wait for each other: a million of them take seconds on a GPU. Reduce with
  `Reduce`, or give parts of the work elements of their own.
- **HIP compiles slowly**: about 0.2 seconds for each kernel, when it is first used. [Compile them
  ahead](precompiling.md#kernels-for-gpus) for the GPUs that you expect.
- **HIP and many programs at once**: a GPU of AMD has few hardware queues, and with more than about
  four programs it can [stop until it is reset](https://github.com/ROCm/rocm-systems/issues/17484).
  Mibri uses one queue for each GPU and process.
- **HIP and the memory of other programs**: where one program makes and drops buffers of gigabytes
  many times in a second, the driver can lose the memory of other programs that use HIP: it is zero
  afterwards, without an error. A few lines of HIP without Mibri do the same (Linux 7.3 with an RX 9060
  XT). Buffers of the same program, and those of Vulkan, were not harmed. Keep large buffers and use
  them again, which is faster, too.
- **A lost device** stays lost with CUDA and HIP until the program ends. With Metal and Vulkan it can
  be opened again.

## What was tested

| Backend | Hardware | System |
|---|---|---|
| CPU (all engines), Metal | Apple M5 | macOS 27 |
| CPU (all engines) | Ryzen 9 5900XT, in programs with 64 and with 32 bits | Fedora 45 |
| CPU (all engines) | AArch32 and RISC-V with 64 bits, by QEMU only | Linux |
| CPU (JIT and interpreter) | RISC-V with 32 bits, by QEMU only | Linux |
| Vulkan | Radeon RX 9060 XT (RADV), and llvmpipe | Fedora 45, Mesa 26.3 |
| HIP | Radeon RX 9060 XT | ROCm 7.2 |
| WebGPU, and the CPU as WebAssembly | Apple M5 | macOS 27, Chromium 156; Firefox 162 without surfaces |
| CUDA | Radeon RX 9060 XT through [ZLUDA](https://github.com/vosen/ZLUDA) v7-preview.28; NVIDIA's own assembler takes the code | ROCm 7.2 |

What was only built, and never run: NVIDIA's own driver and hardware, Vulkan on Intel, NVIDIA and
phones, WebGPU in Safari and on GPUs that are not Apple's, everything on Windows and Android, and all other systems. Windows of the system were shown
on macOS only; Vulkan's were tested without a screen.
