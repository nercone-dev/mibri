# Mibri

A fast, high-performance, and versatile library for GPU-based image rendering and high-speed
parallel computation.

A kernel or shader is a Rust function in your program. Mibri compiles it for the device it runs on:
a CPU, or a GPU through Vulkan, CUDA, HIP (ROCm) or Metal. This happens while the program runs or,
with a build script, together with your program.

```rust
use mibri::prelude::*;

#[kernel]
fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let i = Global::id().x;
    y[i] = a * x[i] + y[i];
}

fn main() -> mibri::Result<()> {
    let device = Device::new()?; // the best device of this machine
    let x = device.buffer_from(&[1.0f32, 2.0, 3.0])?;
    let y = device.buffer_from(&[10.0f32, 20.0, 30.0])?;

    device.run(axpy(2.0, &x, &y), 3)?;
    assert_eq!(y.read()?, [12.0, 24.0, 36.0]);
    Ok(())
}
```

- **One source for every device.** Kernels, shaders, buffers, textures and queues work the same on
  every backend. Devices without rendering hardware of their own (CPU, CUDA and HIP) draw with a
  rasterizer that is written as Mibri kernels.
- **Nothing to install for building.** You need no SDK and no shader compiler. Mibri looks for
  drivers at run time, and a program that finds none runs on the CPU.
- **Kernels can be compiled ahead.** With [a few lines of a build
  script](https://github.com/nercone-dev/mibri/blob/main/docs/precompiling.md) they become machine
  code, SPIR-V, PTX or Metal libraries inside your program. This is recommended, above all for CPUs.
  Other kernels are compiled while the program runs, or interpreted on the CPU where a system does
  not allow that.
- **Safe by default.** Indices stay inside buffers, buffers live as long as work uses them, and
  commands wait for the ones they depend on.
- **Fast.** Kernels are compiled for the constants and types they are used with. Portable code can
  use matrix units (Apple GPUs, Vulkan cooperative matrices, AMD WMMA, NVIDIA MMA), subgroups, half
  floats, packed dot products and 64-bit atomics.
- **Reusable plans.** Record a sequence of kernels, copies and render passes once, and [run it
  again](https://github.com/nercone-dev/mibri/blob/main/docs/commands.md#reusable-plans) for each
  new input.
- **Algorithms included.** Reductions, running sums, sorting, matrix products, run-length coding,
  luma conversion and alpha compositing.

## Getting started

```bash
cargo add mibri
```

Mibri needs Rust 1.98 or newer.

- [docs/](https://github.com/nercone-dev/mibri/blob/main/docs/README.md) explains how to use Mibri.
  
- [examples/](https://github.com/nercone-dev/mibri/tree/main/examples) has a window with a triangle,
  and a benchmark of your devices whose kernels are compiled ahead.
- [.docs/](https://github.com/nercone-dev/mibri/blob/main/.docs/architecture.md) explains how Mibri
  works inside, and why.

## Backends

| Backend | Runs on | Needs at run time |
|---|---|---|
| CPU | Everything that Rust's standard library runs on, including 32-bit processors, watches and WebAssembly | Nothing |
| Metal | macOS, iOS, tvOS, visionOS, Mac Catalyst | Nothing |
| Vulkan | Linux, Windows, Android, BSDs and other Unix systems | A driver for Vulkan 1.3, or for 1.2 with some extensions |
| CUDA | Linux, Windows (64 bits) | NVIDIA's driver |
| HIP | Linux, Windows (64 bits) | ROCm's HIP runtime with HIPRTC |

[docs/platforms.md](https://github.com/nercone-dev/mibri/blob/main/docs/platforms.md) lists the
exact requirements, the hardware that was tested, and the differences between backends.

## Cargo features

All features are on by default.

| Feature | |
|---|---|
| `cpu`, `vulkan`, `cuda`, `hip`, `metal` | One backend each |
| `surface` | Showing pictures in windows |
| `jit` | Compiling kernels for CPUs while the program runs. This brings in Cranelift and its crates |

## License

MIT
