# Mibri

A library for running parallel work efficiently on the cores of CPUs and on GPUs.

A kernel is a Rust function in your program. Mibri runs it once for each position of a grid, on
all cores of the CPU or on a GPU through Metal, Vulkan, CUDA, HIP (ROCm) or,
in a browser, WebGPU.

```rust
use mibri::prelude::*;

#[kernel]
fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let i = Grid::id().x;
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

- **One source for every device.** Kernels, buffers and pictures work the same on every backend,
  and give the same results: arithmetic is defined to the bit, also for `sin` and its kin.
- **No dependencies, and nothing to install for building.** Mibri looks for drivers when the
  program runs, and a program that finds none runs on the CPU.
- **Three ways to run a kernel**, of which a device takes the first that works: compiled together
  with your program by [a few lines of a build
  script](https://github.com/nercone-dev/mibri/blob/main/docs/precompiling.md) (recommended),
  compiled when it is first used, or interpreted where a system lets no program make code.
- **As fast as code written by hand.** On a processor, a kernel that is compiled with the program
  is a loop that the compiler makes vectors of, on every core.
- **Safe by default.** Indices stay inside of buffers, and buffers live as long as work uses them.
- **General.** A kernel is a sequential program with loops, branches, arrays, structures and atomic
  operations. Reductions, sorting, matrix products and a rasterizer are built from kernels, and
  so can be what your program needs.

## Getting started

```bash
cargo add mibri
```

Mibri needs Rust 1.98 or newer.

- [docs/](https://github.com/nercone-dev/mibri/blob/main/docs/README.md) explains how to use Mibri.
- [examples/](https://github.com/nercone-dev/mibri/tree/main/examples) has a benchmark of your
  devices whose kernels are compiled ahead, and a turning triangle in a window.
- [.docs/](https://github.com/nercone-dev/mibri/blob/main/.docs/architecture.md) explains how Mibri
  works inside, and why.

## Backends

| Backend | Runs on | Needs at run time |
|---|---|---|
| CPU | Everything that Rust's standard library runs on | Nothing |
| Metal | macOS, iOS, tvOS, visionOS | Nothing |
| Vulkan | Linux, Windows, Android, BSDs | A driver for Vulkan 1.2 or newer |
| CUDA | Linux, Windows (64 bits) | NVIDIA's driver |
| HIP | Linux, Windows (64 bits) | ROCm's HIP runtime |
| WebGPU | Browsers, as WebAssembly | [A module in JavaScript](https://github.com/nercone-dev/mibri/blob/main/docs/web.md), which comes with Mibri |

[docs/platforms.md](https://github.com/nercone-dev/mibri/blob/main/docs/platforms.md) lists the
exact requirements, the hardware that was tested, and the differences between backends.

## Cargo features

All features but `webgpu` are on by default.

| Feature | |
|---|---|
| `metal`, `vulkan`, `cuda`, `hip` | One backend each. The CPU is always there |
| `webgpu` | The backend for browsers. A program for WebAssembly that has it only starts together with `mibri.js` |
| `jit` | Compiling kernels for CPUs while the program runs |

## License

MIT
