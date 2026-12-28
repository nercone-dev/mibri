# Mibri

A fast, high-performance, and versatile library for GPU-based image rendering and high-speed parallel computation.

A kernel or shader is a Rust function in your program. Mibri compiles it for the
device it runs on: a CPU, or a GPU through Vulkan, CUDA, HIP (ROCm) or Metal. A
build script can do that together with your program.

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

- **One source.** Kernels, shaders, buffers, textures and queues work the same on
  every backend. Devices without rendering hardware of their own (CPU, CUDA and
  HIP) draw with a rasterizer that is itself written as Mibri kernels.
- **Nothing to install for building.** No SDK and no shader compiler. Drivers are
  looked for at run time, and a program without any still runs on the CPU.
- **Compiled ahead if you like.** With [a few lines of a build
  script](https://github.com/nercone-dev/mibri/blob/main/docs/precompiling.md) kernels become machine code, SPIR-V, PTX or Metal
  libraries inside of your program. This is the way to go, above all for CPUs. What is
  missing is compiled while the program runs, and interpreted where a system does not
  allow that.
- **Safe by default.** Indices are kept inside of buffers, buffers live as long as
  work uses them, and commands wait for the ones they depend on.
- **Fast.** Kernels are compiled for the constants and types they are used with.
  Matrix units (Apple GPUs, Vulkan cooperative matrices, AMD WMMA, NVIDIA MMA), subgroups,
  half floats, packed dot products and 64-bit atomics are within reach of
  portable code.
- **Reusable plans.** Record a sequence of kernels, copies and render passes once.
  [`Commands::finish`](https://github.com/nercone-dev/mibri/blob/main/docs/devices.md#reusable-plans)
  groups independent work so each new input can use the same schedule.
- **Algorithms included.** Reductions, running sums, sorting, matrix products,
  run-length coding, luma conversion and packed alpha compositing.

## Backends

| Backend | Runs on | Needs at run time |
|---|---|---|
| CPU | Everything that Rust's standard library runs on, 32-bit processors, watches and WebAssembly included | Nothing |
| Metal | macOS, iOS, tvOS, visionOS, Mac Catalyst | Nothing |
| Vulkan | Linux, Windows, Android, BSDs and other Unix systems | A driver for Vulkan 1.3, or for 1.2 with some extensions |
| CUDA | Linux, Windows (64 bits) | NVIDIA's driver |
| HIP | Linux, Windows (64 bits) | ROCm's HIP runtime with HIPRTC |

[docs/platforms.md](https://github.com/nercone-dev/mibri/blob/main/docs/platforms.md) says what was tested on which hardware, and
where backends differ.

## Using it

```bash
cargo add mibri
```

Each backend is a feature (`cpu`, `vulkan`, `cuda`, `hip`, `metal`), and so are
showing pictures in windows (`surface`) and compiling kernels for CPUs while the program
runs (`jit`, which brings Cranelift and its crates). All are on by default. Rust 1.98 or newer
is required.

- [docs/](https://github.com/nercone-dev/mibri/blob/main/docs/README.md): how to use Mibri.
- [examples/](https://github.com/nercone-dev/mibri/tree/main/examples): a window with a triangle, and a benchmark of your devices
  with kernels that are compiled ahead.
- [.docs/](https://github.com/nercone-dev/mibri/blob/main/.docs/architecture.md): how Mibri works inside, and why it is that way.

## License

MIT
