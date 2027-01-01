# Using Mibri

| Page | Subject |
|---|---|
| [kernels.md](kernels.md) | Writing kernels: parameters, types, arithmetic, control flow, functions, structures, constants, atomic operations |
| [devices.md](devices.md) | Devices, buffers and pictures; the engines that run kernels; errors |
| [precompiling.md](precompiling.md) | Compiling kernels together with your program |
| [algorithms.md](algorithms.md) | Sums, scans, sorting, matrix products and more, ready to use |
| [rendering.md](rendering.md) | Drawing triangles with shaders, and showing pictures in windows |
| [web.md](web.md) | Programs in a browser: WebGPU, waiting, canvases, and WebAssembly on the processor |
| [platforms.md](platforms.md) | What each backend needs, what was tested, and where devices differ |

The API reference (`cargo doc --open`) lists every type and function.

## The idea in short

- A **kernel** is a Rust function with `#[kernel]`. Calling it gives the kernel with its arguments.
- A **device** runs the kernel once for each position of a **grid**: `device.run(kernel(...), size)`.
- **Buffers** and **pictures** are memory of the device, which kernels read and write.
- Work is done in the order in which it was asked for. Reading a buffer waits for it.
