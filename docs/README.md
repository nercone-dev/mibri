# Mibri documentation

These pages are for people who use Mibri. If you are new, read [kernels.md](kernels.md) first, then
[buffers.md](buffers.md) and [commands.md](commands.md).

**Computing**

| Page | Subject |
|---|---|
| [kernels.md](kernels.md) | Writing kernels: parameters, types, control flow, workgroups, structures, pointers |
| [buffers.md](buffers.md) | Creating, reading and writing buffers, and how memory is managed |
| [commands.md](commands.md) | Running kernels: commands, fences, reusable plans, several queues |
| [algorithms.md](algorithms.md) | Reductions, running sums, sorting, matrix products, luma, run-length coding |

**Rendering**

| Page | Subject |
|---|---|
| [rendering.md](rendering.md) | Shaders, render passes, textures and windows |

**Devices and speed**

| Page | Subject |
|---|---|
| [devices.md](devices.md) | Choosing and opening a device, its options, engines, errors |
| [precompiling.md](precompiling.md) | Compiling kernels together with the program, which is recommended |
| [performance.md](performance.md) | Writing kernels that are fast everywhere, and measuring them |
| [platforms.md](platforms.md) | What each backend needs, what was tested, and where backends differ |

**Versions**

| Page | Subject |
|---|---|
| [stability.md](stability.md) | What stays the same between versions, and what may change |

The API reference is made by rustdoc: `cargo doc -p mibri --open`. How Mibri works inside is
described in [`.docs/`](../.docs/architecture.md).

`cargo test` compiles the examples of these pages, and runs them where the machine can. The
exceptions are examples that need a window or a build script.
