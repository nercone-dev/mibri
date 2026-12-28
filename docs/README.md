# Mibri documentation

This directory is for people who use Mibri. How Mibri is built, and why, is in
[`.docs/`](../.docs/architecture.md). The API reference is the rustdoc:
`cargo doc -p mibri --open`.

| File | Subject |
|---|---|
| [kernels.md](kernels.md) | Writing kernels: values, variables, control flow, workgroups, structures, pointers, constants |
| [devices.md](devices.md) | Devices, buffers, commands, reusable plans, fences and queues |
| [precompiling.md](precompiling.md) | Compiling kernels together with the program, which is best for all of them, and for CPUs above all |
| [rendering.md](rendering.md) | Shaders, render passes, textures and windows |
| [algorithms.md](algorithms.md) | Reductions, running sums, sorting and matrix products |
| [performance.md](performance.md) | How to write kernels that are fast everywhere, and how to measure them |
| [platforms.md](platforms.md) | What each backend needs, what was tested, and where backends differ |
| [stability.md](stability.md) | What stays the same between versions, and what may change |

Every example of these pages is compiled by `cargo test`, and run where the machine that tests can. Only
those that need a window or a build script are not.
