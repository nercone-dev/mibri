# Architecture

How Mibri is laid out. This directory is for people who change Mibri; [`docs/`](../docs/README.md)
is for people who use it.

| File | Subject |
|---|---|
| architecture.md | The way from source to device, the modules, and conventions (this file) |
| [decisions.md](decisions.md) | Why it is like this, and what else was considered |
| [language.md](language.md) | The macros, the kernel language and the representation of kernels |
| [engines.md](engines.md) | What a translator and a backend have to do |
| [vulkan.md](vulkan.md) | The Vulkan backend: what it asks of a device, and why |
| [webgpu.md](webgpu.md) | The WebGPU backend: browsers, waiting, and how floats stay exact there |
| [rendering.md](rendering.md) | The renderer: its passes, and why it computes as it does |
| [testing.md](testing.md) | The tests, and how to run them on every device |

## From source to device

```text
#[kernel] fn        mibri-macros     turns syntax that Rust cannot overload into calls
      |
kernel::*           records          an ir::Kernel, when a device first meets the kernel
      |
ir::Validator       checks           types, visibility, what the device has
      |
ir::Rows            wraps            the kernel in a loop along x          (processors)
ir::Loops           divides          loops, so that their middle needs no checks (processors)
ir::Checks          lowers           checked accesses to comparisons
ir::Tidy            removes          what is left unused
      |
compile::*          translates       to Rust, machine code, steps, MSL, SPIR-V, PTX, C++ or WGSL
      |
backend::*          runs             on the threads of the host, or through a driver
```

`Device::run(kernel(&x), size)` takes the same way from the other side: the `Invocation` holds a
key, the arguments and the body. The device looks the key up among the kernels it has compiled,
records and compiles on a miss, checks the arguments against the parameters, and hands the
compiled kernel with a block of arguments to its backend.

## Modules

Each module uses those above it in this table.

| Module | Role |
|---|---|
| `error`, `system`, `pool` | Errors, libraries of drivers, and threads that share work |
| `ir` | A kernel as data, with builder, validator, the passes above, and `Arithmetic`, which defines every operation |
| `kernel`, `support` | The kernel language on top of the builder. `kernel` is for people, `support` for the code that macros write |
| `compile` | A translator for each engine and backend |
| `backend` | The traits that a backend implements, and the backends |
| `device` | What programs hold: `Device`, and in its parts `Buffer`, `Image`, `Invocation` and `Surface`. The crate gives them out at its root, and `image` as `mibri::image` |
| `precompile` | Kernels that are compiled with a program: `Precompiler` for build scripts, `Precompiled` in the program |
| `algorithm`, `render` | What is built from kernels, and runs on every device |

`ir`, `compile` and `backend` are public because they are useful alone: kernels can be translated
without a device, and `Device::from_backend` takes a backend from outside of the crate.

## Conventions

- A module `x` is `x.rs`. One that has parts is `x/mod.rs`, with its parts beside it in `x/`.
- The top level of a module holds types. Functions and constants belong to one.
- Acronyms are capitals: `CPUBackend`, `SPIRV`.
- Every `unsafe` block says why it is right.
- What fails because of input, the device or the driver is an `Error`. Only mistakes in the calling
  Rust code, as with slices, panic.
- A comment gives the reason for what looks odd, not what the code does.
- No dependencies. What a crate would have brought is written here, as small as the use needs it.
