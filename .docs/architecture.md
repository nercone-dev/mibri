# Architecture

How Mibri is laid out. This directory is for people who change Mibri; [`docs/`](../docs/README.md)
is for people who use it.

| File | Subject |
|---|---|
| architecture.md | The way from source to device, the modules, and conventions (this file) |
| [decisions.md](decisions.md) | Why it is like this, and what else was considered |
| [language.md](language.md) | The macros, the kernel language and the intermediate representation |
| [backends.md](backends.md) | What backends have in common, how to add one, and a page for each: [CPU](backends/cpu.md), [Metal](backends/metal.md), [Vulkan](backends/vulkan.md), [CUDA and HIP](backends/stream.md) |
| [rendering.md](rendering.md) | Shaders, the rasterizer made of kernels, textures and windows |
| [algorithms.md](algorithms.md) | Reductions, scans, sorting and matrix products |
| [testing.md](testing.md) | Tests, the machines they need, and how to run them everywhere |

## From source to device

```text
#[kernel] fn        mibri-macros     turns syntax into calls of the kernel language
      |
kernel::*           records          an ir::Kernel, when the kernel is first used
      |
ir::Validator       checks           types, visibility, placement
ir::Optimizer       cleans up        what every target gains from
      |
ir::Gatherer        rearranges       small workgroups, for GPUs
ir::loops           divides          loops, so that most rounds compare no index
      |
compile::*          translates       to Rust, Cranelift, steps, MSL, HIP C++, PTX or SPIR-V
      |
backend::*          compiles, runs   through the driver of the device
```

A program meets these steps from the other side:

```text
Device::run(kernel(&x), size)
      |
Invocation          the kernel's body, its constants and its arguments
      |
Device::compiled    gives the compiled kernel, made once for each device     device/programs.rs
      |
Commands            checks sizes, and notes what is read and written         commands.rs
      |
Recording           puts barriers between commands that depend on each other commands/schedule.rs
      |
Queue               submits, keeps resources alive, passes failures on       commands/queue.rs
      |
QueueObject         the queue of the backend                                 backend.rs
```

## Layers

Each layer uses those above it in this table. What is below is not known to it, except for a few
plain types such as `BackendKind`.

| Module | Role |
|---|---|
| `error`, `system` | Errors, and what systems do in different ways: memory of the host, libraries of drivers, the float mode, atomic operations of 64 bits |
| `ir` | A kernel as data, with builder, validator and optimizer. `ir::Target` says what a device can do |
| `kernel`, `support` | The kernel language on top of the builder. `kernel` is for people, `support` for the code that macros write |
| `compile` | A translator for each target language: `c` (MSL and HIP C++), `ptx`, `spirv`, and `processor` with the three engines of the CPU |
| `precompile` | Kernels that are compiled with a program: `Precompiler` for build scripts, `Precompiled` in the program, `Fingerprint` to find them. `Format` names what a device takes, `Profile` describes a device that need not be there |
| `backend` | The traits that a backend implements, the commands it gets, and the backends |
| `invocation`, `buffer`, `texture`, `commands`, `device`, `surface` | What programs hold: invocations, resources, lists of work, devices and windows. The same for all backends |
| `render`, `algorithm` | Render passes, with a rasterizer for devices that have none, and kernels that everyone needs |

`ir`, `compile`, `precompile` and `backend` are public because they are useful alone: kernels can be
translated without a device, and `Device::from_backend` takes a backend from outside of the crate.

## Conventions

**Files.** A module `x` is `x.rs`, with its parts in `x/`. `x.rs` holds what all parts share, or
only names them, and exports what others use, so that a part can move without a change anywhere
else. Siblings are divided alike, and the same part has the same name in each. Whoever changes one
finds the place in the others:

| | Parts |
|---|---|
| Translators for GPUs (`compile/c`, `compile/ptx`, `compile/spirv`) | `control`, `conversions`, `interface`, `memory`, `operations`, `subgroups`, `tiles`, `types`, and `textures` where the target samples them itself |
| Writers of machine code (`precompiled/write`, `jit/write`) | `interface`, `control`, `masks`, `values`, `variables`, `types`, `operations`, `conversions`, `memory`, `arrays`, `atomics`, `subgroups`, `tiles` |
| Backends (`backend/metal`, `backend/vulkan`) | `context`, `memory`, `texture`, `program`, `queue`, `encoder`, `surface` |

**Code.**

- The top level of a module holds types. Functions and constants belong to one.
- Acronyms are capitals: `CPUBackend`, `SPIRVWriter`.
- Every `unsafe` block says why it is right.
- What fails because of input, the device or the driver is an `Error`. Only mistakes in the calling
  Rust code, as with slices, panic.
- A comment gives the reason for what looks odd, not what the code does.
