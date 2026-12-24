# Architecture

How Mibri is laid out, and why. This directory is for people who change Mibri;
[`docs/`](../docs/README.md) is for people who use it.

| File | Subject |
|---|---|
| architecture.md | The way from source to device, modules, and the large decisions (this file) |
| [language.md](language.md) | The macros, the staged language, and the intermediate representation |
| [backends.md](backends.md) | What each backend does in its own way |
| [rendering.md](rendering.md) | Shaders, the rasterizer made of kernels, textures and windows |
| [algorithms.md](algorithms.md) | Reductions, scans, sorting and matrix products |
| [testing.md](testing.md) | Tests, the machines they need, and how to run them everywhere |

## From source to device

```text
#[kernel] fn        mibri-macros     turns syntax into calls of the kernel language
      |
kernel::*           records          an ir::Kernel when the kernel is first used
      |
ir::Validator       checks           types, visibility, placement
ir::Optimizer       cleans up        what every target gains from
      |
compile::*          translates       to Cranelift, MSL, HIP C++, PTX or SPIR-V
      |
backend::*          compiles, runs   through the driver of the device
```

Above the backends, `Device`, `Buffer`, `Texture` and `Commands` are the same for all.
`Commands` finds out which commands depend on each other and puts barriers between
them. A backend never decides that by itself.

| Module | Role |
|---|---|
| `kernel` | The kernel language: `Expr`, `Place`, `View`, control flow, textures |
| `ir` | The kernel as data, its builder, validator, optimizer and constant evaluation |
| `compile` | One translator for each target language. `c.rs` writes both MSL and HIP C++ |
| `backend` | The traits `Backend`, `QueueObject`, `Allocation`, `Program`, ... and their implementations. `stream.rs` is what CUDA and HIP share |
| `device`, `buffer`, `texture`, `commands`, `program`, `render`, `surface` | The API |
| `raster`, `texels` | Rendering and textures for devices that have neither |
| `algorithm` | Kernels everyone needs |

All of these are public where they are useful alone: the intermediate representation
and the translators can be used without a device, and `Device::from_backend` takes a
backend from outside of the crate.

## Decisions

### Kernels are compiled at run time, from an embedded language

The macros do not compile anything. They turn a kernel into Rust code that builds the
kernel, which runs when the kernel is first used.

- The device is known then: lanes of a subgroup, matrix units, memory limits. A
  kernel can adapt to them, and the unused half is not even translated.
- Constants and types become part of the kernel, which is what fast matrix products,
  sorting and rasterization need.
- Building needs nothing but `cargo build` on a stable compiler.

Considered and not chosen:

- **Compiling Rust itself for GPUs** (rust-gpu, Rust-CUDA): needs a compiler backend that
  is tied to one nightly version, for each target.
- **A shading language with a translator** (WGSL, Slang, HLSL): kernels would not share
  types and constants with the program, and WGSL lacks pointers, 8-, 16- and 64-bit
  types and matrix units.
- **Compiling at build time**: needs every vendor's SDK on the building machine and
  gives up specialization.
- **Building on wgpu**: its common denominator lacks buffer addresses, host memory
  imports, asynchronous copy queues and CUDA and HIP.

### Buffers are addresses

A buffer parameter is an address and a length in the argument block, on every backend.
There are no binding slots, sets or layouts, pointers can be stored in memory, and
all backends share one layout. The price is that Vulkan needs `bufferDeviceAddress`,
which Vulkan 1.3 guarantees.

### Checked by default

`Device::open` compiles bounds checks into kernels: loads outside give zero, stores do
nothing. Without them an index that is wrong could read or destroy the memory of other
buffers from code without `unsafe`. The builder leaves out checks whose index has a
known limit. `Language::unchecked` and `Device::open_unchecked` are the `unsafe` ways
out.

Clamping the index was considered for buffers too. It is cheaper on some GPUs, but
hides the mistake by changing another element.

### What is `unsafe`

Safe code cannot make a device or the host touch memory it should not. Where Mibri cannot know,
the function is `unsafe` and says what has to hold:

| | Why |
|---|---|
| `PointerValue::view`, `HandleValue::open` | Addresses and handles in memory may be stale, or made of any bits |
| `Language::unchecked`, `Device::open_unchecked`, tiles | No bounds are checked |
| `Device::import`, `Device::from_backend`, `QueueObject::submit`, `Builder::access` | The caller vouches for what is below or beside Mibri's checks |
| Implementing `KernelType` or `Variable` by hand | Offsets are believed |

Textures were elements of buffers themselves at first. Sampling one that had been dropped was a
use after free in safe code, so buffers now hold a `Handle`.

The arguments of every invocation are compared with the parameters its body took (kind, size of
elements, access), also when the program was compiled before.

`Buffer::write` and `read` copy directly only while no queue of the device has work, and nothing
is submitted meanwhile (`Activity`). Otherwise the device copies, in order with its work.

### Drivers are loaded at run time

No backend links against its driver. One binary runs on machines with any of them or
none. A backend without its driver lists no devices.

### Nothing leaves the machine, nothing is written

Mibri opens no network connections and writes no files. A cache of compiled kernels on
disk would shorten the start with HIP, whose compiler takes a good part of a second
for each kernel. It is left out until it can be something that the user turns on, with
a place they choose.

## Conventions

- The top level of a module holds types. Functions and constants belong to one.
- Acronyms are capitals: `CPUBackend`, `SPIRVCompiler`.
- Every `unsafe` block says why it is right.
- What fails because of input, the device or the driver is an `Error`. Only mistakes in
  the calling Rust code, as with slices, panic.
- A comment explains what the code cannot.
