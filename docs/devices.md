# Devices

A `Device` is a CPU or GPU that is open for work. This page is about choosing one, its options, and
what can go wrong. [buffers.md](buffers.md) is about its memory, and [commands.md](commands.md)
about running kernels on it.

## Opening the best device

`Device::new` opens the best device of the machine, and prefers a GPU to the CPU. The CPU is always
available. `Device::info` tells which device you got and what it can do.

```rust
use mibri::Device;

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
println!("{}: {}", device.info().backend, device.info().name);
# Ok(())
# }
```

`Device::new` skips a device that does not open. It also skips a GPU that could not run any kernel
with the [engines](#engines-how-kernels-run) you allow.

The person who runs the program can choose the backend with the environment variable
`MIBRI_BACKEND`, whose value is `metal`, `vulkan`, `cuda`, `hip` or `cpu`. An empty value counts as
none.

## Choosing a device yourself

`Device::list` describes every device without opening it, and `Device::open` opens one of them:

```rust
use mibri::{Device, DeviceOptions};

# fn main() -> mibri::Result<()> {
let all = Device::list();
for info in &all {
    println!("{}: {} ({} MiB)", info.backend, info.name, info.memory >> 20);
}
let largest = all.iter().max_by_key(|info| info.memory).expect("no device");
let device = Device::open(largest, DeviceOptions { threads: Some(4), ..DeviceOptions::default() })?;
# Ok(())
# }
```

The same graphics card can appear more than once, through different backends.

`Device::list` loads the driver of every backend. This can take a tenth of a second and tens of
megabytes that stay with the program; ROCm takes the most. These functions load fewer drivers:

| Function | Drivers it loads |
|---|---|
| `Device::new`, `Device::with_options` | One backend after the other, until a device opens |
| `Device::with_backend` | Those of one backend, whose first device it opens |
| `Device::list_of` | Those of one backend, whose devices it lists |

## Options

`Device::with_options` and `Device::open` take `DeviceOptions`. Write down what you change, and take
the rest from `..DeviceOptions::default()`.

| Option | Default | |
|---|---|---|
| `engines` | All | [How kernels may run](#engines-how-kernels-run) |
| `precompiled` | None | [Kernels that were compiled with the program](precompiling.md) |
| `threads` | One for each core | Threads of the CPU backend |
| `cpu_subgroup_size` | 8, or 32 where kernels are interpreted | Lanes of a subgroup on the CPU backend: a power of two from 4 to 32 |
| `kept_memory` | 64 MiB | [Memory kept for algorithms and draws](buffers.md#when-memory-is-freed) |
| `memory_block` | 256 MiB | [Largest block of memory that Mibri divides](buffers.md#memory-blocks-with-vulkan), with Vulkan |
| `raster_memory` | 32 MiB | Memory for the triangles of a draw on devices without rendering hardware. A draw with more triangles takes several steps |
| `kept_programs` | 4096 | [Compiled kernels that are kept](#how-many-kernels-are-kept) |
| `program_cache` | None | [A directory for compiled kernels](#keeping-compiled-kernels-for-the-next-run), with HIP |
| `validation` | Off | Vulkan's validation layer, if it is installed. It is slow, and for finding mistakes in Mibri itself |

## Engines: how kernels run

A device takes the first of these engines that can run a kernel:

| `Engine` | | CPU | GPUs |
|---|---|---|---|
| `Precompiled` | The kernel was compiled together with the program. This is recommended, and takes [a few lines of a build script](precompiling.md) | Yes | Yes |
| `JIT` | The kernel is compiled when it is first used | On x86-64 and AArch64, with the feature `jit`, on systems that let programs make code | Yes, by the driver |
| `Interpreter` | The kernel is executed step by step | Everywhere | No |

All engines are allowed by default. `DeviceOptions::engines` restricts them:

```rust,no_run
use mibri::{Device, DeviceOptions, Engine, Engines};

# fn main() -> mibri::Result<()> {
// A program that must not make code while it runs.
let engines = Engines { jit: false, ..Engines::ALL };
let device = Device::with_options(DeviceOptions { engines, ..DeviceOptions::default() })?;

// A program that wants to know which kernels its build script missed: they are errors.
let engines = Engines::only(Engine::Precompiled);
let strict = Device::with_options(DeviceOptions { engines, ..DeviceOptions::default() })?;
# Ok(())
# }
```

A kernel that no allowed engine can run is an `Error::Compile`.

With `jit: false`, the driver of a GPU gets only kernels that were compiled with the program. Metal
differs in two details:

- The driver still compiles one small kernel of Mibri's own, for `Commands::fill` with values whose
  bytes differ.
- The driver also does copies that do not begin and end at a multiple of four bytes. On macOS, Apple
  only promises that multiples of four work. The other copies were correct on every GPU that was
  tried.

## How many kernels are kept

A device keeps the kernels it compiled, up to `DeviceOptions::kept_programs`, and as many pairs of
shaders. (On GPUs, kernels with small workgroups that also run with `Dispatch::Indirect` are
compiled in two ways, and as many of each are kept.) Beyond that, it drops the one that has been
unused the longest, and compiles it again if it is needed. Only programs that keep making new
kernels get there, for example with a `#[constant]` that takes many values.

## Keeping compiled kernels for the next run

HIP takes a good part of a second to compile a kernel, each time the program runs. With a directory
in `DeviceOptions::program_cache` this happens only once:

```rust,no_run
use mibri::{Device, DeviceOptions, FileCache};

# fn main() -> mibri::Result<()> {
let info = Device::list().remove(0);
let cache = FileCache::open("/home/me/.cache/my-program")?;
let device = Device::open(&info, DeviceOptions { program_cache: Some(cache), ..DeviceOptions::default() })?;
# Ok(())
# }
```

**The device runs what is in these files. Choose a directory that only people you trust can write
to.**

- Mibri writes no files unless you set this option.
- A kernel is taken from the directory only if its source, the options and the version of ROCm are
  the same.
- Mibri never removes files. You can delete them at any time.
- The other backends ignore the option. Their drivers compile fast, or keep what they compile
  themselves.
- Kernels that were [compiled with the program](precompiling.md) need no cache.

## Sharing and closing a device

A `Device` is a handle. Clones share the same device, and several threads can use it at the same
time. It closes when the last handle, buffer and texture is gone, after its work is done.

A `Device` in a `static` is never dropped, and some drivers crash when a process exits while work is
still running. So call `Device::wait` before the program ends, and `DeviceQueue::wait` for each
queue that you opened.

## Errors

Functions return `mibri::Error` when something is wrong with the arguments, the kernel or the
device. These variants need a decision by the program:

| Error | What to do |
|---|---|
| `OutOfMemory` | Free something, or work with less. Mibri has already given back [what it kept](buffers.md#when-memory-is-freed). The error also comes when a device has no room for one more texture or sampler |
| `DeviceLost` | Nothing works with this device any more. With Vulkan, open it again and make the buffers and textures anew. CUDA, HIP and Metal refuse everything until the process ends: continue with another backend, or start the program again |
| `Unavailable` | The backend or device does not exist on this machine, or lacks what you asked for. Choose another one |
| `Compile` | No allowed engine could compile the kernel. If all engines were allowed, this is a bug of Mibri or of the driver |
| `File` | A file or directory that you named could not be read or written |
| `Timeout` | `Fence::wait_timeout` took longer than allowed. The work goes on |

Work can also fail after it was submitted. [commands.md](commands.md#when-work-fails) says who gets
that error.

Mistakes in Rust code that no input can cause, such as a slice outside of a buffer, panic, as they
do for Rust's own slices.
