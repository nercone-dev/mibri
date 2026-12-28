# Devices, buffers and commands

## Opening a device

`Device::new` opens the best device of the machine: a GPU before the CPU. A device that does not open, or could
not run any kernel with the engines you allow, is passed over; `Device::info` tells what you got. The
environment variable `MIBRI_BACKEND` (`metal`, `vulkan`, `cuda`, `hip` or `cpu`), if it is not empty,
lets the person who runs the program choose another backend.

`Device::list` describes every device without opening it, and `Device::open` takes
one of these descriptions with options. To know them all, `list` loads the driver of every backend, which can
take a tenth of a second and tens of megabytes that stay with the program (ROCm more than others). `Device::list_of` asks a single
backend, and `Device::new` and `Device::with_backend` load no more drivers than they need:

```rust
use mibri::{Device, DeviceOptions};

# fn main() -> mibri::Result<()> {
for info in Device::list() {
    println!("{}: {} ({} MiB)", info.backend, info.name, info.memory >> 20);
}
let all = Device::list();
let largest = all.iter().max_by_key(|info| info.memory).expect("no device");
let options = DeviceOptions { threads: Some(4), ..DeviceOptions::default() };
let device = Device::open(largest, options)?;
# Ok(())
# }
```

The same graphics card can appear more than once, through different backends. The CPU is always there.
It runs kernels in one of three ways ([below](#how-kernels-run)).

## How kernels run

A device takes the first of these *engines* that can run a kernel:

| `Engine` | | CPU | GPUs |
|---|---|---|---|
| `Precompiled` | The kernel was compiled together with the program. Recommended; it takes [a few lines of a build script](precompiling.md) | yes | yes |
| `JIT` | The kernel is compiled when it is first used | x86-64 and AArch64, on systems that let programs make code, with the feature `jit` | yes, by the driver |
| `Interpreter` | The kernel is gone through step by step | everywhere | no |

`DeviceOptions::engines` says which ones a device may use. All are allowed at first.

```rust,no_run
use mibri::{Device, DeviceOptions, Engine, Engines};

# fn main() -> mibri::Result<()> {
// A program that must not make code while it runs.
let engines = Engines { jit: false, ..Engines::ALL };
let device = Device::with_options(DeviceOptions { engines, ..DeviceOptions::default() })?;

// One that wants to know which kernels its build script missed: they are errors.
let engines = Engines::only(Engine::Precompiled);
let strict = Device::with_options(DeviceOptions { engines, ..DeviceOptions::default() })?;
# Ok(())
# }
```

A kernel that no allowed engine can run is an `Error::Compile`. With `jit: false` the drivers of GPUs get
nothing but kernels that were compiled with the program. (Metal makes one exception: a small kernel of Mibri's own, for
`Commands::fill` with values whose bytes differ. Without `jit` it also leaves copies that do not begin and end at a multiple of
four bytes to the driver, which Apple only promises for such multiples on macOS; they were right on every GPU that was tried.)

A `Device` is a handle: clones share the device, threads can use it at the same
time, and it closes when the last handle, buffer and texture is gone, after its work is
done. A `Device` in a `static` is never dropped: call `Device::wait`, and `DeviceQueue::wait` for each queue that
you opened, before the program ends, because some drivers crash when a process exits with work still running.

## Buffers

| | |
|---|---|
| `device.buffer::<T>(length)` | New memory. Its contents are undefined until written |
| `device.buffer_from(&data)` | New memory with a copy of `data` |
| `device.buffer_in::<T>(length, location)` | New memory in a chosen place, see below |
| `buffer.write(&data)`, `buffer.read()` | Copies from and to the host, in order with submitted work |
| `buffer.slice(range)` | A part, sharing the memory |
| `buffer.cast::<U>()` | The same memory as elements of another type |
| `buffer.mapped()` | Where the host can reach the memory itself, if it can |

A buffer's memory is freed when no handle is left and no submitted work uses it. Mibri
notices that work is done when more is submitted, with `Fence::wait` or `Device::wait`, and when memory runs out.
Algorithms, and draws on devices without rendering hardware, keep memory for the next time, up
to `DeviceOptions::kept_memory` (64 MiB by default); raise it if your program runs larger ones all
the time. Uploads keep up to 16 MiB of the host's memory, and `Buffer::read` up to 8 MiB. All that
is given back before a buffer or texture is refused for want of memory.

Where the host cannot reach a buffer itself, `Buffer::write` and `Buffer::read` copy large ones in
pieces of 4 MiB, so that they need little memory of the host on the way. (A write does not wait:
while the device is busy with other work, its pieces add up.) Nothing that is submitted
to the device's own queue comes between the pieces; other threads wait that long to submit.

`MemoryLocation::Device` is the default and right for nearly everything. `HostWrite`
is memory of the host that the device reads: for data that changes for each piece of
work. It takes none of a graphics card's own memory. `DeviceWrite` is memory of the card that the
host writes to directly, where Vulkan offers it, and otherwise the same as `HostWrite`: for a
moderate amount of data on its way into other memory of the card, which then has nothing left to
fetch from the host. `HostRead` is for results that the host reads. All three are always mapped, and
save a copy.

`Device::import` gives the device memory that the host already has, such as a mapped
file, without copying it. It is `unsafe`. Keep the mapping alive until all buffers,
invocations, command lists and plans that refer to it have been dropped and
all work using it has finished.

### How much memory is left

`Device::memory` tells how much memory a device has and how much of it is left now,
and `MemoryStatus::of_host` the same of the machine:

```rust
use mibri::{Device, MemoryStatus};

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
if let Ok(status) = device.memory() {
    println!("{} of {} MiB are left", status.available >> 20, status.total >> 20);
}
if let Some(status) = MemoryStatus::of_host() {
    println!("{} MiB of the host's", status.available >> 20);
}
# Ok(())
# }
```

Ask before allocating much on a graphics card: many drivers do not refuse what does not
fit, but move some of it to the host, where the device reads it many times slower. The
answer holds for the moment only, because other programs take and give memory, too.

| Backend | What `available` is |
|---|---|
| Vulkan | What the driver allows this program and it has not used (`VK_EXT_memory_budget`). Without that extension, all that this program does not hold |
| CUDA, HIP | What no program holds |
| Metal | What Metal recommends less what this program holds, and at most what the host has left where they share memory |
| CPU | What the host has left. An error on systems where Mibri does not know how to ask |

Vulkan allows only some thousands of allocations, so there Mibri takes memory in
blocks and divides them. A block is the driver's again when nothing in it is used any
more, except for one, which is kept for what comes until memory is short. The first block has 16 MiB, and each
is twice as large as the one before, up to `DeviceOptions::memory_block`, 256 MiB by default. Make
it smaller if other programs should have freed memory back sooner. Buffers that are larger than the
next block, or than half of the largest, get memory of their own.

## How many kernels are kept

A device keeps what it compiled, up to `DeviceOptions::kept_programs` kernels and as many pairs of
shaders (4096 by default). After that the one that was not used the longest makes room, and is
compiled again if it is needed. That only happens to programs that make ever new kernels, as with
a `#[constant]` that takes many values.

## Keeping compiled kernels

HIP takes a good part of a second to compile a kernel, each time the program runs.
With a directory in `DeviceOptions::program_cache`, that happens once:

```rust,no_run
use mibri::{Device, DeviceOptions, FileCache};

# fn main() -> mibri::Result<()> {
let info = Device::list().remove(0);
let cache = FileCache::open("/home/me/.cache/my-program")?;
let device = Device::open(&info, DeviceOptions { program_cache: Some(cache), ..DeviceOptions::default() })?;
# Ok(())
# }
```

Mibri writes no files unless you do this. A kernel is taken from there only if its
source, the options and the version of ROCm are the same. Files are never removed, and
deleting them is always safe. (Kernels that were [compiled with the program](precompiling.md) need no cache.) The device runs what is in them, so choose a directory
that only people you trust can write to. The other backends do not use it: their drivers
compile fast or keep what they compile themselves.

## Commands

`Device::run` is the shortest way to run one kernel. `Commands` collects several
pieces of work, which start faster together:

```rust
use mibri::prelude::*;

#[kernel]
fn add(amount: u32, values: &mut [u32]) {
    values[Global::id().x] += amount;
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let values = device.buffer::<u32>(1000)?;
let copy = device.buffer::<u32>(1000)?;

let mut commands = device.commands();
commands
    .fill(&values, 1)?
    .dispatch(add(2, &values), 1000)?
    .dispatch(add(3, &values), 1000)?
    .copy(&values, &copy)?;
let fence = commands.submit()?;

fence.wait()?;
assert_eq!(copy.read()?[..3], [6, 6, 6]);
# Ok(())
# }
```

Commands act as if they ran one after the other. Mibri knows what each one reads and
writes: it makes those wait that depend on each other, and lets the others overlap.

The size of a dispatch is a number of invocations (`1000`, `[64, 64]`), a number of
workgroups (`Dispatch::Groups`), or in a buffer that the device itself wrote
(`Dispatch::Indirect`). The latter cannot be divided: groups beyond `Target::max_groups` along
an axis, 65535 with some devices, are left out.

`submit` returns at once (but see `Dispatch::Indirect` in [platforms.md](platforms.md#differences)), unless the list
waits for the fence of a device of another backend: then it waits for that work first.
Its `Fence` tells when the work is done, and gives the error if it failed. `Buffer::read` waits by
itself.

## Reusable plans

When the same work runs for every frame or iteration, record it once and call
`Commands::finish`. The resulting `Plan` can run any number of times on its original queue.
For instance, the two halves of a signal can be processed in parallel.

```rust
use mibri::prelude::*;

#[kernel]
fn amplify(samples: &mut [f32]) {
    samples[Global::id().x] *= 2.0;
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let input = device.buffer::<f32>(4)?;
let output = device.buffer::<f32>(4)?;
let mut commands = device.commands();
for range in [0..2, 2..4] {
    let part = output.slice(range.clone());
    commands.copy(&input.slice(range), &part)?;
    commands.dispatch(amplify(&part), 2)?;
}
let plan = commands.finish();
assert_eq!(plan.batches(), 2); // both copies, then both kernels

for frame in [[1., 2., 3., 4.], [5., 6., 7., 8.]] {
    input.write(&frame)?;
    let done = plan.submit()?;
    done.wait()?;
    assert_eq!(output.read()?, frame.map(|x| 2.0 * x));
}
# Ok(())
# }
```

- **Fixed at recording time** are scalar arguments, program specializations, buffer
  slices, texture bindings, render targets and direct dispatch sizes. Data passed to
  `Commands::write` and `Commands::write_texture` is uploaded again on every run.
- **Read at execution time** are the contents of buffers and textures, including counts
  for `Dispatch::Indirect`. Use a small buffer for a parameter that varies each frame.
  For a window, consider a persistent offscreen target and a separate pass for the
  current surface frame.
- **Kept by the plan** are programs, resources, temporary storage and any fences
  recorded with `wait_for`. Clones share these. Drop all copies to release them
  after the last submission finishes. Each submission has its own fence.
- **Scheduling** respects overlapping reads and writes, including slices of the
  same allocation. A plan may bring independent work forward. `batches()` tells how
  many successive groups it formed. The hardware decides what can overlap.

For a new dependency on another queue each time, use `plan.submit_after(&[uploaded])?`.
Only that submission waits for the extra fence. Host writes completed before submission
are visible on every execution, as with `Commands::submit`.

## Several queues

Everything above uses the device's own queue. `Device::queue` opens more of them:
`QueueKind::Copy` and `QueueKind::Compute` run beside rendering where the hardware
can do that. Work on different queues has no order, except where one waits:

```rust
use mibri::prelude::*;
use mibri::QueueKind;

#[kernel]
fn double(values: &mut [f32]) {
    values[Global::id().x] *= 2.0;
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let values = device.buffer::<f32>(3)?;

let uploads = device.queue(QueueKind::Copy)?;
let mut commands = uploads.commands();
commands.write(&values, &[1.0, 2.0, 3.0])?;
let uploaded = commands.submit()?;

let mut commands = device.commands();
commands.wait_for(&uploaded);
commands.dispatch(double(&values), 3)?;
commands.submit()?;
assert_eq!(values.read()?, [2.0, 4.0, 6.0]);
# Ok(())
# }
```

A copy queue only copies, and refuses kernels. Render passes need the general queue. Queues of the
kind `Copy` cannot copy textures with a depth on some devices, nor parts of any texture. `Buffer::read` and `write` follow the
device's own queue: wait for the fences of other queues before using them.

## Work that takes long

Systems end work of a GPU that takes too long, because nothing else can use the GPU meanwhile, not even the
screen. The device is lost then, for this program and sometimes for others. Windows allows two seconds, and so does
Linux with AMD's driver (`lockup_timeout` of `amdgpu`; older kernels allowed ten and more). Each `Commands::submit` counts by
itself. So divide long work into several submissions, and long kernels into several dispatches, of a tenth of a second or less.

Loops that depend on data need an end of their own. A kernel that goes on for ever takes the device with it.

## Compiling ahead

A kernel is compiled when it is first dispatched, which takes from a millisecond
(CPU, Metal, Vulkan) to a good part of a second (HIP). `Device::prepare` compiles it
earlier, for example while the program loads, and may be called from other threads.

## Errors

Functions return `mibri::Error` when something is wrong with the arguments, the
kernel or the device. Failures while work runs are reported by the fence and by `Device::wait`.
Reading a buffer or texture that failed work should have written, or a copy of it, gives the error,
too, once, unless something wrote there again. Reading anything else does not, so one part of a
program does not get the errors of another. Work that waits for a fence runs also if the work before it
failed.

Mibri cannot see which elements a kernel writes. So a later kernel that takes the buffer as `&mut [T]` and succeeds counts as
having written all of it, and ends the report. A level of a texture is lost as a whole: whoever reads any part of it is told, and
writing a part does not make up for the rest. If a result matters, ask its own fence.

`Error::OutOfMemory` comes after Mibri has given back what it could; free something or do with less. It is
also what comes when a device has no place for one more texture or sampler.
After `Error::DeviceLost` nothing works with that device any more. With Vulkan, open it again and make the buffers
and textures anew. CUDA, HIP and Metal refuse everything until the process ends: go on with
another backend, or start the program again. `Error::File` is about files and directories that you named. Mistakes in Rust code that no input can cause, such as a slice outside of a
buffer, panic as they do for Rust's own slices.
