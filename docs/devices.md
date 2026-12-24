# Devices, buffers and commands

## Opening a device

`Device::new` opens the best device of the machine: a GPU before the CPU. The
environment variable `MIBRI_BACKEND` (`metal`, `vulkan`, `cuda`, `hip` or `cpu`)
lets the person who runs the program choose another backend.

`Device::list` describes every device without opening it, and `Device::open` takes
one of these descriptions with options:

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

The same graphics card can appear more than once, through different backends.

A `Device` is a handle: clones share the device, threads can use it at the same
time, and it closes when the last handle, buffer and texture is gone, after its work is
done. A `Device` in a `static` is never dropped: call `Device::wait` before the program ends,
because some drivers crash when a process exits with work still running.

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

A buffer's memory is freed when no handle is left and no submitted work uses it.

`MemoryLocation::Device` is the default and right for nearly everything. `HostWrite`
is memory of the host that the device reads: for data that changes for each piece of
work. `HostRead` is for results that the host reads. Both are always mapped, and
save a copy.

`Device::import` gives the device memory that the host already has, such as a mapped
file, without copying it. It is `unsafe`, because the memory has to outlive its use.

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
(`Dispatch::Indirect`).

`submit` returns at once. Its `Fence` tells when the work is done, and gives the
error if it failed. `Buffer::read` waits by itself.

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

A copy queue only copies between buffers. `Buffer::read` and `write` follow the
device's own queue: wait for the fences of other queues before using them.

## Compiling ahead

A kernel is compiled when it is first dispatched, which takes from a millisecond
(CPU, Metal, Vulkan) to a good part of a second (HIP). `Device::prepare` compiles it
earlier, for example while the program loads, and may be called from other threads.

## Errors

Functions return `mibri::Error` when something is wrong with the arguments, the
kernel or the device. Failures while work runs are reported by the fence and by
reading. Mistakes in Rust code that no input can cause, such as a slice outside of a
buffer, panic as they do for Rust's own slices.
