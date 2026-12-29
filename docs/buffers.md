# Buffers and memory

A `Buffer<T>` is a number of elements in memory that a device can reach. Kernels take buffers as
[`&[T]` and `&mut [T]`](kernels.md#parameters).

```rust
use mibri::Device;

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let numbers = device.buffer_from(&[1u32, 2, 3, 4])?;
let half = numbers.slice(2..);
half.write(&[30, 40])?;
assert_eq!(numbers.read()?, [1, 2, 30, 40]);
# Ok(())
# }
```

## Creating buffers

| | |
|---|---|
| `device.buffer_from(&data)` | New memory with a copy of `data` |
| `device.buffer::<T>(length)` | New memory with undefined contents |
| `device.buffer_in::<T>(length, location)` | The same in a [chosen place](#where-the-memory-is) |
| `buffer.slice(range)` | A part of a buffer, which shares its memory |
| `buffer.cast::<U>()` | The same memory as elements of another type |
| `buffer.clone()` | Another handle for the same buffer |

A buffer has at least one element. A new buffer can hold anything until you write to it, including
what the program had in that memory before. Use `Commands::clear` or `Commands::fill` if a kernel
does not write all of it.

## Reading and writing from the host

| | |
|---|---|
| `buffer.write(&data)` | Copies `data` to the start of the buffer |
| `buffer.read()` | Copies all elements to a new `Vec` |
| `buffer.read_into(&mut out)` | Copies as many elements as `out` has. This saves the time to make a vector |
| `buffer.mapped()` | A pointer to the memory itself, if the host can reach it |

`write` and `read` happen in order with the work that was submitted to the device's own queue. A
buffer that [another queue](commands.md#several-queues) works on needs that queue's fence to be
waited for first.

If you use the pointer of `mapped`, synchronizing with the device is up to you. The pointer has the
alignment that the device needs, which can be less than what the host needs for a structure with
`repr(align)`.

### Large buffers

Where the host cannot reach a buffer, or while a queue of the device is busy, `write` and `read`
copy it in pieces of 4 MiB, so that they need little memory of the host on the way.

- Nothing else that is submitted to the device's own queue runs between the pieces. Other threads
  wait that long to submit.
- `write` does not wait for the device. While the device is busy with other work, the pieces add up
  in memory.
- If the device runs out of memory during a `write`, a part of the buffer may have been written.

## Where the memory is

| `MemoryLocation` | Where | Use it for |
|---|---|---|
| `Device` (default) | Memory that is fastest for the device | Nearly everything |
| `HostWrite` | Memory of the host that the device reads. It takes none of a graphics card's own memory | Data that changes for each piece of work |
| `DeviceWrite` | Memory of the graphics card that the host writes to directly, where Vulkan offers it. Otherwise the same as `HostWrite` | A moderate amount of data on its way into other memory of the card. The card then need not fetch it from the host |
| `HostRead` | Memory of the host that the host reads fast | Results |

The last three are always mapped, and save a copy. With HIP, atomic operations on memory of the host
have [limits](platforms.md#limits-of-single-backends).

## When memory is freed

The memory of a buffer is freed when no handle is left and no submitted work uses it. Mibri notices
that work is done when you submit more, in `Fence::wait` and `Device::wait`, and when memory runs
out.

Mibri keeps some memory for the next use:

| What | At most |
|---|---|
| Memory of the device for [algorithms](algorithms.md), and for draws without rendering hardware | `DeviceOptions::kept_memory`, 64 MiB by default. Raise it if your program runs larger ones all the time |
| Memory of the host for uploads | 16 MiB |
| Memory of the host for reading results | 8 MiB |

All of this is given back before Mibri reports that there is no memory for a buffer or texture.

## How much memory is left

`Device::memory` tells how much memory a device has and how much of it is left.
`MemoryStatus::of_host` tells the same about the machine:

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

Ask before you allocate much on a graphics card. Many drivers do not refuse what does not fit. They
move some of it to the host, where the device reads it many times slower. The answer is only valid
at that moment, because other programs take and free memory too.

What `available` means depends on the backend:

| Backend | `available` |
|---|---|
| Vulkan | What the driver allows this program and it has not used (`VK_EXT_memory_budget`). Without that extension, all that this program does not hold |
| CUDA, HIP | What no program holds |
| Metal | What Metal recommends, less what this program holds. Where the GPU and the host share memory, at most what the host has left |
| CPU | What the host has left. An error on systems where Mibri does not know how to ask |

## Memory of the host without a copy

`Device::import` lets the device use memory that the host already has, such as a mapped file. The
start and the size must be multiples of the page size. The function is `unsafe`, and these
conditions are up to you:

- The memory stays valid until all buffers, invocations, command lists and plans that refer to it
  have been dropped and all work that uses it has finished.
- While such work runs, the host does not touch what the device writes, and does not write what the
  device reads.
- No kernel writes to memory that is read-only for the host.
- If you import the same memory twice, Mibri treats it as two buffers. Work on one does not wait for
  work on the other. (With CUDA and HIP the second import is an error while the first buffer exists:
  their drivers take the same memory only once.)

## Memory blocks with Vulkan

Vulkan drivers allow only some thousands of allocations. So with Vulkan, Mibri takes memory from the
driver in blocks and divides them.

- The first block has 16 MiB. Each following one is twice as large, up to
  `DeviceOptions::memory_block` (256 MiB by default; allowed are 4 to 256 MiB).
- Blocks of memory that the host reaches have a quarter of that at most. Where the GPU shares the
  memory of the host, these are all of them.
- A buffer that is larger than the next block, or than half of the largest, gets memory of its own.
- A block goes back to the driver when nothing in it is used any more. One block of each kind of
  memory is kept until memory is short, also for something else than a buffer.

Make `memory_block` smaller if other programs should get freed memory back sooner.
