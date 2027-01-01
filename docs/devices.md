# Devices, buffers and pictures

A `Device` is a CPU or GPU that is open for work. This page is about choosing one, the memory on
it, how its kernels are compiled, and what can go wrong.

## Opening a device

`Device::new` opens the best device of the machine: a GPU if there is one, else the CPU. The CPU
is always there.

```rust
use mibri::Device;

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
println!("{}: {}", device.info().backend, device.info().name);
# Ok(())
# }
```

The person who runs the program can choose the backend with the environment variable
`MIBRI_BACKEND`, whose value is `metal`, `vulkan`, `cuda`, `hip`, `webgpu` or `cpu`.

To choose yourself, list the devices and open one:

```rust
use mibri::{Device, DeviceOptions};

# fn main() -> mibri::Result<()> {
for info in Device::list() {
    println!("{}: {} ({} MiB)", info.backend, info.name, info.memory >> 20);
}
let processor = Device::cpu()?;
let four = Device::open(&processor.info().clone(), DeviceOptions { threads: Some(4), ..DeviceOptions::default() })?;
# Ok(())
# }
```

`Device::list` loads the driver of every backend, which can take a tenth of a second.
`Device::new`, `Device::with_backend` and `Device::list_of` load only what they need.

A `Device` is a handle. Clones share the device, and threads can use it at the same time.

## Work is done in order

`Device::run` starts a kernel and returns; on a GPU the work may still be running then. Everything
that a device is asked for happens in the order in which it was asked. Whatever reads results
(`Buffer::read`) waits for the work before it, and `Device::wait` waits for all of it. Programs in a browser cannot
wait, and use [functions that end with `_async`](web.md#waiting-for-a-gpu).

## Buffers

A `Buffer<T>` holds elements in the memory of a device.

```rust
use mibri::Device;

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let zeros = device.buffer::<f32>(1000)?; // elements that are zero
let numbers = device.buffer_from(&[1u32, 2, 3, 4])?;
numbers.slice(1..3).write(&[20, 30])?;
assert_eq!(numbers.read()?, [1, 20, 30, 4]);
# Ok(())
# }
```

A buffer is a handle too: clones and slices share the memory, which is freed when the last of
them is gone and no work uses it any more. A kernel takes a slice like a whole buffer.

Kernels count with `u32`, so a buffer that a kernel takes has at most 2^32 - 1 elements.

## Pictures

An `Image<T>` is a buffer with a width and a height: its pixels lie in rows from the top. Kernels
take it as `&Image<T>` or `&mut Image<T>`:

```rust
use mibri::prelude::*;

#[kernel]
fn darken(source: &Image<Rgba8>, target: &mut Image<Rgba8>) {
    let id = Grid::id();
    let pixel = source.get(id.x, id.y);
    target.set(id.x, id.y, Vector4::of(pixel.x / 2, pixel.y / 2, pixel.z / 2, pixel.w));
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let source = Image::from_pixels(&device, 2, 1, &[Rgba8::new(200, 100, 50, 255), Rgba8::new(0, 0, 0, 255)])?;
let target = Image::new(&device, 2, 1)?;
device.run(darken(&source, &target), target.size())?;
assert_eq!(target.read()?[0], Rgba8::new(100, 50, 25, 255));
# Ok(())
# }
```

| In a kernel | |
|---|---|
| `image.get(x, y)` | The pixel, or zero outside of the picture |
| `image.nearest(x, y)` | The pixel, or the nearest one if the position (an `i32`) is outside |
| `image.sample(position)` | The colour at a place between pixels, mixed from the four around it |
| `image.set(x, y, pixel)` | Writes a pixel; outside nothing happens |
| `image.width()`, `image.height()`, `image.pixels()` | The size, and the pixels as a buffer |

`Color` has what kernels need for colours: bytes and floats, sRGB, luma, and one colour over
another.

## Engines: how kernels run

A device takes the first of these engines that can run a kernel:

| `Engine` | | CPU | GPUs |
|---|---|---|---|
| `Precompiled` | The kernel was compiled together with the program, by [a few lines of a build script](precompiling.md). This is recommended | Yes | Yes |
| `JIT` | The kernel is compiled when it is first used | On [x86, ARM and RISC-V](platforms.md#processors-with-the-jit), with the feature `jit`, on systems that let programs make code | Yes, by the driver |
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

All engines give the same results.

## Threads for your own work

The CPU backend divides its work among threads with a `Pool`, which programs can use for work
that is no kernel:

```rust
use mibri::Pool;
use std::sync::atomic::{AtomicU64, Ordering};

let pool = Pool::with_all_cores();
let sum = AtomicU64::new(0);
pool.run(1000, |i| {
    sum.fetch_add(i as u64, Ordering::Relaxed);
});
assert_eq!(sum.into_inner(), 499_500);
```

## Errors

Functions return `mibri::Error` when something is wrong with the arguments, the kernel or the
device:

| Error | |
|---|---|
| `Invalid` | What was asked for means nothing: an argument of another device, a size that does not fit |
| `Unavailable` | The backend or device does not exist on this machine, or lacks what was asked for (`f64` on Apple's GPUs) |
| `Compile` | No engine that is allowed could compile the kernel. The message says why each did not |
| `OutOfMemory` | The device or the host has no room |
| `DeviceLost` | The device failed, and does nothing any more |
| `File` | A file could not be read or written |

Work on a GPU can also fail after it was started. The next call that waits for it gets the error.

Mistakes in Rust code that no input can cause, as a slice outside of a buffer, panic, as they do
for Rust's own slices.
