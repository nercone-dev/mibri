# Running kernels

## One kernel

`Device::run` runs one kernel. Its second argument is the [size of the
dispatch](#how-many-invocations).

```rust
use mibri::prelude::*;

#[kernel]
fn double(values: &mut [f32]) {
    values[Global::id().x] *= 2.0;
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let values = device.buffer_from(&[1.0f32, 2.0, 3.0])?;
device.run(double(&values), 3)?;
assert_eq!(values.read()?, [2.0, 4.0, 6.0]);
# Ok(())
# }
```

`run` returns as soon as the work is submitted. `Buffer::read` waits for it by itself.

## Several commands together

`Commands` collects several pieces of work, which start faster together:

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

Commands act as if they ran one after the other. Mibri knows what each one reads and writes. It
makes those wait that depend on each other, and lets the others overlap.

| Command | |
|---|---|
| `dispatch(kernel, size)` | Runs a kernel |
| `copy(&from, &to)` | Copies all of a buffer to the start of another |
| `write(&buffer, &data)` | Copies data of the host to the start of a buffer. The data is copied into the list at once |
| `fill(&buffer, value)`, `clear(&buffer)` | Sets every four bytes to a `u32`, or all bytes to zero. The size must be a multiple of four bytes |
| `render(&targets, draw)` | Draws, see [rendering.md](rendering.md) |
| `write_texture`, `copy_buffer_to_texture`, `copy_texture_to_buffer` | Copy texels, see [rendering.md](rendering.md#textures) |
| `wait_for(&fence)` | Starts the list only after [work of another queue](#several-queues) |

[Algorithms](algorithms.md) are recorded into the same lists.

## How many invocations

| Size | Runs |
|---|---|
| `1000`, `[64, 64]`, `[8, 8, 8]` | That many invocations along x, y and z |
| `Dispatch::Groups([x, y, z])` | That many [workgroups](kernels.md#workgroups) |
| `Dispatch::Indirect(buffer)` | As many workgroups as the first three elements of a `Buffer<u32>` say when the kernel starts. The device itself can have written them |

A kernel whose invocations work together needs a multiple of its workgroup size.

An axis can have up to 2^32 invocations, rounded up to whole workgroups. With Metal it has to be
fewer than that.

Limits of `Dispatch::Indirect`:

- The number of groups along an axis is cut to what the device can start at once, which is 65535 on
  some devices. Other sizes are divided into several dispatches where necessary.
- With CUDA and HIP, `submit` waits for the work before it, because these interfaces have no such
  dispatch.

## Fences

`submit` returns a `Fence`, which tells when the work is done:

| | |
|---|---|
| `fence.wait()` | Waits, and gives the error if the work failed |
| `fence.wait_timeout(duration)` | The same, but gives `Error::Timeout` after that time |
| `fence.is_done()` | Asks without waiting |
| `device.wait()` | Waits for everything that was submitted to the device's own queue |

`submit` itself returns at once, with these exceptions:

- `Dispatch::Indirect` with CUDA and HIP waits for the work before it.
- A list that waits for a fence of a device of another backend waits for that fence first.
- If another thread is in the middle of `Buffer::read` or `write`, a list that uses the same bytes
  waits for that copy. Two that only read do not wait for each other. If the copy goes
  [in pieces](buffers.md#large-buffers), every list for the device's own queue waits for it.
- With Metal, 256 submissions can be under way in a queue. The next one waits for the first of them.
- On systems without threads, such as WebAssembly, the CPU backend does the work itself.

If `submit` gives an error, nothing of the list has run, except with CUDA and HIP: their drivers
take one command after the other, and may refuse one in the middle.

## Compiling before the first use

A kernel is compiled when it is first dispatched. This takes from a millisecond (CPU, Metal, Vulkan)
to a good part of a second (HIP). `Device::prepare` compiles it earlier, for example while the
program loads, and other threads may call it. To compile kernels when the program is built, see
[precompiling.md](precompiling.md).

## Reusable plans

If the same work runs for every frame or iteration, record it once and call `Commands::finish`. It
gives a `Plan` that you can submit any number of times. This example processes the two halves of a
signal in parallel:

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

What can change from run to run:

| Fixed when recorded | Read at each run |
|---|---|
| Kernels, and their scalar arguments and constants | The contents of buffers and textures |
| Which buffers, slices, textures and render targets are used | The counts of `Dispatch::Indirect` |
| All other dispatch sizes | |
| The data given to `Commands::write` and `Commands::write_texture`, which is uploaded again at each run | |

- Put a parameter that changes for each frame into a small buffer.
- For a window, draw to a texture that stays the same, and use a separate pass for the current frame
  of the surface.
- Everything written by the host before `submit` is visible to that run, as with `Commands::submit`.
- `plan.submit_after(&[fence])` makes one run wait for more fences, such as those of an upload on
  another queue.

Details:

- A plan always runs on the queue it was recorded for. Each run has its own fence.
- A plan can move independent work forward. It respects overlapping reads and writes, including
  slices of the same memory. `batches()` tells how many successive groups it formed. The hardware
  decides what really overlaps within a group.
- A plan keeps its programs, buffers, textures, temporary memory, and the fences given to
  `wait_for`. Clones share them. They are released when all clones are dropped and the last run is
  done.

## Several queues

Everything above uses the device's own queue. `Device::queue` opens more. Queues of the kinds
`QueueKind::Copy` and `QueueKind::Compute` run beside rendering where the hardware can do that. Work
on different queues has no order, except where one waits for a fence of the other:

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

`Buffer::read` and `Buffer::write` follow the device's own queue only. Wait for the fences of other
queues before you use them.

| | `General` | `Compute` | `Copy` |
|---|---|---|---|
| Copies | Yes | Yes | Yes |
| Kernels | Yes | Yes | No |
| Render passes | Yes | No | No |

On some Vulkan devices only general queues can copy textures with a depth, and queues of the kind
`Copy` cannot copy parts of a texture.

## Work that takes long

Nothing else can use a GPU while a kernel runs on it, sometimes not even the screen. So systems end
work that takes too long. The device is lost then, for this program and sometimes for others.

- Windows allows two seconds. Linux with AMD's driver also allows two seconds (`lockup_timeout` of
  `amdgpu`); older kernels allowed ten and more.
- Each `Commands::submit` counts by itself. Divide long work into several submissions, and long
  kernels into several dispatches, of a tenth of a second or less.
- Give loops that depend on data a limit of their own. A kernel that never ends takes the device
  with it.

## When work fails

A failure of submitted work is reported in these places:

- by the fence of that work,
- by `Device::wait`, or `DeviceQueue::wait` for other queues. They give the first failure since the
  last call,
- by reading a buffer or texture that the failed work should have written, or a copy of it. The
  error comes once, unless something wrote there again in between.

Reading anything else gives no error, so one part of a program does not get the errors of another.
If a result matters, ask its own fence.

Details:

- Work that waits for a fence also runs if the work before it failed.
- Mibri cannot see which elements a kernel writes. A later kernel that takes the buffer as
  `&mut [T]` and succeeds counts as having written all of it. The buffer reports no error after
  that.
- A level of a texture is lost as a whole. Whoever reads any part of it gets the error, and writing
  a part does not make up for the rest.

[devices.md](devices.md#errors) lists the errors and what to do about them.
