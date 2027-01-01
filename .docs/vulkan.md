# The Vulkan backend

`src/backend/vulkan/` runs kernels on the devices of Vulkan, and `src/compile/spirv/` writes
them as SPIR-V. Neither has a dependency: `backend/vulkan/api.rs` declares the part of Vulkan that
is used, as its header does, and the loader is found while the program runs.

| File | |
|---|---|
| `compile/spirv/` | `Writer`: a kernel as a module. `module` puts a module together, `operations`, `memory` and `control` write what kernels are made of, `grammar` has the numbers |
| `backend/vulkan/api.rs` | Structures, constants and tables of functions |
| `backend/vulkan/context.rs` | The instance, which devices can be used, and a device that is open |
| `backend/vulkan/memory.rs` | Memory of the driver, divided among buffers |
| `backend/vulkan/queue.rs` | Work in batches, in its order |
| `backend/vulkan/surface/` | Pictures in windows |

## What a device needs

Vulkan 1.2 and no extension, but for [windows](#windows). Features: `bufferDeviceAddress`,
`shaderInt8`, `shaderInt16`, `shaderInt64`, `storageBuffer8BitAccess`, `storageBuffer16BitAccess`.
Properties:
`shaderSignedZeroInfNanPreserveFloat32` and `shaderRoundingModeRTEFloat32`. A device without one
of them is not listed.

`f64` is used where a device has `shaderFloat64` and the same two properties for 64 bits, and
`shaderRoundingModeRTEFloat16`. Atomic operations of 64 bits need `shaderBufferInt64Atomics`.

**Why rounding is asked for.** Without `RoundingModeRTE` Vulkan lets a device round each result to
either side, and without `SignedZeroInfNanPreserve` it may take every float for a number. A module
declares both for the floats that it has.

**What is added for a device.** A module is written from the kernel alone, so that a build script
can write it without a device. When it is given to a driver, `Module::declare` adds what the device
wants to hear about floats:

- With `roundingModeIndependence` `NONE` (Intel's drivers), the rounding of all three sizes, as the
  specification asks for there. This was not run on such a device yet.
- With `shaderDenormPreserveFloat32`, that very small floats stay what they are. RADV is exact with
  it. llvmpipe does not have it, and takes them for zero, as `.docs/decisions.md` leaves open.

## The module

- **One compute shader, workgroups of 64 along x.** `Id` is the position that Vulkan gives plus
  the base of the arguments. An invocation whose position along x is not below what is left of the
  grid returns at once: the last workgroup may reach beyond. Grids that are tall and thin start 63
  idle invocations for each one that works; kernels for pictures do not have that shape.
- **Arguments are an address.** The one push constant is the address of the block of arguments,
  and buffers are addresses in the block (`PhysicalStorageBuffer64`). So no descriptor is bound,
  a kernel takes as many buffers as it likes, and one path serves blocks of every size. Push
  constants alone hold 128 bytes on some devices: the header and six buffers.
- **Integers are types without a sign**; instructions say whether they read one. So `u32` and
  `i32` are one type, and a bitcast between them is nothing.
- **Variables and arrays are variables of the function**, and loops need no `OpPhi`. Statements
  after a `Return`, `Break` or `Continue` are not written, and a block where no way meets again
  ends with `OpUnreachable`.
- **What SPIR-V leaves undefined is written out**: divisors of zero and the least number by -1,
  remainders (Vulkan only defines them for positive numbers), distances of shifts, conversions of
  floats beyond the integer, `min` and `max`. Bits are counted with the instructions for 32 bits,
  which are all that Vulkan has.
- **Loads that `Checks::pin` marks are `Volatile`**: the driver may not read twice.
- **Atomic operations are refused where the scalar may lie across words** (a stride or offset that
  is no multiple of its size). Nothing says what a device does there.

## Memory

Buffers lie on the device (`DEVICE_LOCAL`), and the host reaches them through copies. Memory that
both reach was considered: on a graphics card it is either memory of the host, which kernels
reach slowly, or a window into the card that not every driver offers. One way for all devices
costs integrated ones a copy.

- **Blocks.** Drivers allow some thousands of allocations. `Allocator` takes blocks of 16 MiB with
  one `VkBuffer` each and divides them; what is larger than 4 MiB gets a block of its own. One
  shared block that nothing is in is kept, so that a program that makes and drops buffers in
  turns does not wait for the driver each time.
- **Zeros.** A new buffer is filled by the device, in the order of the queue. The driver's memory
  may hold what was there before, and so may a block.
- **Copies** go through memory of the host in pieces of 32 MiB. A write returns when it is
  recorded; a read waits.
- **Who keeps what.** Work holds the `Allocation`s that it uses, and `VulkanMemory` holds one too:
  a range goes back to its block when the last of them is gone. Every object holds the `Context`,
  so the device is destroyed last, in whatever order things are dropped.

## The queue

Everything goes through `Queue`, under one lock: runs, copies, fills. Commands are recorded into
a batch (a command buffer, a fence, and memory for blocks of arguments).

- **When a batch starts.** At once if the device has nothing to do; else it collects what is asked
  for until the device is done, the batch is full, or somebody reads or waits. So one run starts
  without delay, and ten thousand small runs in a row take 2.6 microseconds each on an RX 9060 XT
  (a run that is followed by a read takes 49).
- **A barrier before every run and copy.** It is cheap, and no command has to know what the one
  before it wrote. The parts of one grid have none between them.
- **At most four batches are with the device.** More would let the memory of copies that are not
  done grow without a limit.
- **Proof.** The last command of a batch writes its number into memory of the host. RADV signals
  the fences of work that a reset of the GPU threw away, without an error; the number is then
  missing, and the device counts as lost. This is not a guess: tests that kept the GPU busy for
  more than two seconds had their work thrown away, and found out this way.
- **Errors.** One that leaves the order of the work broken (a submission that failed, a lost
  device) ends the queue: everything after it fails with the same error.
- **A family of queues for compute alone** is taken where there is one. Kernels then do not wait
  for the pictures of the system, nor they for kernels.

The validation layer (`DeviceOptions::validation`) reports to the standard error stream, and its
first message becomes the error of every `read` and `wait` that follows.

## Windows

`VulkanPresenter` copies pictures to the images of a swapchain. `Instance` turns on the extensions
for windows that the system has, and `Context` turns on `VK_KHR_swapchain` where the device has it.
A system without them still computes, and a `Surface` is `Error::Unavailable` there.

- **Size.** `prepare` asks the driver what the window takes each time, which also tells a window
  that is minimized. Where the system dictates no size (Wayland), the window becomes as large as
  the picture, and nothing is scaled.
- **Another swapchain** is made when the size changes, or when the driver asks for one. A driver
  that calls the new one suboptimal, too, is not listened to again until the window changes:
  Android's says so for as long as the screen is turned.
- **The copy** is the last command of a batch that is given to the device at once. That batch waits,
  where it copies, for the semaphore that says that the window is done with the image. The barrier
  before each later run and copy waits for the copy, so the buffer can be drawn over at once.
- **Two kinds of semaphores.** Batches hold those that they wait for, and one that no batch holds is
  free again. Those that the window waits for belong to one image each: no fence tells when the
  window has seen one, but an image that comes back does.
- **Before a swapchain goes**, the queue is idle. Vulkan counts what a present waits for among the
  work of its queue, so nobody uses the images and semaphores then. The fences of
  `VK_KHR_swapchain_maintenance1` would say the same without waiting for other work, too. But not
  every driver has it, so this way would stay beside it.
- **Nothing waits for a window for long.** One that gives no image back for a second gets no
  picture. (Mesa can still wait in `vkQueuePresentKHR` for a hidden window, with compositors that
  have no `wp_fifo_v1`. The specification forbids that, and `vsync` off avoids it.)
- **The queue for compute alone shows the pictures itself.** Mesa lets every family with graphics,
  compute or copies do that. Where a driver does not, `Surface` gets `Error::Unavailable`. A second
  queue for windows was considered: it would need semaphores between the two for every frame, and
  every device would have it, whether it shows something or not.

`surface/tests.rs` takes images back from a window that is not there
(`VK_EXT_headless_surface`) and compares their bytes, and answers in place of the driver. With
`VK_LAYER_VALIDATE_SYNC=1` the layer also looks for barriers that are missing.

## Faults of drivers

Found with `tests/operations.rs` and the random kernels, on Mesa 26.3. Each has its form in
`spirv/operations.rs`, with a comment.

| Driver | Fault | What the writer does |
|---|---|---|
| RADV | The quotient of an `i16` or `i8` and its least number, as a constant, compares as something else than what it is | Small integers are divided as 32 bits |
| RADV | The root of an `f64` below zero is an infinity | A NaN is chosen for them |
| llvmpipe | `RoundEven` of an `f64` gives the lower integer for every half | Made of `Floor`, `Ceil` and comparisons |
| llvmpipe | `Trunc` of an `f64` leaves a half above 2^51 | `Floor` or `Ceil`, by the sign |
| llvmpipe | A known zero divided by a float is zero also where it is a NaN or negative; a float divided by a known zero is not defined | Made of the signs and a comparison |

What the writer cannot mend, and tests therefore leave open for devices that are not processors
(`Abilities` in `tests/common/random.rs`):

- **Quotients of floats.** RADV multiplies with the reciprocal: results are up to some units of
  the last place off, and zero where the reciprocal of the divisor is too small for a float.
- **Subnormals** (above).
- **Long work.** The driver of an RX 9060 XT gives one batch about two seconds and then resets the
  GPU, which also loses the work of other programs. Sums of floats are loops of exchanges
  (`ViewMut::atomic_update`): a million invocations that all add to one element took longer than
  that. Twenty thousand take a tenth of a second.
