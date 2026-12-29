# The Vulkan backend

Kernels get buffers as addresses, and textures and samplers as numbers in one descriptor set. All
that changes from one dispatch to the next are therefore the pipeline and the arguments. Arguments
are push constants if they fit, up to 256 bytes, and otherwise the address of a buffer that holds
them.

| File in `backend/vulkan/` | |
|---|---|
| `context/` | How a device is opened: `instance`, then what it can do (`extensions`, `features`, `properties`, put together in `abilities`), then what all parts share (`families` of queues, `descriptors`) |
| `allocator.rs`, `memory.rs` | Memory of the driver, divided, and the buffers in it |
| `program.rs`, `texture.rs` | Pipelines, textures and samplers |
| `queue.rs`, `timeline.rs` | Submissions, and how far they have come |
| `encoder/` | Turns commands into those of a command buffer |
| `surface/` | The images of a window |

Kernels are translated to SPIR-V by `compile/spirv/`.

Vulkan on Apple's systems (MoltenVK) is not used, as Metal is there.

## Devices and extensions

A device needs Vulkan 1.3, or 1.2 with some extensions: buffer addresses, descriptor indexing,
timeline semaphores, dynamic rendering, `synchronization2` and control of the size of subgroups.
`Features::is_enough` and `Properties::is_enough` have the whole list. `Extensions` says of each
extension what it is for.

Version 1.1 was considered. Drivers that stayed there mostly lack buffer addresses, without which
nothing works.

**One way for 1.2 and 1.3.** What 1.3 took over from extensions is asked for with the structures of
the extensions (`Promoted`), which work in both versions. Only names of functions differ
(`Promoted::FUNCTIONS`): `ash` puts a function that ends the program in place of one it does not
find. Modules are SPIR-V 1.5 for 1.2, and name the extensions that 1.6 contains.

To test the way for 1.2 on a newer driver, let `Instance::new` ask for 1.2 (where it says
`version.min(..)`). The validation layers then report every use of what is not in it.

The functions of an extension for windows may only be called if the loader has it
(`Extensions::has`).

`DeviceOptions::validation` turns the validation layers on, as the tests do
([testing.md](../testing.md#validation-layers)).

## Kernels

**Subgroups.** A pipeline of a kernel that uses subgroups fixes their size, because the kernel was
recorded for it. The size is only asked for where a device has several
(`SubgroupSize::is_asked_for`). If asked for, `maxComputeWorkgroupSubgroups` limits the workgroup,
and Mesa's lavapipe, which has one size of 4 lanes, would refuse every reduction, scan and sort.

**Memory model.** Kernels with matrix tiles use the Vulkan memory model, as their extension demands
(`SPIRVWriter::vulkan_memory`). All others use that of GLSL, which every driver has. They do so
without `Coherent`, and rely on barriers. The specification does not say in so many words that this
suffices; no driver was seen to differ.

**`Fma`.** `VK_KHR_shader_fma` gives one that rounds once. Without it GLSL's is used, which may
round twice ([language.md](../language.md#where-a-target-lacks-an-operation)).

**Rounding to halves.** `(x as f16) as f32` has to round `x`. Mesa's compiler leaves both
conversions out. So a half that was just rounded is converted by way of its bits
(`SPIRVWriter::rounded_halves`, `single_from_bits`). For all others that would cost much: AMD's
instruction for products of halves with a sum of `f32` is made of a conversion and a product, and
matrix products took a quarter longer without it. Two other ways were tried: `NoContraction` on the
conversions works as well, but the specification has it for arithmetic only, and `PackHalf2x16` cuts
digits off with RADV instead of rounding.

**Types.** Shared memory counts a `bool` as four bytes, as the specification does
(`Target::shared_words`, `Device::check_kernel`). Integers are unsigned types. Only the elements of
matrices have a signed type if they have a sign, because drivers list them so.

**No `VkPipelineCache`.** It only grows, while Mibri lets go of kernels, and drivers keep caches of
their own.

## Memory

**Blocks.** Drivers allow only some thousands of allocations, so `Allocator` takes large blocks and
divides them.

- One block of each kind of memory that nothing is in is kept until memory is short
  (`Allocator::trim`). If each went back at once, a program that makes and drops a buffer of 1 MiB
  while the other blocks are full would wait up to a millisecond each time instead of 0.3
  microseconds.
- Allocations are counted, imports too: beyond `maxMemoryAllocationCount` a driver may do anything.
- What finds no room in a block gets an allocation of its own before `OutOfMemory` is given. A
  nearly full card has room for a small buffer, but not for another block.

**Memory in common.** Where the processor and the GPU share their memory, `Purpose::Shared` asks for
memory that both reach (`DeviceInfo::unified_memory` promises it). The first type that suits the
device is not enough: on AMD's APUs, RADV lists some that only the device reaches before the others.
Whether memory is shared is told by its types and not by the kind of the device alone, as a virtual
one may have a graphics card behind it (`Description::is_unified`).

**Where buffers lie.** `Purpose::Upload` takes memory of the card that the host can write to, if
there is any. It is right for arguments, and for those who ask for `MemoryLocation::DeviceWrite`.
`MemoryLocation::HostWrite` is memory of the host instead: with `Purpose::Upload` the card would
fill with what was meant to stay outside. `DeviceWrite` is worth having for those who need it. A
program that streams weights to an RX 9060 XT while kernels run was 1.7 times as fast with it,
because copies out of the host's memory held up everything else.

## Submissions

All work goes through `VulkanQueue::run`: it finds out what a submission has to wait for, records
it, and gives it to the driver.

**Barriers.** `Command::Barrier` is for all stages and all memory. One for kernels and copies alone
made kernels that wait for each other 6 % faster on an RX 9060 XT (1.05 instead of 1.12 microseconds
each), and passes no faster. For so little, no barrier has to know what comes before and after it.

**Proof that work was done.** Each submission ends with writing its number to memory of the host
(`Timeline::proof`). When a device is reset, its semaphores are signalled as if the work were done,
and RADV says that the device is lost only when something is submitted. Without the number, results
that were never computed would be given out without an error. Some drivers even count to the end of
all numbers, so `Timeline` also compares with the last submission. If the semaphore and the number
say so, work counts as done, also if later work was lost. The number alone is not enough, as nobody
promises what is in memory once the driver itself says that the device is lost. All other work is
lost as soon as one queue has found out:
the specification promises an end for waits, but not that a semaphore's value ever changes again.

**Only a lost device ends work with an error.** A driver may have no memory to answer whether work
is done (`VK_ERROR_OUT_OF_HOST_MEMORY` of a wait). It is asked again, because taking that for an end
would free memory that the GPU still uses.

**Waiting** uses `vkWaitSemaphores` at once. Asking for the semaphore's value again and again first
takes a wait on an RX 9060 XT from 31 to 26 microseconds, and a processor meanwhile. A `VkEvent`
that the host looks at takes 20, but the specification does not say that the host may read results
once it is set.

## Textures and layouts

**The descriptor set** holds all textures and samplers, and lives as long as the device. It changes
while work runs that uses others of its descriptors. `descriptorBindingUpdateUnusedWhilePending`
allows that, which every device with `descriptorIndexing` has to have.

**First layout.** `VulkanBackend::initializer`, a queue of its own, gives a texture its first layout
when it is made. It also fills it with zeros, because the memory may hold what another texture left.

- The submission that uses a texture first cannot do this. With two queues that fill different
  levels of a new texture, the later transition could throw away what the other has written.
- A submission waits for the initializer only as far as its own textures need
  (`VulkanTexture::initialized`). Waiting for the last texture of all would tie work on every queue
  to that of the general one.

**Between uses** a texture is in the layout `GENERAL`, except for render targets, which have one of
their own where that can be faster (`VulkanTexture::layout_between_uses`). With
`VK_KHR_unified_image_layouts` all are in `GENERAL` all the time.

**Depths.** The host checks those that it writes to a texture. Without
`VK_EXT_depth_range_unrestricted`, copies of others than 0 to 1 are not allowed. What comes from a
buffer is up to the caller.

## Windows

`VulkanSurface::acquire` takes an image from the window system, the program draws to it as a
texture, and `present` gives it back.

**A picture is one submission.** Images of windows come without a layout, and have to go back in one
of their own. Nobody knows which submission is the last that uses a frame. So the first one takes
the frame over, and every one leaves it ready to be shown (`queue/frames.rs`). `present` only
signals the window system's semaphore, in a submission without commands. With submissions of their
own for the two changes, a GPU would have something to do for each. The triangle of
`examples/window` takes a quarter less processor time this way on a Ryzen 9 5900XT. An RX 9060 XT
works 2.1 % of the time instead of 2.2, which is as much as for `vkcube`.

**Order.** Whoever uses a frame waits for all other queues that did, because its layout changes each
time. The list of uses (`VulkanTexture::uses`) is locked meanwhile, and also tells which use is the
first. If others are not done when a frame is shown, or nobody drew at all,
`VulkanQueue::finish_frame` adds a submission. This has to come before the list goes to the image
(`Image::note`): a frame without uses counts as new, and what was drawn would be lost.

**Frames that are gone.** `LockedFrames::new` asks whether frames still have their image
(`VulkanTexture::check`) before anything is recorded, under the lock that `VulkanSurface::close`
needs to take them away. If only the commands asked, a list that is submitted after its window
changed its size would give the driver an image that was destroyed: safe code could end the program
with a signal.

**Replacing the swapchain.** This waits only until the work that used its images is over
(`FrameUse`) and the window system does not need its semaphores any more
(`VK_EXT_swapchain_maintenance1`; without it, the queue is waited for). Waiting for the whole
device, with all queues locked, would let a long kernel stop the window and everyone who submits.
With RADV (Mesa 26.3) that still happens: `vkDestroySwapchainKHR` itself waits there, and lets
nobody else submit.

## Faults of drivers

**llvmpipe**, Mesa's software rasterizer, which lavapipe is made of:

- It has room for 80 conditions inside of each other. It ignores further ones without an error, also
  those of bounds checks, or crashes. `Target::deepest` is 72 there.
- Its own atomic sums of `f32` are none (Mesa 25.0): 10,000 invocations that added to one number
  missed some each time. Exchanges are right, so sums are made of them
  (`Description::float_atomics`).

**Mesa 25.0**: making and dropping queues on many threads at once crashed in the driver now and
then. Its thread touched the semaphore of work that was over already. Newer versions count who uses
it.

## Known limit

Copying from a render target on one queue while another queue samples it changes the image's layout
under the sampling queue. With `VK_KHR_unified_image_layouts` nothing changes. On other devices,
`GENERAL` for all textures would avoid this at the price of compression.
