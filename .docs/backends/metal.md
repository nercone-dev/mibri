# The Metal backend

Each submission is a command buffer. An `Encoder` turns its commands into those of Metal, which has
an encoder for each kind of work: kernels, copies, and passes. When the buffer is done, the shared
event of its queue gets its number, and that is what others wait for.

| File in `backend/metal/` | |
|---|---|
| `context.rs`, `table.rs` | The device, libraries of code, and the tables where kernels find textures and samplers |
| `memory.rs`, `texture.rs`, `program.rs` | Buffers, textures and samplers, pipelines |
| `queue.rs` | Submissions, and waiting for them |
| `encoder/` | Commands: `transfer` has copies and fills, `render` the passes |
| `surface.rs` | The layer of a window |

Kernels are translated to MSL by `compile/c/`, which also has the definitions that every kernel gets
(`prelude.metal`, and `tensors.metal` for matrix units).

## Devices

The GPU has to be of the families Apple7 and Metal 3, for addresses of buffers (`gpuAddress`),
resource ids and SIMD-group functions. The system has to know math modes.

GPUs of simulators are of the family Apple2, with argument buffers of tier 1. Sampling through a
table of resource ids gave 0 there, without an error. They are not listed, and neither are Apple TVs
before the third 4K one.

## Kernels

**Math mode.** Kernels are compiled with `Safe`. The other modes may assume that there are no NaNs,
and may reorder sums.

**Loops that need not end.** C++ lets a compiler assume that loops end unless they contain atomic
operations, fences or the like. After `while i >= x.len() {}` it may believe `i < x.len()`, and drop
the check of `x[i]`. With HIP this wrote outside of buffers from safe code, and MSL is C++, too.
There is no option against it, so each `while` contains a relaxed fence of the thread alone
(`CWriter::repeat`).

- The fence costs nothing that could be measured. A counter of 64 bits took 40 to 100 % more time in
  short loops, and a `volatile` variable 90 %.
- That the fence is still there after compiling shows in empty loops, which take twice as long. Do
  not test it with an endless loop: it stops the screen.

**Aliasing.** MSL has no option against strict aliasing, and `Buffer::cast` lets a kernel see memory
as two types. Nothing that was tried gave wrong results.

**Faults of Apple's compiler.** Random kernels found these, and the prelude goes around them:

| Fault | Way around |
|---|---|
| Divides numbers that it knows wrongly near 2^32, also as 64 bits | `mibri_divide` |
| Counts the bits of an extended `short` in 16 bits only | `mibri_count_ones`, `mibri_leading_zeros` |
| Makes 65504 of what is too large for a half, in large kernels | `mibri_narrow` |

Long chains of selections, each made of the one before, can keep it busy for ever. The sum over a
subgroup with missing lanes was one of 32.

### Libraries that a build script makes

`Tools::metal_library` calls Xcode's compiler. A library names the oldest system it is for. With
tensors that has to be 26.2, because Apple's headers choose the implementation by it
(`__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2`), and for 26.0 and 26.1 factors that the kernel
loaded itself are not there. The compiler says nothing, and all products are wrong.

`xcrun metal` may not find the toolchain though it is installed. Set `TOOLCHAINS` to the identifier
that `xcodebuild -showComponent MetalToolchain` prints. Without it the kernels stay source, with a
warning only, and no library is tested.

## Matrix units

Every GPU multiplies SIMD-group matrices of 8 x 8. GPUs from the M5 on have matrix units in their
cores, which Metal 4 offers as tensor operations. Their source code comes with the system
(`MetalPerformancePrimitives`) and is compiled into the kernels that have such tiles, which takes
about 0.15 s more for each. An M5 multiplies `f16` nearly three times as fast with them as with
SIMD-group matrices, and `f32` a third faster.

- Which elements a lane holds is up to Metal, and must be asked for. Nothing may rely on what an M5
  does.
- Elements are kept in plain arrays, and only moved to a cooperative tensor for the product. A
  tensor that lived as long as its tile made products several times slower.
- Products that read their factors from memory themselves are another fifth faster. They would need
  an operation of their own in the kernel language, and are not used.
- Metal also allows tiles of 16 x 32 x 16. An M5 gives wrong sums of `i8` with them
  (`tests/tiles.rs` found it on macOS 27.2), and for halves SIMD-group matrices are faster.
- Products of `f16` are added up as `f32` (`simdgroup_multiply_accumulate` takes a mixture). Sums of
  `f16` were as fast, but 5000 ones made 2048.

## Commands

Compute encoders use concurrent dispatch, with a memory barrier for each `Command::Barrier`. Within
the other encoders Metal keeps the order itself.

**Small copies and fills.** To change from one encoder to the other and back takes 30 microseconds.
Fills and copies of up to 1 MiB that come after a kernel are therefore kernels, too
(`TransferKernels`). So are those that Metal does not have: fills with words whose bytes differ, and
copies of parts of words. A device that may not use the JIT copies with Metal's own command.

**Submissions under way.** A queue may have 256. Metal's own limit of 64 made the next one wait, and
with 1024 a program that never waited held 240 MB of command buffers.

**Waiting for other queues.** The device does not wait for their events, because macOS ends a
command buffer that has waited for five seconds as if it had failed. Work that has to wait takes its
place in the queue (`enqueue`), and is committed when a listener hears of the last event
(`WaitingWork`). That takes 16 microseconds longer, and some 50 while processors are busy.

**Waiting on the host** uses the shared event. `waitUntilCompleted` wakes the thread 185
microseconds after a small dispatch was submitted, the event after 70. Whether the work failed is
only known from the command buffer, some microseconds later, so the thread stays awake for that
(`MetalQueue::SETTLING`).

**Lost devices.** `MTLCommandBufferError::AccessRevoked` means that the system lets the process use
the GPU no more, after too much work that hung. It is `Error::DeviceLost`, as is a device that was
removed.

## Memory and textures

**Tables.** Textures and samplers are found by number in tables of `MTLResourceID` (`Table`) that
are bound to every encoder. Putting the resource id itself into a buffer as `u64`, and
reinterpreting it in the shader, was tried. It works for textures by accident of the implementation,
and gives samplers without their mip filter and address mode.

**New textures** are not filled with zeros by Mibri, though `docs/rendering.md` promises them:
memory comes from the system empty, also if the program just let go of some. Apple documents that
for buffers only. 2112 textures that were made where others with contents had been held nothing but
zeros.

**Storage textures** cannot be read reliably after a write in the same kernel, not even by the same
invocation. With `fence()`, and with `memory_coherence_device`, tests on an M5 still read old texels
where other threadgroups write next to them. The user documentation calls it undefined on every
backend.

**Depth textures** are read through a view that gives (depth, 0, 0, 1), as on Vulkan
(`MetalTexture::depth_view`).

**Freed later than expected.** A command buffer holds its resources for some microseconds after it
is done, so an `MTLBuffer` may outlive `Fence::wait` by that. The GPU does nothing with it any more.

## Windows

On systems other than macOS a layer does not follow its view, so `MetalSurface::configure` moves it.
