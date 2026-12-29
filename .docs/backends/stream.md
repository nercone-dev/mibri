# CUDA and HIP

The drivers of NVIDIA and AMD have the same functions under nearly the same names. `backend/stream/`
is written once for both, with a table of these functions (`StreamFunctions`). `cuda.rs` and
`hip.rs` find the devices and describe them, and each has a `StreamCompiler` that makes a module of
a kernel.

| File in `backend/stream/` | |
|---|---|
| `driver.rs`, `device.rs` | The functions, what their error numbers mean, and whether a device is lost |
| `queue.rs`, `event.rs` | A queue is a stream of the driver. An event at the end of each submission tells when it is done |
| `memory.rs`, `reclaimer.rs` | Memory, and when it is given back |
| `program.rs` | Modules, each with one kernel |

A stream runs in order, so barriers need nothing.

The thread that calls Mibri has this device as its current one afterwards. Programs that use CUDA or
HIP themselves set theirs again.

## CUDA's kernels

CUDA gets PTX from `compile/ptx/`, which the driver itself compiles. NVRTC would need the toolkit to
be installed.

GPUs older than `sm_70` are not listed. Their lanes can only exchange values while the whole warp is
in step, which no kernel can be sure of.

ZLUDA accepts more than NVIDIA does. `atom.add.s64`, for example, does not exist, but ran.

## HIP's kernels

HIP gets C++ from `compile/c/` through HIPRTC, which belongs to ROCm's runtime. Generating AMD's
assembly would mean a compiler backend for each generation of GPUs.

**Options** (`Format::options`):

| | |
|---|---|
| `-ffp-contract=off` | Kernels say themselves what is fused |
| `-fno-strict-aliasing` | One buffer can be seen as elements of several types |
| `-fno-finite-loops` | Loops need not end ([metal.md](metal.md#kernels) tells what happens otherwise) |
| `-fno-strict-float-cast-overflow` | A cast gives what Rust's `as` gives, in one instruction instead of several branches |

**Shuffles.** `__shfl` goes through the memory of the workgroup. A shuffle from a lane that is known
when the kernel is compiled is a `readlane`, which is one instruction.

**`long` has 32 bits on Windows**, and HIP's compiler takes that over for the device. Kernels use
types of their own (`mibri_long`), made of `long long`.

**Code has to stay.** HIP does not copy the code of a module
(`hsa_code_object_reader_create_from_memory`), so `StreamProgram` keeps it until the module is
unloaded.

**HIPRTC on Windows** is a library whose name has the version in it
(`RuntimeCompiler::library_name`). It is not a part of `amdhip64_6.dll`: if looked for there, no
device is ever found.

**Dispatches.** The driver multiplies groups by their size with 32 bits, and starts what is left of
that. `Target::max_invocations` keeps parts of a dispatch below this.

## Matrix units

WMMA on `gfx1200` and `gfx1201`, `mma.sync` from `sm_80` on. Both spread a tile over the lanes in a
fixed way (`prelude.hip`, `PTXWriter::parts`).

Loading the elements of a WMMA tile through a register for each half, so that no load waits for
another, looked better in machine code and was a third slower. Measure such changes several times,
and in turns with the old code: the card's clocks change results by a factor of two.

## Queues and events

**Indirect dispatches** do not exist. The submitting thread waits, and reads the size
(`StreamQueue::read_groups`). Others can still ask for progress, and use other queues.

**Waiting** asks for the event and sleeps in between (`Event::wait`). The first 500 microseconds are
spent awake, so that short work is noticed at once. Later the sleeps are a sixteenth of the time
that has passed, and a millisecond at most. The driver's own way is worse: `hipEventSynchronize`
keeps a processor busy to the end, also for events made with `hipEventBlockingSync` (ROCm 7.2 waits
with `BusyWaitSignal`), and a second thread of the runtime with it.

**Events before streams.** `hipEventQuery` and `hipEventDestroy` read the stream that the event was
recorded in, also after `hipStreamDestroy`. With ROCm 7.2 this ended programs now and then, by a
signal or by an exception of C++ that Rust cannot catch. CUDA allows it. A `StreamQueue` that is
dropped therefore lets go of its events before its stream, those of the `Reclaimer` too
(`Reclaimer::forget_stream`). How often it crashed depended on what else ran. What showed it for
certain was a library before the driver's functions that counts such calls.

**The event is made before the first command** of a submission. If there is no memory for it at the
end, everything has run, but `submit` would have to say that it failed, and a program that tries
again would do its work twice.

**Uploads.** Streams have no order among each other. As on every backend, a queue waits for the last
write of the host that went through the device's own queue (`Device::last_upload`).

## Memory

**Freeing waits for all streams.** `hipFree` does so, and stops other threads that allocate
meanwhile; `cuMemFree` may do so, too. Freeing on another thread was tried: with work always under
way, one frame still took as long as all of the work. So a `Reclaimer` frees when nothing runs, and
until then gives the memory to new buffers of about the same size.

- A thread looks for such a moment only while there is something to free and work goes on.
  `Device::wait` frees what is left (`Backend::settle`). A thread that freed while the program ended
  crashed now and then, in what the driver had taken down already.
- If more than an eighth of the device's memory waits, it is freed at once.
- Memory pools of the drivers (`hipFreeAsync`) would do all this as well, but not for memory of the
  host.

**Atomic operations on memory of the host.** It is coherent (`hipHostMallocMapped`), and HIP's
compiler takes for granted that atomic operations do not reach such memory. Before the RX 9000
series some of them do nothing there ([docs/platforms.md](../../docs/platforms.md)).
`-fatomic-fine-grained-memory` would turn all atomic operations into loops, also those on memory of
the device. Memory that is not coherent (`hipHostMallocNonCoherent`) could not be tested: there was
no such GPU.

**Memory of the host is imported once at a time** (`StreamDriver::imported`). CUDA refuses a second
registration of the same pages. The source of ROCm 7.2 does not, and gives the address of the first.
Whichever buffer went first would take the memory from the other.

## Textures

They live in plain memory in packed rows, and sampling is code (`texture/texels/`). CUDA's texture
units are not exact to half a pixel, and the rasterizer could not write arrays in the same way on
both.

## Failures

An event whose driver cannot answer does not count as over, because the memory of work that still
runs would be freed. After ten seconds of this, or if the driver says so, the device counts as lost
(`Event::is_done`), for everybody at once
([decisions.md](../decisions.md#a-device-is-lost-once-for-everybody)).

A fault in a CUDA kernel makes the driver refuse everything afterwards. Mibri reports the error from
then on, and does not try to recover, because all buffers are lost.
