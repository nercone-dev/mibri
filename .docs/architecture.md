# Architecture

How Mibri is laid out, and why. This directory is for people who change Mibri;
[`docs/`](../docs/README.md) is for people who use it.

| File | Subject |
|---|---|
| architecture.md | The way from source to device, modules, and the large decisions (this file) |
| [language.md](language.md) | The macros, the staged language, and the intermediate representation |
| [backends.md](backends.md) | What each backend does in its own way |
| [rendering.md](rendering.md) | Shaders, the rasterizer made of kernels, textures and windows |
| [algorithms.md](algorithms.md) | Reductions, scans, sorting and matrix products |
| [testing.md](testing.md) | Tests, the machines they need, and how to run them everywhere |

## From source to device

```text
#[kernel] fn        mibri-macros     turns syntax into calls of the kernel language
      |
kernel::*           records          an ir::Kernel when the kernel is first used
      |
ir::Validator       checks           types, visibility, placement
ir::Optimizer       cleans up        what every target gains from
      |
ir::Gatherer        rearranges       small workgroups for GPUs (`Device::variant`)
ir::loops           divides          loops, so that most rounds have nothing to ask
      |
compile::*          translates       to Rust, steps, MSL, HIP C++, PTX or SPIR-V
      |
engine::*           chooses          compiled with the program, compiled now, or interpreted
      |
backend::*          compiles, runs   through the driver of the device
```

Above the backends, `Device`, `Buffer`, `Texture` and `Commands` are the same for all.
`Commands` validates and records work. The scheduler produces a list with barriers
for immediate submission or a reusable `Plan`. The same queue code submits both.

| Module | Role |
|---|---|
| `kernel` | The kernel language: `Expr`, `Place`, `View`, control flow, textures. A file for each kind of type |
| `ir` | The kernel as data, its builder, validator, optimizer and constant evaluation. `ir::loops` and `Gatherer` rearrange kernels |
| `compile` | One translator for each target language. `c` writes both MSL and HIP C++, with the definitions that its code uses beside it, and `processor` has the three engines of the CPU, in a module each |
| `engine` | The ways a kernel gets to run (`Engine`), which of them a device may use (`Engines`), and where it finds code (`Supply`) |
| `precompile` | Kernels that are compiled with a program: `Precompiler` for build scripts, `Precompiled` in the program, `Profile` and `Format` of devices, `Fingerprint` of kernels |
| `system` | What systems and processors do in different ways: `Library` loads drivers, `System` and `MemoryStatus` ask for memory, `FloatMode` sets the rounding, and `AtomicU64` is there everywhere |
| `backend` | `Backend` and the traits of its objects (`object.rs`), the steps of work (`command.rs`), the backends of a build (`list.rs`), and their implementations. `stream` is what CUDA and HIP share, `idle.rs` a device that does nothing, and `recorder.rs` shows kernels to someone else |
| `device`, `buffer`, `texture`, `program`, `render`, `surface` | Device and resource handles, invocations, rendering and windows |
| `device/programs` | Device limits, argument checks and program caches for kernels and shader pairs |
| `commands/dispatch`, `commands/transfer` | Grid validation, indirect counts, staging and texture layouts |
| `commands/access`, `commands/schedule` | Resource ranges and dependencies across compute, drawing and transfers |
| `commands/plan`, `commands/queue`, `commands/losses` | Replay, submission, resource lifetime and failure propagation |
| `render/raster`, `texture/texels` | Rendering and textures for devices that have neither |
| `algorithm` | Kernels everyone needs |

All of these are public where they are useful alone: the intermediate representation
and the translators can be used without a device, and `Device::from_backend` takes a
backend from outside of the crate.

Large modules are divided by what their parts are about, and each part has the same name wherever there is one. Whoever changes
one of them finds the same place in the others:

| | Parts |
|---|---|
| Writers for GPUs (`compile/c`, `compile/ptx`, `compile/spirv`) | `control`, `memory`, `operations`, `tiles`, `types`, and `textures` and `interface` where the target has any |
| Writers for processors (`precompiled/source`, `jit/emit`) | `control`, `memory`, `arithmetic`, `atomic`, `subgroup`, `masks`, `values` |
| Backends (`backend/metal`, `backend/vulkan`) | `context`, `memory`, `texture`, `program`, `queue`, `encoder`, `surface` |

`Backend::texture`, `Backend::compile` and the like of these two only call the constructor of what they give. What it takes to make a
texture is in the file of the texture.

A module `x` is `x.rs`, with its parts in `x/`. `x.rs` holds what all parts share, or only names them, and exports what others use. So a
part can move without a change anywhere else.

## Decisions

### Three engines, in one order

| | CPU | GPUs |
|---|---|---|
| `Precompiled` | `compile/processor/precompiled`: Rust, by the compiler of the program | What `Precompiler` wrote |
| `JIT` | `compile/processor/jit`: Cranelift | Source from `compile`, by the driver |
| `Interpreter` | `compile/processor/interpreter` | |

A device takes them in this order (`Supply::code` for GPUs, `CPUBackend::program` for processors). What compiles
best comes first, and what works everywhere last. `Engines` can only take some away, not change the order: nobody has a
use for a slower one while a faster one is allowed, except to compare them, and `Engines::only` does that.

The engines of a processor know nothing of each other. They share the analysis of a kernel, the meaning of an
operation for one lane, and the tiles, which lie beside them in `compile/processor`.

An option that names what is allowed replaced one that only said whether kernels have to be precompiled. A program that must not
make code would have needed another one, and tests a third.

### Kernels are described at run time, from an embedded language

The macros do not compile anything. They turn a kernel into Rust code that builds the
kernel, which runs when the kernel is first used.

- The device is known then: lanes of a subgroup, matrix units, memory limits. A
  kernel can adapt to them, and the unused half is not even translated.
- Constants and types become part of the kernel, which is what fast matrix products,
  sorting and rasterization need.
- Building needs nothing but `cargo build` on a stable compiler.

Considered and not chosen:

- **Compiling Rust itself for GPUs** (rust-gpu, Rust-CUDA): needs a compiler backend that
  is tied to one nightly version, for each target.
- **A shading language with a translator** (WGSL, Slang, HLSL): kernels would not share
  types and constants with the program, and WGSL lacks pointers, 8-, 16- and 64-bit
  types and matrix units.
- **Building on wgpu**: its common denominator lacks buffer addresses, host memory
  imports, asynchronous copy queues and CUDA and HIP.

### What a program needs is compiled with it

Up to 0.6 Cranelift alone compiled kernels for processors at run time. Some systems (iOS, tvOS, watchOS, visionOS,
hardened programs) let nobody do that, so there was an interpreter as well, and users of just these systems got a tenth of
the speed. Cranelift also brought more than half of all crates, vectors of 128 bits only, and no way to other architectures.
But the compiler of the program is a far better one, and it is there anyway.

Cranelift was taken out when this came, and then put back as the feature `jit`. Without it, a program without a build script
was interpreted on every processor, which is the first thing that anyone tries. As a feature it costs those nothing who have all of
their kernels in the program.

A build script therefore runs the program's own work on `IdleBackend`, with the `Profile` of the device it is for.
Nothing has to be listed or annotated: kernels inside of algorithms and of the rasterizer, with all of
their constants, are seen like those of the user.

At run time nothing changes but the last step. A kernel is recorded, checked and optimized as always, and `Supply`
looks up its `Fingerprint`, the SHA-256 of the representation, of the `Format` and of Mibri's version. This costs microseconds.
The alternative was the key that `Known` uses (type, place in the source, constants), without recording. But a `TypeId` differs
between the build script and the program, the key does not say for which device a kernel adapted itself, and
code of an old source would be used without a word. FNV, as in `FileCache`, was not chosen since there the whole source
is compared, and here only the hash is kept.

Hashes are equal between the machine that builds and the one that runs: numbers are written in one byte order, and as many
bits (`Digest`). Where the constant folding of the host differs from that of the target, as in the last bit of `sin`,
the kernel is not found, which costs speed but never gives wrong results.

`IdleBackend` copies and fills, but runs nothing. What a program reads there is what it wrote. (A copy did nothing once, and a build script
that wrote through `Commands` read what had been there before.) A GPU whose compiler is not installed gets no code, with one warning for all
kernels, instead of ending the build.

Considered and not chosen:

- **The macro writes Rust for processors directly.** It knows no types and no other functions, only syntax. It would also
  need a second implementation of the whole language, for barriers and subgroups above all.
- **The build script starts `rustc` itself**, so that kernels are optimized in every profile. It would have to find the right
  options, linker and library for each target. A crate of its own with `opt-level = 3` does the same.
- **Shipping compiled algorithms with Mibri.** Their kernels depend on types, sizes and shaders of the user, and
  would make every program larger.
- **Registering kernels by themselves** (sections of the linker, constructors): black magic that not every platform has.
  A `static` in `DeviceOptions` does it.

### Few dependencies

What a crate does for Mibri has to be worth its weight. Cranelift is, but not for everyone, so it has a feature of its own. Gone are: `libloading` (`system/library.rs`: three functions of
the system), `gpu-allocator` with `log`, `presser` and `thiserror` (`vulkan/allocator.rs`), and `spirv`
(`spirv/grammar.rs`: the numbers that are used). The crates of `objc2` come without their default features. Kept are:

| | Why |
|---|---|
| `cranelift-*` (feature `jit`) | Machine code at run time for two architectures. A compiler of our own would be much code whose mistakes are hard to find |
| `half`, `bytemuck`, `raw-window-handle` | Types in the interface, which programs share with other crates. Rust's own `f16` is not stable |
| `ash` | The declarations of Vulkan. Not its loader |
| `objc2` and its crates, `block2`, `dispatch2` | Memory management and types of Objective-C, where mistakes by hand are hard to find |
| `syn`, `quote`, `proc-macro2` | For the macros. They are not in the program |

### Buffers are addresses

A buffer parameter is an address and a length in the argument block, on every backend.
There are no binding slots, sets or layouts, pointers can be stored in memory, and
all backends share one layout. The price is that Vulkan needs `bufferDeviceAddress`,
which Vulkan 1.3 guarantees.

### What stays the same between versions

[`docs/stability.md`](../docs/stability.md) says what 1.x promises. Decisions behind it:

- `ir`, `compile` and `backend` are public, but not stable. They follow the hardware, and a promise about them would keep new
  kinds of it out. To hide them was considered: tests, build scripts and backends from outside use them.
- Enumerations that users match on and that can grow are `#[non_exhaustive]`. Structures of options are not: a program could not
  write `DeviceOptions { threads: Some(4), ..DeviceOptions::default() }` then, which is how they are meant. That they may get fields is written down instead.
- What is stable has documentation without a gap (`missing_docs` in `lib.rs`) and `Debug`. The structures that
  `#[derive(KernelType)]` makes do without, and are silent about it in crates that ask for the same.
- The code that macros write calls parts of `mibri::kernel` that are no interface for people. So `mibri-macros` has to be of the
  same version as `mibri`.

### Loops ask before they start

A check costs little by itself, but a loop with one in each round is no loop that compilers make vectors of. In December 2026
kernels were compared with the same work in plain Rust and in MSL, written by hand. On one thread of an M5 the kernels of the CPU backend took up to
35 times as long. The checks were one reason, and the others were calls (one for eight lanes) and
fields of structures, which each lane loaded by itself. On Metal it was up to 30 times, for kernels with one invocation in a workgroup.

`ir::loops::Divider` changes the kernel, not the code that is made of it, so that all engines and backends gain:

- **The middle of a loop** (`middle.rs`), for processors. An index that is a `Line` (fixed terms, a constant, and a step
  for each round and lane) is inside of its buffer between two rounds, which are computed before the loop. So are the ones where a
  `min`, a `max` or a comparison changes. Between the latest start and the first end nothing is asked. What is before and
  after stays as it was, and gives zeros for what is outside.
- **Whole nests** (`nest.rs`). Dividing a loop of 16 rounds takes longer than the loop, and a compiler does not
  know the number of its rounds any more. A nest is asked once instead whether all of its indices are inside, by their
  least and largest numbers, and there is a second one with checks.
- **Several rounds at once** (`unroll.rs`), for GPUs. Mesa's compiler waits for the load of each round before the next one. A sum over
  bytes took 0.16 ms through Vulkan and 0.03 through HIP, whose compiler puts rounds together itself.
  Now it is 0.05, and products with vectors got twice as fast with both.

What must hold for this to be safe:

- The limits are computed with 64 bits, where nothing wraps, and an index is only taken for what it is in 32 bits if that is the
  same number. `Nest` keeps factors below 2^31, products below 2^32 and sums few (`DEEPEST`).
- The same values say where the middle is and where memory is reached. In code for processors, `Indices` makes the loads that
  they come from volatile, as before.
- Kernels are found by a hash of their contents, so nothing may depend on the order of a hash table.

- Lanes must not part where they work together: on a GPU a nest with subgroup operations or tiles is left as it is. Lanes at the end of a
  buffer took the other way once, and the sums of both groups were wrong.
- A constant can be written inside of a loop, so what is computed before the loop writes it again (`Values::before`).

`tests/nests.rs` compares random nests with the interpreter, for which nothing is rearranged. It came from an audit that found what no test had
seen: a loop from -10 to -3 with an index that does not change wrote behind the end of a buffer, from safe code.
`tests/loops.rs` puts a wall around each buffer: a read of the element before the first one gives zero often enough by
chance. Single mistakes in the limits were made on purpose, and each of them had to be noticed. Two were not at first: several conditions
in one kernel hid each other.

Considered and not chosen:

- **Checking on the host** whether a dispatch stays inside, and a second program without checks: two programs for each kernel, and
  time for each small dispatch. On GPUs what is left costs less than a tenth for the shortest kernels.
- **Assuming that indices are inside**, as shading languages do: safe code could read what is not its own.
- **Leaving it to the compiler.** LLVM divides loops for one condition, not for ten that may wrap.

### Checked by default

`Device::open` compiles bounds checks into kernels: loads outside give zero, stores do
nothing. Without them an index that is wrong could read or destroy the memory of other
buffers from code without `unsafe`. The builder leaves out checks whose index has a
known limit. `Language::unchecked` and `Device::open_unchecked` are the `unsafe` ways
out.

A checked load has no branch: outside, element 0 (which every view has) is read and
zero used in its place. With a branch around each load, drivers wait for one before they
start the next. Kernels that read much became up to twice as fast without. Stores and
atomic operations need the branch. Clamping their index was considered: it is cheaper on
some GPUs, but hides the mistake by changing another element.

What turns the checks off, or changes something else of the builder for a while, puts it back when it is dropped (`Reset`). It
was a statement after the body at first. A kernel that caught a panic inside of `Language::unchecked` went on without any checks,
in code without `unsafe`.

A variable or private array can only be used in the block it was declared in, or in blocks inside of
that (`Builder::expect_open`). Carried out of an `if` through a `Cell`, it held zero where the block did not
run, which as the handle of a texture led to a crash from safe code. Values were checked for this from the
beginning, variables were not.

The validator, and nobody else, refuses writes to parameters that a kernel takes as `&[T]`. Before, stores and
atomic operations looked by themselves, and tiles did not: `Commands` left out the barrier after them.

### What is `unsafe`

Safe code cannot make a device or the host touch memory it should not. Where Mibri cannot know,
the function is `unsafe` and says what has to hold:

| | Why |
|---|---|
| `PointerValue::view`, `HandleValue::open` | Addresses and handles in memory may be stale, or made of any bits |
| `KernelType::from_leaves`, `Merge::load` | They make a value of any bits, also a texture (`KernelType::PLAIN` says which types can take that) |
| `Language::unchecked`, `Device::open_unchecked`, tiles | No bounds are checked |
| `Device::import`, `Device::from_backend`, `QueueObject::submit`, `Builder::access` | The caller vouches for what is below or beside Mibri's checks |
| Implementing `KernelType` or `Variable` by hand | Offsets are believed |

Textures were elements of buffers themselves at first. Sampling one that had been dropped was a
use after free in safe code, so buffers now hold a `Handle`.

A `View`, a `Place` and the values of textures know the kernel they belong to
(`Builder::serial`). Values are numbers that every kernel has, so one that was carried into
another kernel through a `Cell` would name some other length there, and nothing would check the
bounds. For the same reason the builder never gives a number twice, not even one of a block that is
thrown away. Plain `Expr`s need no such mark: whatever they name, their type and visibility are
validated.

What the branches of an `if` give goes to variables that know their type (`Merge::Slot`). Once the slot was a plain
`PlaceBase`, which safe code can make of any element: a value of a larger type then wrote behind the end of a buffer.

`Buffer` copies bytes, not elements: a structure with `repr(align)` has the alignment of the host, which its place in
a buffer need not have.

Traits whose promises `unsafe` code relies on are sealed (`kernel/seal.rs`), those of numbers and `Merge` above all. `Merge` was
open once, and said in the documentation of `load` alone that a value has to be stored before. `Flow::if_else_leaving` relied on
its `PLAIN`, which was true unless somebody said otherwise: a type that forwarded to a texture kept to every word of the contract
and crashed. Sealed traits can also get more methods in 1.x.

A parameter `&[T]` is refused as the target of an assignment by the macro already (`Name::ReadOnly`), where the compiler shows the
place. The validator still looks at every kernel, as parameters go through functions.

The arguments of every invocation are compared with the parameters its body took (kind, size and
alignment of elements, access), also when the program was compiled before.

`Buffer::write` and `read` copy directly only while no queue of the device has work (`Activity`).
Otherwise the device copies, in order with its work. What is submitted while the host copies waits
for it only if it uses the same memory: once a lock kept all queues from submitting, so that loading
2 GiB stopped the picture for a tenth of a second. The host never waits for those who submit, which
can take long where a queue is full or an indirect dispatch has to be read.

### Types have the alignment of devices, not of the host

`KernelType::ALIGN` is the size of the largest scalar in a type. Rust's `align_of` is less on 32-bit x86, where
`u64` and `f64` lie at multiples of four bytes: arguments and structures made with it gave addresses that
SPIR-V and PTX say cannot be. A structure whose fields the host puts where no device could read them does not
compile. Moving the fields for the device alone was considered, but then buffers could not be written to by
copying structures.

The key of a program holds each `#[constant]` as its `Debug` text with the length. Without the length, the texts `1;2` and `3` were
the same as `1` and `2;3`, and a kernel ran that was compiled for the other constants.

`Activity` holds the work of queues (`Load`) and not only the queues. While the last handle of a queue is dropped, and waits,
nobody can get at the queue any more, but its work still runs: the host copied into memory that it used.

### Where the host reads itself

An allocation says whether the host reads it slowly (`Allocation::is_slow_to_read`). It was concluded from `MemoryLocation`,
but shared memory of Metal and that of the CPU backend are as fast as any: reading 64 bytes of a `HostWrite` buffer went through
the device, which took 300 microseconds instead of 0.1.

`Texture::read` takes the result from its own staging memory when its copy is done. By way of `Buffer::read` it waited for all
that others had submitted meanwhile, also if that never ended.

### Fences of other backends

No driver waits for a fence of another one, so the host has to. `Commands::submit` does that before it takes its turn
(`QueueObject::can_follow`): the wait was inside of the backend at first, where it kept all other threads from submitting.

### Failures stay where they belong

Whoever read any buffer first used to get the error of failed work, and the one that needed the
result read old numbers without an error. Now `Losses` notes which bytes, or levels of textures, failed
work should have written. Whoever reads them gets the error, once: a program that goes on after that
knows, and an error that never ends would help nobody. What is written anew is taken out, piece by
piece, as large writes come in pieces. Copies of what is lost are lost, too, because textures and
staging are read through copies. What a kernel computes from it is not: scratch memory is used again
and again, and would pass the loss on for ever.

A dispatch counts as having written all of what it may write (`Writes::Results`), since nobody can know better. Copies of rows are
the exception: Mibri knows whether they leave gaps (`Writes::CopyWithGaps`). A part of a texture that is copied to a buffer fills that
without any (`Writes::Copy`). For some time every copy of rows was taken for one with gaps, and data that had arrived
was reported as lost.

Work is taken into account when somebody notices that it is over, but in the order it was done:
before anything is submitted, everything that is over is looked at, and before the end of some work
the work of other queues that it waited for (`Queue::release_until`).

`Fence::wait` notices it, too, and lets go of what the work used, or waits for the thread that does so at this moment
(`Load::leaving`). It only asked the backend at
first. A program that waited for its last work and then did nothing kept the memory, though the documentation said
otherwise, and could not know when memory that it had imported was free. `is_done` and `wait_timeout` still only ask: drivers may take as long
to free memory as other work runs, and who calls these does not want to wait for that.

### A device is lost once, for everybody

With CUDA and HIP every `Event` asks the driver by itself whether it is over. If the driver answers with an error, that need not
mean the end, so an event has patience for ten seconds. But then the others have to hear of it: `StreamDevice::lose` notes the
end for the device, and every function looks there first. Before, each event had its own ten seconds. A reader waited for the last
one, went on, asked the event of the work that should have written its data for the first time, heard "not yet", and got
the old contents without an error. HIP made this likely: after a fault it answers everything with the same error, which can be 999
("unknown"), 1 or 218 and not only those that CUDA documents. So with HIP it counts as the end if `hipSetDevice` fails.

### Drivers are loaded at run time

No backend links against its driver. One binary runs on machines with any of them or
none. A backend without its driver lists no devices.

A driver is only loaded when somebody asks for its devices. `Device::new` once made the list of all devices and took the first: on a machine with
ROCm a program that used the processor alone had loaded Vulkan, a software rasterizer and HIP for it, which took 66 ms and 78 MiB instead of 3 ms and 8 MiB. Now
`Device::ranked` goes from backend to backend, and stops at the first device that opens. The order is that of `Device::list`: a
driver that draws on the processor comes after all others, whatever its backend is.

### Nothing leaves the machine, nothing is written unasked

Mibri opens no network connections, and writes files only into the directory that the
program gives it in `DeviceOptions::program_cache`. There is no default place.

The cache (`FileCache`) exists for HIP, whose compiler takes a good part of a second for
each kernel. The whole source, the options and ROCm's version are the key
(`hiprtcVersion` is the same number in every release, so it is not that one). Code that the
driver refuses is compiled again. It is
kept in the file and compared, so that a collision of names cannot give another
kernel's code. Files are written beside their place and renamed. A checksum finds damage, not
malice: who can write to the directory can choose what the device runs, as `docs/devices.md`
says. Vulkan's pipeline cache is not used at all: the drivers in use have caches of their
own.

### Record first, then schedule

A render pass without hardware, a scan or a sort becomes many commands.
`Commands::together` truncates the recording if any step fails. At this point
there are no barriers to repair. When the device requires a large grid to be
split, the recording marks its range of commands as one logical step.

`Command::places` describes the effects of a command once. Scheduling, host
access and failure reporting all use it. Native textures are synchronized as
a whole. Failure reporting still distinguishes levels. Buffers use half-open
byte ranges, including when different element types view the same memory.

- `Commands::submit` keeps recording order. A bounded scan of the current batch
  finds conflicts. Barriers are inserted in one backwards pass.
- `Commands::finish` groups independent paths across the entire recording. Each
  range records the earliest legal batch for a reader and for a writer. A new
  command takes the maximum over its arguments before publishing any changes.
  This lets a kernel read and write the same slice. A read delays future writes,
  while a write delays both reads and writes. Within a batch the original order
  is retained. Only the resulting list and its resources survive planning.

A `Plan` shares the immutable list with each in-flight submission. It stays on
one queue so that scratch buffers and limited indirect counts can be reused.
The queue takes a fresh snapshot of outstanding host uploads on every submit.
A fence belongs to one execution. Backend command buffers are still encoded
for each submission, including frame validation and driver-side synchronization.

### Memory that is kept is given back when it is needed

Pools of staging and scratch memory (`Pool`) keep a limited number of bytes. Sizes are rounded up
to one of eight steps between two powers of two; powers of two alone wasted up to half of the
memory. By default 64 MiB of scratch memory are kept: 512 MiB were kept once, but making memory
costs a tenth of a millisecond on GPUs, which is nothing beside work that needs that much.
When an allocation
fails, `Device::with_room` lets go of the pools and of what finished work held, and tries once
more. It does not wait for running work: a program may prefer the error to a pause of any length.

### Kernels are not kept without a limit

A `#[constant]` with ever new values made ever more programs. `Known` keeps a number of them and lets
the one go that was not asked for the longest. Finding it takes a look at all of them, which is
nothing beside compiling. Commands hold their programs themselves.

### Memory is asked for, not guessed

`Device::memory` gives what the driver says, also about other programs. Counting only
what Mibri allocates was not enough for programs that fill a card: drivers do not fail
when memory runs out, but move buffers to the host.

### Copies go in pieces

Where the host cannot reach a buffer, its contents go through memory of the host. That was once as
large as the buffer: a gigabyte needed another one, and most of the time went into the system
making new pages. Now `Buffer::write` and `read` use pieces of 4 MiB again and again, which also
takes a third of the time. The device copies one piece while the host copies another.

A copy still has to look like one step. A `Turn` keeps everyone else from submitting to the
device's own queue, and the host from copying directly, until all pieces are submitted. A write
never waits for the device: if no piece is free yet, it makes another.

### Parts of textures

At first only whole levels could be copied. A program that adds letters to an atlas had to send
4 MiB for each. `TextureRegion` is what `Command::CopyToTexture` and `CopyFromTexture` take now; a
level is just the largest region. Where textures are memory (`TextureModel::Memory`), a kernel copies
the rows (`Commands::rows`), because a copy for each row would be a call of the driver each. Rows that
lie together are still one plain copy. Vulkan has queues that only copy whole levels
(`minImageTransferGranularity`), where a part is refused.

### Blocks

Large buffers get their own allocation from Vulkan drivers, because a freed one would
otherwise leave a hole in a block that nobody else can use. Blocks start small and double, because
a program with a few small buffers took 320 MiB when the first block had the full size.

### Platforms

A backend is part of a build where its driver can exist (`Backends::ALL`, `Cargo.toml`), and the CPU is part of
every one. What the standard library may lack is not needed: threads (`Team`, `CPUQueue::worker`), a clock
(`wasm32-unknown-unknown` panics when asked for the time, so only threads ask), atomic operations of 64 bits
(`system/atomic.rs`), files and the environment. `cfg_select!` keeps choices in one place where there are more than
two; a condition that appears in both `Cargo.toml` and the source has a comment that says so.

### One table for pairs of shaders

`Device::pair` builds and checks two shaders, compiles them where the hardware draws, and notes how many numbers go from one to
the other. There were two tables for this, one for each kind of device, of which every device used one.

### What differs between targets is in `Target`

The kernel language, the builder and `Device` ask `Target` for abilities (`shared_float_atomics`, `halves`, `shared_words`), not for the name of the
backend. A backend from outside can say what it can do then. A few places still ask for `BackendKind::CPU`, to choose
an algorithm that is written for processors.

## Conventions

- The top level of a module holds types. Functions and constants belong to one.
- Acronyms are capitals: `CPUBackend`, `SPIRVCompiler`.
- Every `unsafe` block says why it is right.
- What fails because of input, the device or the driver is an `Error`. Only mistakes in
  the calling Rust code, as with slices, panic.
- A comment explains what the code cannot.
