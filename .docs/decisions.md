# Decisions

Why Mibri is the way it is: what was decided, for which reason, and what else was considered. How
the parts fit together is in [architecture.md](architecture.md); what concerns one backend only is
in [backends.md](backends.md).

- [Kernels](#kernels): how they are written, compiled and found
- [Safety](#safety): what safe code cannot do, and why
- [Work](#work): order, plans, copies and failures
- [Memory](#memory): what is kept, and for how long
- [The crate](#the-crate): platforms, dependencies and what stays stable

## Kernels

### Kernels are recorded at run time

The macros compile nothing. They turn a kernel into Rust code that records it, and that runs when
the kernel is first used.

- The device is known then: the lanes of a subgroup, matrix units, limits. A kernel adapts to them,
  and what it does not need is not even translated.
- Constants and types become part of the kernel. Fast matrix products, sorting and rasterization
  depend on this.
- `cargo build` with a stable compiler is enough.

Considered and not chosen:

- **Compiling Rust itself for GPUs** (rust-gpu, Rust-CUDA) needs a compiler backend for each target,
  tied to one nightly.
- **A shading language with a translator** (WGSL, Slang, HLSL): kernels would not share types and
  constants with the program. WGSL also lacks pointers, 8-, 16- and 64-bit types and matrix units.
- **Building on wgpu**: it has no buffer addresses, no import of host memory, no queues for copies
  alone, and neither CUDA nor HIP.

### Three engines, in one order

| | CPU | GPUs |
|---|---|---|
| `Precompiled` | Rust, by the compiler of the program | What `Precompiler` wrote |
| `JIT` | Cranelift | Source or SPIR-V, by the driver |
| `Interpreter` | Steps that are a part of the library | |

A device takes the first one that can run a kernel. What compiles best comes first, what works
everywhere last. `Engines` can forbid some of them but not change the order: nobody wants a slower
one while a faster one is allowed, except to compare them, and `Engines::only` does that.

`Engines` names what is allowed. An option that only said "all kernels have to be precompiled" would
not have served programs that must not make code.

### Kernels can be compiled with the program

Cranelift as the only compiler for processors is not enough. Some systems let no program make code
(iOS, tvOS, watchOS, visionOS, hardened programs), and interpreted kernels have a tenth of the speed
there. Cranelift also has vectors of 128 bits only, knows few architectures, and brings more than
half of all dependencies. The compiler of the program is a better one, and it is there anyway.

Cranelift is the feature `jit`. Without it a program that has no build script is interpreted on
every processor, which is the first thing that anyone tries. A program that has all of its kernels
can turn it off.

**How kernels are collected.** The build script runs the program's own work on `IdleBackend`, a
device that looks like the one the program is for and computes nothing. Nothing has to be listed or
annotated, and kernels inside of algorithms and of the rasterizer are seen like those of the user.
`IdleBackend` does copy and fill, so that a program reads what it wrote.

**How kernels are found.** At run time a kernel is recorded, checked and optimized as always.
`Supply` then looks up its `Fingerprint`: the SHA-256 of the representation, of the `Format` and of
Mibri's version. This takes microseconds. Numbers are hashed in one byte order and with fixed sizes
(`Digest`), so that the machine that builds need not be like the one that runs. Where the host folds
a constant differently than the build machine did, as in the last bit of `sin`, the kernel is not
found. That costs speed, but never gives wrong results.

The key that `Cache` uses (type, place in the source, constants) would save the recording. But a
`TypeId` differs between build script and program, the key does not say which device a kernel
adapted itself to, and code of an old source would be used without a word.

Considered and not chosen:

- **The macro writes Rust for processors directly.** It sees only syntax, no types and no other
  functions, and it would need a second implementation of the whole language.
- **The build script starts `rustc` itself**, so that kernels are optimized in every profile. It
  would have to find options, linker and library for each target. A crate of its own with
  `opt-level = 3` does the same.
- **Shipping compiled algorithms with Mibri.** Their kernels depend on types, sizes and shaders of
  the user.
- **Kernels that register themselves** (sections of the linker, constructors) rely on what not every
  platform has. A `static` in `DeviceOptions` does it.

`precompiled!` makes a module beside the `static`, not a value. Rust's compiler treats what lies
inside of a value as one unit and cannot divide it among threads. A second form that gives a value
would only be slower to build.

### Loops ask before they start

A bounds check is cheap, but a loop with one in each round is no loop that compilers make vectors
of. Compared with the same work written by hand in Rust and MSL, kernels took up to 35 times as long
on one thread of an M5, and up to 30 times on its GPU.

`ir::loops` changes the kernel itself, so that all engines and backends gain:

- **The middle of a loop**, for processors. If an index is a sum of fixed terms and a step for each
  round, the rounds in which it is inside of its buffer are computed before the loop. In between
  nothing is asked. The rounds before and after stay as they were.
- **Whole nests**, where a loop is too short to be divided. One question before the nest covers all
  of its indices, by their least and largest values, and a second copy of the nest keeps the checks.
  Of indices that differ by constants, only the first and the last are asked for. (Asked one by one,
  the 32 numbers of a block of weights were too many, and the loop kept its checks: a product of
  4-bit weights took three times as long on an RX 9060 XT.)
- **Blocks without loops**, for GPUs (`ir/loops/block.rs`). The same question at their start, if
  they reach memory three times or more. A GPU then starts all loads together, and its compiler
  makes one of neighbours. A transform of blocks of 8 x 8 became 1.7 times as fast through HIP.
- **Several rounds at once**, for GPUs. Mesa's compiler waits for the load of each round before the
  next. A sum over bytes took 0.16 ms through Vulkan and 0.03 ms through HIP, whose compiler does
  this itself. Now it takes 0.05 ms.

What makes this safe:

- Limits are computed with 64 bits, where nothing wraps. An index is only trusted if it is the same
  number in 32 bits.
- What was proven and what addresses are computed from has to be the same number. In a nest for a
  processor, sums and products are computed anew with 64 bits (`Widener::follows`). Everything else
  is taken as 32 bits with a sign, so `Spans` requires that it is one. When `clamp`, `min` and `%` were
  added without that, safe code read 4 GiB before a buffer with more than 2^31 elements.
- The same values say where the middle is and where memory is reached. In code for processors the
  loads that they come from are volatile, so that another thread cannot change them in between.
- Lanes that work together (subgroup operations, tiles) must not take different ways. Such nests are
  left as they are.
- Kernels are found by a hash, so nothing may depend on the order of a hash table.

`tests/loops/` covers this: numbers at the ends of 32 bits (`proofs.rs`), random nests against the
interpreter, for which nothing is rearranged, and buffers with a guard on both sides. Without the
guard, reading one element too many gives zero often enough to pass.

Considered and not chosen:

- **Checking on the host** whether a dispatch stays inside, with a second program without checks:
  two programs for each kernel, and time for each small dispatch.
- **Assuming that indices are inside**, as shading languages do: safe code could read what is not
  its own.
- **Leaving it to the compiler**: LLVM divides loops for one condition, not for ten that may wrap.

### What differs between targets is in `Target`

The kernel language, the builder and `Device` ask `Target` for abilities (`shared_float_atomics`,
`halves`, `shared_words`), not for the name of a backend. A backend from outside of the crate can
then say what it can do. A few places still ask for `BackendKind::CPU`, to choose an algorithm that
is written for processors.

### Buffers are addresses

A buffer parameter is an address and a length in the argument block, on every backend. There are no
binding slots, sets or layouts. Pointers can be stored in memory. The price is that Vulkan needs
`bufferDeviceAddress`, which Vulkan 1.3 guarantees.

### One table for pairs of shaders

`Device::pair` builds and checks two shaders, compiles them where the hardware draws, and notes how
many numbers go from one to the other. Devices without rendering hardware use the same table;
`Rasterizer` makes the shaders a part of its kernels.

### Sums of floats have an order, unless a kernel says otherwise

`sum += x` in a loop means what it means in Rust. Compilers may not rearrange it, which costs a
processor up to nine tenths of its speed in dot products. `Language::any_order` lets go of the order
for the variables that are assigned to in it (`Local::any_order`).

- **Always rearranging** was not chosen: results would depend on the engine and on the number of
  lanes, and a sum that makes up for its own rounding (Kahan's) would lose what it is written for.
- **An option of the device or of `#[kernel]`** would hold for all of a kernel, also for the parts
  that need an order.
- **A function `Language::sum(range, |i| ..)`** would say it more clearly, but loops often do other
  work as well, as in a softmax that stores what it adds up.
- `min` and `max` belong to it, too. Their result only depends on the order if there are both zeros.

## Safety

### Indices are checked by default

Loads outside of a buffer give zero, stores do nothing. Otherwise a wrong index could read or
destroy other buffers from code without `unsafe`. The builder leaves out checks whose index has a
known limit. `Language::unchecked` and `Device::open_unchecked` are the `unsafe` ways out.

A checked load has no branch: it reads element 0, which every view has, and uses zero instead.
Drivers wait for a branch before they start the next load, and kernels that read much became up to
twice as fast without. Stores and atomic operations need the branch. Clamping their index would be
cheaper on some GPUs, but hides the mistake by changing another element.

What turns checks off for a while turns them on again when it is dropped (`Setting` in
`ir/builder/current.rs`), also after a panic that the kernel catches.

### Values belong to one kernel and one block

Values are numbers inside of a kernel, and every kernel has the same ones. A `View` or `Place` that
was carried into another kernel through a `Cell` would name some other length there. So each knows
its kernel (`Builder::serial`), and the builder never gives a number twice, not even one of a block
that is thrown away. A plain `Expr` needs no such mark: its visibility is validated, and its type
wherever it goes. A buffer has no type of its own, so `PlaceBase::store` compares the value with the
element. Without that, a value of 64 bits that claimed to be a byte (`Expr::new`, or a `Cell` from
another kernel) was written over the end of the buffer.

A variable can only be used in the block it was declared in (`Builder::expect_open`). Carried out of
an `if` that does not run it would hold zero, which as the handle of a texture ends in a crash.

What the branches of an `if` give goes to variables that know their type (`Merge::Slot`). A plain
`PlaceBase` would let safe code store a large value behind the end of a buffer.

### What is `unsafe`

Safe code cannot make a device or the host touch memory it should not. Where Mibri cannot know, the
function is `unsafe` and says what has to hold:

| | Why |
|---|---|
| `PointerValue::view`, `HandleValue::open` | Addresses and handles in memory may be stale, or made of any bits |
| `KernelType::from_leaves`, `Merge::load` | They make a value of any bits, also a texture. `KernelType::PLAIN` says which types can take that |
| `Language::unchecked`, `Device::open_unchecked`, tiles | No bounds are checked |
| `Device::import`, `Device::from_backend`, `QueueObject::submit`, `Builder::access` | The caller vouches for what is below or beside Mibri's checks |
| Implementing `KernelType` or `Variable` by hand | Offsets are believed |

- Buffers hold a `Handle` of a texture, not the texture. Sampling one that was dropped would be a
  use after free.
- Traits whose promises `unsafe` code relies on are sealed (`kernel/seal.rs`). A type of the user
  that said `PLAIN` of a texture would crash and break no word of the contract.
- A parameter `&[T]` cannot be written to. The macro refuses it where the compiler can show the
  place, and the validator looks at every kernel, as parameters go through functions.
- The arguments of every invocation are compared with the parameters its body took, also if the
  program was compiled before.
- `Buffer` copies bytes, not elements: a structure with `repr(align)` need not have its alignment in
  a buffer.

### Types have the alignment of devices

`KernelType::ALIGN` is the size of the largest scalar in a type. Rust's `align_of` is less on 32-bit
x86, where `u64` lies at multiples of four bytes, which SPIR-V and PTX do not allow. A structure
whose fields the host puts where no device could read them does not compile. Moving the fields for
the device alone would mean that buffers cannot be written by copying structures.

### Constants are compared as text

The key of a program holds each `#[constant]` as its `Debug` text with the length. Without the
length, `1;2` and `3` would be the same as `1` and `2;3`.

## Work

### Record first, then schedule

A render pass without hardware, a scan or a sort becomes many commands. If recording one of them
fails, `Commands::together` removes those before it. At this point there are no barriers to repair.

`Command::places` says once what a command reads and writes. Scheduling, host access and failure
reporting all use it. Buffers are compared by byte ranges, also where two element types see the same
memory. Native textures are synchronized as a whole; only the reporting of failures tells their
levels apart.

- `Commands::submit` keeps the recorded order. It compares each command with those since the last
  barrier, of which there are at most 256, and inserts barriers in one pass from the end.
- `Commands::finish` moves independent work together. For each range it notes the earliest batch in
  which a reader or a writer may run. A command asks for all of its arguments before it notes any of
  them, so that one kernel can read and write the same slice. Boundaries between which nothing
  differs any more are removed (`Dependencies::join`), but only after all of its arguments were
  noted. With those left by 16,000 copies of slices, as many commands on the whole buffer took 0.6 s
  to schedule.

A `Plan` stays on one queue, so that its scratch memory can be used again. Each submission still
gets its own fence, sees the latest uploads, and is encoded anew by the backend.

### The host copies beside the device

`Buffer::write` and `read` copy directly only while no queue of the device has work (`Activity`).
Otherwise the device copies, in order with its work. What is submitted while the host copies waits
only if it uses the same bytes, and one of both writes. A lock on all queues stopped the picture for
a tenth of a second while 2 GiB were loaded. The host never waits for those who submit, which can
take long where a queue is full.

Who has to wait for the host does so before the turn (`Queue::turn_for`). During the turn, everyone
else would wait, too: a submission that had nothing to do with a copy of 1 GiB took 30 ms instead of
0.1 when another one that used the buffer came first. Copies that only read overlap in time, so
there may be one at any moment. While somebody waits for a memory (`Waiter`), the host therefore
starts no more copies of it and leaves them to the device. Without that, eight threads that read a
buffer all the time kept a submission waiting for ever.

Large copies go in pieces of 4 MiB. One buffer of the host's as large as the copy would need as much
memory again, and most of the time went into the system making new pages. The device copies one
piece while the host copies another. A `Turn` keeps everyone else from submitting to the device's
own queue, so that all pieces look like one step.

An allocation says itself whether the host reads it slowly (`Allocation::is_slow_to_read`). Shared
memory of Metal and of the CPU backend is as fast as any, whatever its `MemoryLocation`: going
through the device took 300 microseconds instead of 0.1 for 64 bytes.

### Fences of other backends

No driver waits for a fence of another one, so the host has to. `Commands::submit` does that before
it takes its turn (`QueueObject::can_follow`), so that other threads can go on submitting.

### Failures stay where they belong

Work that fails leaves old numbers behind. `Losses` notes which bytes, or levels of textures, it
should have written. Whoever reads them gets the error, once: a program that goes on after that
knows. What is written anew is taken out piece by piece. Copies of what is lost are lost, too,
because textures and staging are read through copies. What a kernel computes from it is not: scratch
memory is used again and again, and would pass the loss on for ever.

A dispatch counts as having written all of what it may write (`Writes::Results`), since nobody can
know better. For copies of rows Mibri knows whether they leave gaps (`Writes::Copy`,
`Writes::CopyWithGaps`).

The end of work is noticed when somebody asks, and taken into account in the order the work was
done. `Backlog::release_until` therefore looks first at the work of other queues that it waited for.
`Fence::wait` also lets go of what the work used, so that a program that waits and then does nothing
holds no memory. `Fence::is_done` and `wait_timeout` only ask: freeing memory may take as long as
other work runs.

### A device is lost once, for everybody

With CUDA and HIP every event asks the driver by itself. An error of the driver need not mean the
end, so an event has patience for ten seconds. When one gives up, `StreamDevice::lose` says so to
all others. Otherwise a reader waited for one event, asked the next one for the first time, heard
"not yet", and got old contents without an error. HIP answers everything with the same error after a
fault, which can be 999, 1 or 218. So with HIP it counts as the end if `hipSetDevice` fails.

## Memory

### Pools give back what they keep

Staging and scratch memory is kept for the next use (`Pool`), up to a number of bytes. Sizes are
rounded up to one of eight steps between two powers of two, which wastes a ninth at most. 64 MiB of
scratch memory are kept by default: making memory costs a tenth of a millisecond on GPUs, which is
nothing beside work that needs that much.

When there is too much, the oldest memory goes, also if it is in use. To keep that and let go of
what is free was considered: a plan has its scratch memory for as long as it exists, and a few of
them would leave no room for anyone else's.

If an allocation fails, `Device::with_room` lets go of the pools, of what finished work held and of
what the backend keeps (`Backend::make_room`), and tries once more. It does not wait for running
work: a program may prefer the error to a pause of any length.

### Compiled kernels are kept up to a number

A `#[constant]` with ever new values makes ever more programs. `Cache` lets the one go that was not
asked for the longest. Finding it takes a look at all of them, which is nothing beside compiling.

### The driver is asked how much is left

`Device::memory` gives what the driver says, also about other programs. Drivers do not fail when
memory runs out, but move buffers to the host, so counting Mibri's own allocations would not help a
program that fills a card.

### Large buffers have their own allocation

Vulkan allows few allocations, so memory is divided from blocks. A large buffer inside of a block
would leave a hole that nobody else can use. Blocks start small and double: a program with a few
small buffers took 320 MiB when the first block had the full size.

### Copies of textures name an area

A program that adds letters to an atlas must not send all of it. `TextureArea` is a whole level or a
`TextureRegion`, and every function that copies texels takes one. Two functions for each, one for
levels and one for regions, would say the same thing twice. Where textures are memory, one kernel
copies the rows, as a copy for each row would be a call of the driver each. Some Vulkan queues only
copy whole levels (`minImageTransferGranularity`), and refuse a part.

## The crate

### Drivers are loaded at run time

No backend links against its driver. One binary runs on machines with any of them or none, and a
backend without its driver lists no devices.

A driver is loaded only when somebody asks for its devices. `Device::new` goes from backend to
backend and stops at the first device that opens (`Device::ranked`). Listing all of them first
loaded Vulkan, a software rasterizer and HIP for a program that used the processor alone: 66 ms and
78 MiB instead of 3 ms and 8 MiB.

### Few dependencies

A crate has to be worth its weight. Replaced by some lines of our own were `libloading`,
`gpu-allocator` and `spirv`. Kept are:

| | Why |
|---|---|
| `cranelift-*` (feature `jit`) | Machine code at run time for two architectures. Mistakes in a compiler of our own would be hard to find |
| `half`, `bytemuck`, `raw-window-handle` | Types in the interface, which programs share with other crates. Rust's own `f16` is not stable |
| `ash` | The declarations of Vulkan, not its loader |
| `objc2` and its crates, `block2`, `dispatch2` | Memory management and types of Objective-C, where mistakes by hand are hard to find |
| `syn`, `quote`, `proc-macro2` | For the macros. They are not in the program |

### Every platform has the CPU backend

A backend is part of a build where its driver can exist (`Backends`, `Cargo.toml`), and the CPU is
part of every one. What the standard library may lack is not needed: threads, a clock
(`wasm32-unknown-unknown` panics when asked for the time, so only threads ask), atomic operations of
64 bits (`system/atomic.rs`), files and the environment. A condition that appears in both
`Cargo.toml` and the source has a comment that says so.

### Nothing leaves the machine, nothing is written unasked

Mibri opens no network connections. It writes files only into the directory that the program gives
in `DeviceOptions::program_cache`; there is no default place.

`FileCache` exists for HIP, whose compiler takes a good part of a second for each kernel. The key is
the whole source, the options and ROCm's version. (`hiprtcVersion` is the same number in every
release, so it is not that one.) It is kept in the file and compared, so that a collision of names
cannot give another kernel's code. A checksum finds damage, not malice: who can write to the
directory can choose what the device runs, as `docs/devices.md` says. Vulkan's pipeline cache is not
used, as the drivers have caches of their own.

### A path says whether something is stable

[`docs/stability.md`](../docs/stability.md) says what is promised. Names inside of a stable module
that are not stable would need a list that nobody reads, so they are elsewhere:

- `mibri::support` has all that the code of the macros names. The macros write no other path, so one
  look at `src/support.rs` shows what they depend on. `mibri-macros` has to be of the same version
  as `mibri`.
- What only backends get (`RenderPass`, `Draw` and the like) is in `mibri::backend`.
- `ir`, `compile`, `precompile` and `backend` are public, but not stable: they follow the hardware.
  Hiding them was considered, but tests, build scripts and backends from outside use them.

Enumerations that users match on and that can grow are `#[non_exhaustive]`. Structures of options
are not, because `DeviceOptions { threads: Some(4), ..DeviceOptions::default() }` would not compile
then. That they may get fields is written down instead. What is stable has documentation without a
gap (`missing_docs` in `lib.rs`).
