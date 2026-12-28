# Backends

A backend implements the traits of `src/backend.rs`. Work reaches a queue as a list of
`Command`s with `Command::Barrier` where one has to wait for another. Submissions are
numbered; `Fence` is such a number.

The argument block starts with 32 bytes (`Kernel::HEADER`: the size of the dispatch or of the target, and more),
followed by the parameters. A buffer is `{ address: u64, length: u32, padding: u32 }`.
`backend::Arguments` stores complete 16-byte words with explicit 16-byte alignment.
Offsets follow the actual end of the previous parameter. Trailing bytes are zero.
The CPU borrows the block for the whole dispatch and CUDA and HIP pass it
directly to the launch function. Backends can borrow a byte slice via deref.
This type replaces `Vec<u8>` in `Command::Dispatch` and both argument fields of
`render::Draw`. The device layout stays the same.

A device starts only so many workgroups at once (`Target::max_groups`). `Commands` splits
larger dispatches and passes on where each part starts. Vulkan's `vkCmdDispatchBase` cannot do
this: its base has to keep to the same limit.

## CPU

There are three engines, each in a module of `compile/processor`: machine code that was compiled with the program
(`precompiled`), machine code that Cranelift makes now (`jit`), and an interpreter (`interpreter`). All run a
subgroup at a time (machine code also many of them in one call, see below), and share the analysis, the tiles, the loop over the subgroups of a workgroup, and what
each operation means for one lane (`scalar.rs`). Their results differ in the last bits of functions like `sin`, and where only
one of them has `Target::fma`.

A device has one `Target` for all kernels. Both kinds of machine code have the same one, so that a kernel that is missing in the
program can be compiled now. Where only the interpreter is left it is another one, with 32 lanes. If some
kernels were compiled for the processor (`CPUBackend::precompiled_for`) but no code can be made, those that are missing are
interpreted with the target of machine code. That is slower for them than with 32 lanes. But the size of a subgroup is seen by programs, and cannot change from kernel to kernel.

### Compiled with the program

Before either engine for machine code sees a kernel, `Rows` (`compile/processor/rows.rs`) turns it into a loop:

- If invocations need nothing of each other (`Rows::are_joined`), one run goes through all workgroups of a row that the thread took
  (`Frame::groups`, `Builtin::GroupsInRow`). A call for every eight lanes read the arguments and asked for all lengths again.
- `Divider` takes the questions out of most rounds ([architecture.md](architecture.md#loops-ask-before-they-start)).
- `Divider::form` chooses how the loop is written. `Plain` is a single lane, for which `RustWriter` writes what a person
  would, and LLVM finds the vectors. It narrows numbers to the bytes that are needed, and loads structures with one instruction. It
  gives up on indices that come from memory, conditions around loads, sums of floats and more than eight comparisons of
  buffers, and takes one register at a time where operations wait for each other. For these there are `Lanes` as below, or
  16 of them (`Chains`). Nobody can see how many there are, as such a kernel uses no subgroups.
- Two positions become one round where a kernel divides them by two or four (`Joiner::together`), so that pixels which share a colour
  are at even distances.
- `Bundler` gives rounds of a loop that adds up integers to 16 lanes. Cranelift finds no vectors, and LLVM does not know that four products of
  bytes are one instruction (`Dot4`).

Kernels grow by at most 400 statements and four times their size, and by no more than 8000 (`Divider::ROOM`). If one is too large for the JIT then,
it is compiled as it was. An index is only looked at if it is made of few values (`Middle::VALUES`): a hash that uses each number twice took half a
minute to compile, and a sum of 6500 numbers all of the stack. `ProcessorCode` therefore knows how many numbers the written kernel has, for its stack.

`compile/processor/precompiled/source.rs` (`RustWriter`) writes a function for a kernel. Unless rows are joined, a subgroup is one call, and each value is
a scalar or a row, `Lanes<T, N>`.

- Places in memory are pointers with something added. Once they were numbers that became pointers at the end. LLVM cannot tell then
  whether two of them meet, and makes no vectors of the loop.

- `Analysis` finds values that are the same in all lanes (kept as one scalar) or grow
  by a constant from lane to lane (indices, so that memory is read as whole vectors).
- Branches on values that differ between lanes run both ways with a mask of active
  lanes. Loops keep a mask of lanes that are still inside. A variable that lives in one
  block needs no mask when written, because lanes outside of the block never see it.
- A barrier ends the function: it returns a number for where to go on, and the caller
  runs all subgroups of the workgroup up to the barrier before the next part. Statements with a barrier inside are written as
  a machine, `loop { match part { .. } }`, and all others with the `if`, `loop` and labels of Rust. The compiler
  turns the machine back into jumps. Values that are needed after a barrier are kept in the context (`Uses`, which the JIT has, too). Coroutines
  (`async`) would do that alone, but keep every such value in memory all the time. Threads for each
  invocation or fibers were considered; both cost much more for each barrier.
- A `bool` that is loaded counts by its lowest bit. Shared memory starts with any bytes, and a
  mask whose bits differ would mix two values, or an index with its limit.
- Halves are held as `f32` and rounded when they are stored or converted, with F16C or with integer
  arithmetic that gives the same.
- `f64` becomes `f16` by way of an `f32` whose last bit remembers that something was lost
  (rounding to odd). Without it the value would be rounded twice.
- Lanes that must not touch memory read from `NOTHING`, and write to the first bytes of the context (`SINK`), so that
  there is no branch for each lane.
- What another thread writes may change between two reads. Compilers may read twice where the source reads once, and
  then an index could pass the comparison and be another one afterwards. `Indices` finds the loads whose values
  say where memory is reached. These are volatile (`Memory::fetch`); all others are not, as that would cost vectors.
- A pointer may lead to any address, and what it leads to is read and written as `Anywhere<T>`, a packed structure. The compiler
  would otherwise take each address for a multiple of the number's size, which is undefined behaviour if it is not, however well
  today's code works. Buffers are always aligned and stay without it: a processor that only loads aligned numbers, as most of
  RISC-V, would read them byte by byte. The interpreter has the same two ways (`Place::is_aligned`), tiles look at the address when they
  are moved, and Cranelift assumes no alignment but for atomic operations.

Rows are arrays, not vectors of the processor: Rust has no portable ones in its stable version. The compiler makes vectors of
loops over arrays, but gives up on long chains: 128 products and sums in a row became 2048 scalar
instructions. So `vectors.rs` names the instructions for common operations (AVX2, SSE2, NEON), and leaves all others to
the compiler. `[x; N]` for equal lanes became a call of `memset_pattern16` on Apple's systems; `Lanes::splat` avoids that.

On x86-64 there are two versions of each kernel, chosen when the device is opened: with AVX2, FMA and F16C
(`#[target_feature]`), and with what the program is built for. Every function that a kernel calls is
`#[inline(always)]` without features of its own, and gets those of the kernel. `type V` in the kernel says which instructions
`vectors.rs` takes. AVX-512 is only used for matrix tiles, which are chosen at run time.

Each kernel is a module with a file of its own. The compiler divides its work by modules, but takes what lies inside of a value as one
part, whatever `codegen-units` says. So `precompiled!(static KERNELS)` writes the modules beside the `static`, which
`precompiled!()` as a value cannot. And its time for one file grows with the square of the size: 407 kernels of ErtLM, a program for
language models, took more than ten minutes as one file inside of a value, and 40 seconds on an M5 like this.

### JIT

`compile/processor/jit` (`Emitter`) gives a kernel to Cranelift. It works as the writer above does: the same analysis, masks for
lanes that go different ways, and a function that ends at each barrier. What differs:

- Vectors have 128 bits, the only ones that Cranelift has on both architectures. A row is a list of them.
- What is read after a barrier is written to the context there and read afterwards (`Emitter::barrier`, `processor/uses.rs`).
  Once it was all that was in scope, and kernels with many barriers ran slower than interpreted. `RustWriter` went on doing so for longer:
  60 variables and 40 barriers took 2.7 ms instead of 0.8.
- Functions that Cranelift has no instruction for are calls of the library (`Host`), once for each lane.
- Its fields of `Frame` are found by their offsets, so `Frame` is `repr(C)`.
- `JITCode::is_supported` compiles an empty kernel once: a hardened or sandboxed program gets no memory for code. On macOS
  such memory has to be asked for with `MAP_JIT` (`CodeMemory`). Without that the system would end the program
  when the code runs, instead of giving an error before. With the hardened runtime the program needs the entitlement
  `com.apple.security.cs.allow-jit`.
- Where there is no compiler, `jit/absent.rs` takes its place, so that nobody else has to ask for the platform.
- On AArch64, Linux has to be asked to show new code to other threads (`membarrier`). Cranelift ends the program if the system
  refuses, as some sandboxes do, so `JITCode::can_synchronize` tries it before.
- What does not fit into registers is on the stack: 6000 values that are alive at once took 3 MiB. Kernels also run on threads of the
  program that wait for them, so `JITCode::MOST_STACK` limits a frame, and large frames touch each page (`enable_probestack`).
- `JITCode::MOST_INSTRUCTIONS` limits the time for compiling. Beyond `MOST_OPTIMIZED`, or where the frame gets too large,
  Cranelift does not optimize: it orders the operations of long kernels in a way that keeps most values on the
  stack, and took up to 10 s to be refused for that. Small kernels are up to twice as slow without.
- Cranelift keeps a table of all blocks for each variable. 3200 short loops, one after the other, took 2.6 GB until
  variables were used again after their scope (`Emitter::leave_scope`).
- Lanes that reach memory at equal distances, such as the fields of structures, are checked once, by the last of them. Division by a
  constant multiplies with the inverse, as vectors.
- A kernel that is refused for one of these reasons goes to the interpreter, if that is allowed.

Both writers of machine code know the same of a kernel from `Analysis` (what differs between lanes) and `Uses` (what is needed where, and how a
value was computed). They had rules of their own for that, which said the same in other words.

A kernel whose parts share nothing still is a machine if it has a barrier (`RustWriter::function`). The parts before the last one were forgotten when no
variable was declared: a store of a constant without a check, and then a barrier. `tests/compute.rs` has it.

### The interpreter

`compile/processor/interpreter` turns a kernel into a list of steps (`Writer`). A step is a function of the
library, chosen when the kernel is compiled, that does one operation for 32 lanes in a loop that the compiler of
the library made vectors of. So looking for the next step, which makes interpreters slow, happens once for 32
invocations.

- Every value is a row of 32 elements in the context (`Slot`). Rows are used again after the last use of what
  is in them (`Lifetimes`): what a loop uses from outside lives until its end.
- What is the same in all lanes is computed once and written to the whole row, so that nobody who reads it
  has to know.
- Numbers, addresses, and positions in the workgroup are the same for every workgroup, and are written once
  for a dispatch (`ProcessorProgram::prepare`). That made short kernels a third faster.
- Masks work as in compiled kernels. All state is in the context, so a barrier only gives back the number of
  the next step.
- What an operation makes only of such rows is the same for every workgroup, too, and is computed with them
  (`Writer::is_steady`). Masks and loop counters change in place. Together with loads that ask once whether all
  lanes are inside, this made kernels 11 to 21 % faster.
- A subgroup may have fewer than 32 lanes. Then the others compute something that nobody looks at. No operation
  can end the program, whatever they hold.
- Functions like `sin` are the standard library's: one step instead of the dozens that a polynomial takes
  (`Target::own_math`).

Considered and not chosen:

- **A compiler of our own for 32-bit x86 and Arm**: much code for processors that few still use for this,
  and no help for systems that allow no code.
- **All invocations of a workgroup at once**, which would need no barriers: the rows of large workgroups leave
  the cache.

### All of them

Kernels keep to vectors of 256 bits, and to one row for each operation. Matrix products are therefore a unit of their own
(`processor/tile.rs`): code of the library for AVX2, AVX-512 or NEON, which kernels call for the tile
operations. A tile is 12 x 64 x 32 elements, copied out of the matrices as `f32`, which also undoes
strides that would fall on the same places of a cache. Products became four times as fast on a Ryzen
9 5900XT. The instructions are named and loops count by themselves: written with iterators, the same
code took 14 times as long in builds with several codegen units, where the pieces of the iterators
were not inlined.

Accelerate has the tile 32 x 64 x 64 on Apple's systems, because it is the only way to the matrix
units there. It is listed first; the smaller one stays for `f16` and for few rows.

Workgroups are taken by threads in parts (`Work`), which get smaller towards the end. Each thread
keeps its shared memory and contexts. Who leads a dispatch starts alone, and asks others for help
(`Team`) if a workgroup took long enough the last time (`CPUProgram::time`), or as soon as the first ones do.
Waking all threads for each dispatch took 190 microseconds of processor time for 16
small workgroups, instead of 8. How long a kernel takes cannot be told from its code, as it
depends on loops and data; the measurement is repeated until all threads are there, because later
workgroups may have more to do than the first.

`Worker::run` also recognizes runs of independent, direct, single-workgroup
dispatches. It samples the first four and applies the same time threshold to
the remaining work. Only these dispatches can share a call to `Team::lead`
without competing for helpers inside each dispatch. Each thread still uses
its own scratch space. All helpers leave before the next barrier.

`Team` replaced rayon. The dispatches of a program follow each other closely, and rayon's threads went to sleep
in between. A thread of the team looks for work for up to 100 microseconds first (`Shared::AWAKE`). A leader
spins as long for the last helpers, then it sleeps, too.

Each thread learns how long it is worth to look (`Patience`): four times as long as it took lately until work came, and half as
long after each time that none did. With 100 microseconds always, a program with one small dispatch every 5 ms took 400 to 530 microseconds of
processor time for each on a Ryzen 9 5900XT, though the same dispatch takes 7 when others follow. Now it takes 90 to 110. What comes closely is as
fast as before.

Submissions run on a thread of the queue or on one that waits for them, whoever is first (`Jobs`).
A program that reads its result after each small piece of work had to wait for two threads to
wake up: 169 microseconds for a product that now takes 70. Since the waiting thread may be any,
`FloatMode` gives it the usual float mode meanwhile, and `with_scratch` works without what the thread
keeps, which may be gone already if the thread ends.

There is one thread for each core (`DeviceOptions::usual_threads`). The second threads of 16 cores
took 15% from kernels that read much memory, and gave nothing to matrix products.

Unsigned numbers below 2^31 become floats as signed ones (`is_below_sign`): x86 has an instruction
for these alone, and takes eight for the others. Products of bytes use `pmaddubsw` if one factor
is known to be small (`has_small_bytes`), because its sums of two products cannot saturate then.

Memory comes from the allocator with the alignment that every allocator gives by itself, and Mibri
aligns inside of it. Asked for more, Rust's allocator writes the zeros itself, which takes all pages
of a buffer from the system before anyone uses them.

Large copies of the host (`HostMemory::copy`) go past the caches with instructions of their own on x86-64. The C
library's `rep movsb` copies 4 GB/s instead of 17 on a Zen 3 if the target begins a little further into its page than
the source, which is where allocators put it. On Linux the vector that `Buffer::read` makes is asked for in huge
pages (`HostMemory::expect`): new pages took 30 of the 38 ms that reading 64 MiB took. Buffers are not: sorting got up to
a fifth slower, as places that are evenly far apart fall into the same sets of the caches when pages lie
side by side.

Threads that run kernels have 16 MiB of stack where addresses are plenty (`Team::thread`): kernels that were compiled with
the program, but without optimization, took up to 10 MiB for 6000 values. The threads of the program, which run work that they wait for,
have less: 512 KiB on some systems, where 400 values were too many and ended the program. So `ProcessorProgram::stack` estimates what
such a kernel may take, and a waiting thread leaves large ones to the queue's (`Job::is_large`). The build script
knows whether the compiler optimizes (`OPT_LEVEL`) and says so in the code (`ProcessorCode::is_optimized`): without that all kernels were taken for as large as those that are
not optimized, and most went to the queue's thread, which costs up to a hundred microseconds where a thread waits already. A load at another index in each lane takes 1.6 KiB without
optimization, four times as much as arithmetic. The estimate was made for the latter once, and 480 loads in a row ended a program.

The lanes of a whole subgroup are added up in one order by all engines, and by `Subgroup::reduce` where it is made of shuffles: the upper half to the
lower one, until one is left. The JIT had another one once, and sums of floats depended on whether there was a build script. Running sums, and sums in
subgroups that miss lanes, still differ for `f64`. Halves are added as `f32`, and
nothing is fused with a product (`Builder::precisely`): made of shuffles, a lane had more digits of its own value than the others saw, and the lanes of
one subgroup got different sums. That showed only with CUDA and HIP. Derivatives in squares of four lanes had the same mistake.

Kernels are built with the usual float mode, too (`FloatMode` in `Builder::build`). A thread that takes subnormal numbers for zero, as those for
sound do, folded constants wrongly, and all other threads got them with the kernel.

A failure of the work that a submission waits for does not end it, on any backend: a fence is for the order. Who reads what
should have been written gets to know (`Losses`).

An address whose start is the same in all lanes is computed once, and only the index taken out of
its vector (`lane_addresses`).

## Small workgroups on GPUs

A GPU gives a workgroup at least one subgroup. `#[kernel(workgroup = 1)]` is natural for work that is one long loop, but there
one lane of 32 worked. `ir::Gatherer` counts the invocations of such kernels through and starts them in workgroups
of 64. Each computes from its number where it would have been, so `Global::id`, `Group::id` and `Local::id` stay the same. A search for motion in a
picture went from 7.4 to 0.3 ms on an M5. The interpreter gains for the same reason.

It is done for workgroups below 32 invocations that have no barrier, shared memory or subgroup operations. With
`Dispatch::Indirect` the number of workgroups would have to be changed in memory, so these run as they are written, and
`Compiled` exists for both. Devices that note kernels compile both at once (`Backend::is_recorded`): a rehearsal cannot
know how the program will start them.

## Metal

- Needs the families Apple7 and Metal 3, for addresses of buffers (`gpuAddress`),
  resource ids and SIMD-group functions.
- Compute encoders use concurrent dispatch, with a memory barrier for each
  `Command::Barrier`.
- Textures and samplers are found by number in tables of `MTLResourceID` that are bound to
  every encoder. Putting the resource id itself into a buffer as `u64` and
  reinterpreting it in the shader was tried. It works for textures by accident of the
  implementation and gives samplers without their mip filter and address mode.
- Kernels are compiled with the math mode `Safe`: the others may assume that there are no
  NaNs and may reorder sums.
- C++ lets a compiler assume that loops end unless they contain atomic operations, fences or the
  like. After `while i >= x.len() {}` it may believe `i < x.len()`, and drop the check of `x[i]`.
  With HIP this wrote outside of buffers from safe code (see below); MSL is C++, too. There is no
  option against it, so each `while` contains a relaxed fence of the thread alone. It costs nothing
  that could be measured, where a counter of 64 bits took 40 to 100 % more time in short loops and
  a `volatile` variable 90 %. That the fence is still there after compiling shows in empty loops,
  which take twice as long. Do not test it with an endless loop: it stops the screen.
- Simulators have GPUs of the family Apple2 with argument buffers of tier 1: sampling through a table of
  resource ids gave 0, without an error. They are not listed, and neither are Apple TVs before the third 4K one.
- On systems other than macOS a layer does not follow its view, so `configure` moves it.
- The device does not wait for events of other queues: macOS ends a command buffer that has waited for five
  seconds, as if it had failed, though nothing was wrong. So work that waits takes its place in the queue
  (`enqueue`) and is committed when a listener hears of the last event (`Held`). That takes 16 microseconds longer,
  and some 50 while processors are busy.
- Fills and copies of up to 1 MiB that come after a kernel are kernels, too: to change from one encoder to the other
  and back took 30 microseconds.
- Apple's compiler has faults that random kernels found, and which the prelude goes around: it divides numbers
  that it knows wrongly near 2^32, also as 64 bits (`mibri_divide`), counts the bits of an extended `short` in 16 bits only
  (`mibri_count_ones`), and in large kernels made 65504 of what is too large for a half (`mibri_narrow`).
- MSL has no option against strict aliasing, and `Buffer::cast` lets a kernel see memory as two types. Nothing that
  was tried gave wrong results.
- A queue may have 256 submissions under way. Metal's own limit of 64 made the next one wait, and with 1024 a
  program that never waited held 240 MB of command buffers.
- A new texture is not filled with zeros by Mibri, though `docs/rendering.md` promises them: memory comes from the system
  empty, also if the program just let go of some. Apple documents that for buffers only. 2112 textures that were
  made where others with contents had been held nothing but zeros.
- Libraries that a build script makes (`Precompiler::metal_library`) name the oldest system they are for. With tensors that has to be 26.2:
  Apple's headers choose the implementation by it (`__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2`), and for 26.0 and 26.1 factors that the kernel
  loaded itself are not there. The compiler says nothing, and all products were wrong. Libraries were first tested when this was
  found. `xcrun metal` may not find the toolchain though it is installed: set `TOOLCHAINS` to the identifier that
  `xcodebuild -showComponent MetalToolchain` prints. Without it the kernels stay source, with a warning only, and nothing is tested.
- A command buffer holds its resources for some microseconds after it is done, so an `MTLBuffer` may outlive `Fence::wait` by that. The GPU does nothing with
  it any more.
- `MTLCommandBufferError::AccessRevoked` means that the system lets the process use the GPU no more, after too much work that hung. It is
  `Error::DeviceLost`, as is a device that was removed.
- GPUs from the M5 on have matrix units in their cores, which Metal 4 offers as tensor operations.
  Their source code comes with the system (`MetalPerformancePrimitives`) and is compiled into the
  kernels that have such tiles (`tensors.metal`), which takes about 0.15 s more for each. An M5
  multiplies `f16` nearly three times as fast with them as with SIMD-group matrices, and `f32` a third faster.
  - Which elements a lane holds is up to Metal and must be asked for. Nothing may rely on what an M5
    does.
  - A cooperative tensor that lived as long as its tile made products several times slower. The
    elements are kept in plain arrays, and only moved for the product.
  - Products that read their factors from memory themselves were another fifth faster. They would need
    an operation of their own in the kernel language, and are not used.
  - Metal also allows tiles of 16 x 32 x 16. An M5 gives wrong sums of `i8` with them
    (`tests/tiles.rs` found it on macOS 27.2), and for halves SIMD-group matrices are faster.
- Waiting uses the shared event: `waitUntilCompleted` wakes the thread 185 microseconds after a small
  dispatch was submitted, the event after 70. Whether the work failed is only known from the command
  buffer, some microseconds later, so the thread stays awake for that.
- Products of `f16` are added up as `f32` (`simdgroup_multiply_accumulate` takes a mixture). Sums of
  `f16` were as fast, but 5000 ones made 2048.
- A storage texture cannot be read reliably after a write in the same kernel, not even by the
  same invocation: with `fence()`, and with `memory_coherence_device`, tests on an M5 still
  read old texels where other threadgroups write next to them. The documentation calls it
  undefined on every backend.
- Depth textures are read through a view that gives (depth, 0, 0, 1), as on Vulkan.

## Vulkan

- Version 1.3, or 1.2 with extensions (below), with buffer addresses, descriptor indexing, timeline
  semaphores, dynamic rendering and `synchronization2`.
- Arguments go through push constants when they fit, and through a buffer otherwise.
- A size of subgroups is only asked for where there are several. Asked for, `maxComputeWorkgroupSubgroups` limits the workgroup, and Mesa's lavapipe,
  which has one size of 4 lanes, refused every reduction, scan and sort.
- Shared memory counts a `bool` as four bytes (`Device::check_kernel`), as the specification does.
- llvmpipe has room for 80 conditions inside of each other. It ignores further ones without an error, also those of bounds checks, or crashes: see
  `Target::deepest`.
- llvmpipe's own atomic sums of `f32` are none (Mesa 25.0): 10,000 invocations that added to one number missed some each time. Exchanges are right, so
  sums are made of them there.
- The host checks the depths that it writes to a texture. Copies of others than 0 to 1 are not allowed without
  `VK_EXT_depth_range_unrestricted`. What comes from a buffer is up to the caller.
- With Mesa 25.0, making and dropping queues on many threads at once crashed in the driver now and then: its thread touched the semaphore of
  work that was over already. Newer versions count who uses it.
- One descriptor set holds all textures and samplers for the life of the device. It changes while work runs that uses others of its
  descriptors. `descriptorBindingUpdateUnusedWhilePending` allows that, which every device with `descriptorIndexing` has to have.
- A pipeline fixes its subgroup size where the device allows it, because the kernel was
  recorded for that size.
- `VK_KHR_shader_fma` gives an `Fma` that rounds once. Without it GLSL's `Fma` is used, which
  the specification allows to round twice. `Math` must not rely on it then (`Target::exact_fma`): the sine of 100,000 was wrong by one part
  in 70 until `Math::quadrant` got a way without.
- Matrices use the Vulkan memory model, as their extension demands; other kernels the one of
  GLSL, which every driver has.
- The elements of integer matrices are of a signed type if they have a sign, as drivers
  list them. All other integers are unsigned types.
- Validation: `DeviceOptions::validation`. The tests turn it on.
- `MemoryLocation::HostWrite` is memory of the host. `Purpose::Upload` takes memory of the
  card that the host can write to, if there is any, which fills the card with what was meant to stay
  outside. It is `MemoryLocation::DeviceWrite`, for those who want just that, and for arguments. A
  program that streams weights to an RX 9060 XT while kernels run was 1.7 times as fast with it:
  copies out of the host's memory held up everything else.
- Waiting uses `vkWaitSemaphores`, at once. Asking for the semaphore's value again and
  again first was measured: it takes a wait on an RX 9060 XT from 31 to 26 microseconds
  and a processor meanwhile. A `VkEvent` that the host looks at takes 20, but the
  specification does not say that the host may read results once it is set.

- Textures get their first layout from a queue of its own (`VulkanBackend::beginner`) when they
  are made, along with zeros, because the memory may hold what another texture left. A submission
  waits for that only if it uses the texture. When it waited for the last one of all, making any
  texture tied work on every queue to that of the general one. At first whichever submission
  used a texture first did it. With two queues that fill different levels of a new texture, the
  later transition could throw away what the other had written.
- Each submission ends with a number that the device writes to memory of the host (`Timeline::proof`). When a
  device is reset, its semaphores are signalled as if the work were done, and RADV says that it is lost
  only when something is submitted: results that were never computed would have been given out without an error.
- Only a lost device ends work with an error. A driver that has no memory to answer whether work
  is done (`VK_ERROR_OUT_OF_HOST_MEMORY` of a wait) is asked again: taking that for an end would
  free memory that the GPU still uses.
- One block of each kind of memory that nothing is in is kept, until memory is short (`Allocator::trim`). When
  each went back at once, a program that made and dropped a buffer of 1 MiB while the other blocks were full waited up to
  a millisecond each time instead of 0.3 microseconds. Allocations are counted, imports too: beyond
  `maxMemoryAllocationCount` a driver may do anything.
- What finds no room in a block gets an allocation of its own before `OutOfMemory` is given: a
  nearly full card has room for a small buffer, but not for another block.
- The counts of an indirect dispatch are held to `maxComputeWorkGroupCount` by a small kernel
  (`Commands::limited`), because nobody else would check them. Splitting such a dispatch
  would need as many commands as the largest one, and refusing it is too late on the device.

- What 1.3 took over from extensions is asked for with the structures of the extensions (`Later`), which work in
  both versions, so there is one way through the code. Only names of functions differ (`Later::FUNCTIONS`):
  `ash` puts a function that ends the program in place of one it does not find. Modules are SPIR-V 1.5 for 1.2,
  and name the extensions that 1.6 contains. Version 1.1 was considered: drivers that stayed there mostly lack
  buffer addresses, without which nothing works.
- To test the way for 1.2 on a newer driver, let `Instance::new` ask for 1.2 (`version.min(..)`). The validation
  layers then report every use of what is not in it.
- There is no `VkPipelineCache`: it only grows, while Mibri lets go of kernels, and drivers keep their own.
- The functions of an extension for windows are only called if the loader has it (`Instance::has`).

- A window's swapchain is replaced when the work that used its images is over (`FrameUse`) and the window system does
  not need its semaphores any more (`VK_EXT_swapchain_maintenance1`, or the queue is waited for). Once the whole
  device was waited for with all queues locked, so that a long kernel stopped the window, and everyone who submitted, for as
  long as it ran. With RADV (Mesa 26.3) it still does: `vkDestroySwapchainKHR` itself waits there, and lets nobody else submit.
- A picture is one submission. Images of windows come without a layout and have to go back in one of their own. Both changes were submissions
  once, before and after the program's, and a GPU has something to do for each. Now every submission that uses a frame takes it over and leaves it
  ready to be shown (`VulkanQueue::run`), since nobody knows which one is the last. `present` only signals the window system's semaphore, in a
  submission without commands. The triangle of `examples/window` took a quarter less processor time for this on a Ryzen 9 5900XT, and an RX 9060 XT worked
  2.1 % of the time instead of 2.2, as much as for `vkcube`.
- Whoever uses a frame waits for all other queues that did, because its layout changes each time. The list of uses (`VulkanTexture::uses`)
  is locked meanwhile, and is also what tells the first use. If others are not done when it is shown, or nobody drew at all,
  `VulkanQueue::finish_frame` adds a submission. It has to come before the list goes to the image (`Image::note`): a frame without uses
  would count as new, and lose what was drawn.
- `VulkanQueue::run` changes the layout of frames before it records any command, so it asks first whether they are gone (`VulkanTexture::check`),
  under the lock that `VulkanSurface::close` needs to take them away. Asked only by the commands themselves, as at first, a list that was
  submitted after its window had changed its size gave the driver an image that was destroyed: safe code ended with a signal.
- `Command::Barrier` is for all stages and all memory. One for kernels and copies alone made kernels that wait for each other 6 % faster on an RX
  9060 XT (1.05 instead of 1.12 microseconds each), and passes no faster. That is not worth knowing at each barrier what comes before and after it.
- Kernels use the memory model of GLSL without `Coherent`, and rely on barriers. The specification does not say in
  so many words that this suffices; no driver was seen to differ.

Known limit: copying from a render target on one queue while another queue samples it
changes the image's layout under the sampling queue. With `VK_KHR_unified_image_layouts` every texture is in the
layout `GENERAL` all the time, and nothing changes. On other devices that would cost compression.

Vulkan on Apple systems (MoltenVK) is not used: Metal is there.

## CUDA and HIP

`stream.rs` is generic over the few functions of the driver that both have, with nearly
the same names. Each queue is a stream, which runs in order, so barriers need nothing.

- **CUDA** gets PTX, which the driver itself compiles. NVRTC would need the toolkit to be
  installed. GPUs older than `sm_70` are not listed: their lanes can only exchange values
  while the whole warp is in step, which no kernel can be sure of.
- ZLUDA accepts more than NVIDIA does. `atom.add.s64`, for example, does not exist, but ran.
- **HIP** gets C++ through HIPRTC, which belongs to ROCm's runtime. It is compiled with
  `-fno-strict-aliasing`, because one buffer can be seen as elements of several types. Generating AMD's
  assembly would mean a compiler backend for each generation of GPUs.
- Matrix units: WMMA on `gfx1200` and `gfx1201`, `mma.sync` from `sm_80` on. Both spread a
  tile over the lanes in a fixed way (see `prelude.hip`, and `PTXWriter::parts`).
- HIP's `__shfl` goes through the memory of the workgroup. A shuffle from a lane that is known when the
  kernel is compiled is a `readlane`, which is one instruction.
- Loading the elements of a WMMA tile through a register for each half, so that no load waits for
  another, looked better in machine code and was a third slower. Measure such changes several times, and
  in turns with the old code: the card's clocks change results by a factor of two.
- There is no indirect dispatch: the submitting thread waits and reads the size. Others can still
  ask for progress, and use other queues.
- Waiting asks for the event and sleeps in between (`Event::wait`). `hipEventSynchronize` keeps a
  processor busy to the end, also for events made with `hipEventBlockingSync` (ROCm 7.2 waits with
  `BusyWaitSignal`), and a second thread of the runtime with it. The first 500 microseconds are
  spent awake, so that short work is noticed at once; later the sleeps are a sixteenth of the time
  that has passed, and a millisecond at most.
- HIP does not copy the code of a module (`hsa_code_object_reader_create_from_memory`), so a program keeps it until the
  module is unloaded.
- On Windows HIPRTC is a library of its own whose name has the version in it (`HIPBackend::compiler_name`). Until 1.0 it
  was looked for inside of `amdhip64_6.dll`, and no device was ever found there.
- `hipEventQuery` and `hipEventDestroy` read the stream that the event was recorded in, also after `hipStreamDestroy`: with
  ROCm 7.2 this ended programs now and then, by a signal or by an exception of C++ that Rust cannot catch. CUDA allows it. So a queue
  that is dropped lets go of its events before its stream, those of `Yard::ends` too. How often it crashed depended on what else ran.
  What showed it for certain was a library before the driver's functions that counts such calls.
- `hipFree` waits for all streams, and stops other threads that allocate meanwhile; `cuMemFree` may
  do so, too. Freeing on another thread was tried: with work always under way, one frame still took
  as long as all of the work. So a `Reclaimer` frees when nothing runs, and gives the memory to new
  buffers of the same size until then. A thread looks for such a moment only while there is something
  to free and work goes on, and `Device::wait` frees what is left (`Backend::settle`): one that
  freed while the program ended crashed now and then, in what the driver had taken down already. If more than an eighth of the device's memory waits, it is
  freed at once. Memory pools of the drivers (`hipFreeAsync`) would do this as well, but not for
  memory of the host.
- HIP's driver multiplies groups by their size with 32 bits, and starts what is left of that
  (`Target::max_invocations`).
- HIP's compiler is told `-fno-finite-loops` (see Metal), and `-fno-strict-float-cast-overflow`: with that a cast
  gives what Rust's `as` gives, in one instruction instead of several branches.
- An event whose driver cannot answer does not count as over, unless the device is lost or this goes on for ten
  seconds (`Event::is_done`): the memory of work that still runs would be freed. After that the device counts as lost
  (architecture.md).
- Memory of the host is coherent (`hipHostMallocMapped`), and HIP's compiler takes for granted that atomic operations do not
  reach such memory. Before the RX 9000 series some of them do nothing there (docs/platforms.md). `-fatomic-fine-grained-memory` would turn all atomic operations into
  loops, also those on memory of the device, and memory that is not coherent (`hipHostMallocNonCoherent`) could not be
  tested: there was no such GPU.
- On Windows `long` has 32 bits, and HIP's compiler takes that over for the device. Kernels use types of
  their own (`mibri_long`), made of `long long`.
- The thread that calls Mibri has this device as its current one afterwards. Programs that use CUDA or
  HIP themselves set theirs again.
- Textures live in plain memory in packed rows, and sampling is code (`texels.rs`). CUDA's
  texture units have no half-pixel exactness, and arrays could not be written by the
  rasterizer in the same way on both.
- Writes from the host to buffers that several queues use are ordered by
  `Device::last_upload`.

A fault in a CUDA kernel makes the driver refuse everything afterwards. Mibri reports the
error from then on and does not try to recover, because all buffers are lost.

## Adding a backend

1. Add a variant to `BackendKind` and a feature to `Cargo.toml`.
2. Describe the target in an `ir::Target`: subgroup size, types, textures, tiles.
3. Write a translator, or use one that exists.
4. Implement the traits, and add the backend to `Backends`.
5. Run the tests with `MIBRI_BACKEND` set to it. They have no other list of backends.
