# The CPU backend

A kernel is written for one invocation, and a processor is at its best in a long loop that does
nothing but compute. Most of this backend is the way from the one to the other. It has two halves:
`compile/processor/` makes something of a kernel that a thread can run, and `backend/cpu/` shares
the work among threads.

```text
ir::Kernel
   |                 analysis/       what differs between lanes, and where values are used
   |                 machine/        joins and divides loops, for both kinds of machine code
   |
   +-- precompiled/  Rust, written by the build script, compiled with the program
   +-- jit/          Cranelift, while the program runs
   +-- interpreter/  steps that are functions of this library
   |
ProcessorProgram     program.rs: runs the subgroups of a workgroup, whatever the engine

CPUQueue             backend/cpu/queue.rs: submissions, and which thread runs them
Executor             executor.rs: what each command does
Workgroups           workgroups.rs: the workgroups of a dispatch, divided between threads
Team                 team.rs: the threads
```

All three engines run a subgroup at a time, and come back at each barrier until every subgroup of
the workgroup has come so far. Machine code may also go through many workgroups in one call. The
engines know nothing of each other. They share the analysis, the matrix tiles (`tiles/`), the loop
over the subgroups, and what each operation means for one lane (`scalar.rs`). Their results differ
in the last bits of functions like `sin`, and where only one of them has `Target::fma`.

## Which engine runs a kernel

`CPUProgram` asks for precompiled code first, then for the JIT, then for the interpreter.

Programs see the size of a subgroup, so it cannot change from kernel to kernel: a device has one
`Target` for all of them (`CPUBackend::open`).

- Both kinds of machine code have the same target, with 8 lanes (`Processor::LANES`). A kernel that
  is missing in the program can therefore be compiled now.
- If only the interpreter is left, the target has 32 lanes.
- If the program has kernels for this processor (`CPUBackend::precompiled_for`), but the system lets
  nobody make code, the missing ones are interpreted with the target of machine code. Kernels whose
  invocations need nothing of each other still get all 32 lanes (`ProcessorProgram::interpreted`),
  as nobody can tell how many there are. With 8 of them they took five times as long. The others are
  slower than they would be with a target of their own.

## From invocations to loops

Before either kind of machine code sees a kernel, `MachineKernel` (`machine.rs`) turns it into a
loop.

**Joining.** If invocations need nothing of each other (`MachineKernel::joins_groups`), one call
goes through all workgroups of a row that the thread took (`Frame::groups`, `Builtin::GroupsInRow`),
and `Joiner` writes the loop. A call for every eight lanes would read the arguments and ask for all
lengths each time. Where a kernel divides positions by two or four, as many of them become one round
(`Joiner::together`), so that pixels that share a colour are at even distances.

**Dividing.** `Divider` takes the bounds checks out of most rounds
([decisions.md](../decisions.md#loops-ask-before-they-start)). Kernels grow by that, so there are
limits:

- Statements: 400 more, and four times what the kernel has, but no more than 8000 (`Divider::ROOM`,
  `GROWTH`, `MOST_ROOM`). What gets too large for the JIT is compiled as it was.
- The values that an index is made of (`MiddleFinder::VALUES`, `Nest::VALUES`). Without a limit, a
  hash that uses each number twice took half a minute to compile, and a sum of 6500 numbers used up
  the stack.

**Choosing a form.** `Form` says how the loop through the invocations is best written:

| Form | Lanes | When |
|---|---|---|
| `Plain` | 1 | LLVM finds the vectors by itself. The code is what a person would write; LLVM narrows numbers to the bytes that are needed, and loads structures with one instruction |
| `Single` | 1 | LLVM gives up (indices from memory, conditions around loads, sums of floats, more than eight comparisons of buffers), and rows would mostly gather what each lane reads from its own place |
| `Lanes` | 8 | LLVM gives up, and most of the work is computing |
| `Chains` | 16 | The same, where most operations wait for the one before, or for the round before, so that a single register would leave the processor idle |

Nobody can see how many lanes there are, as such a kernel uses no subgroups. Cranelift finds no
vectors, so the JIT never gets `Plain`. (It writes rows of whole vectors, so for `Single` it has the
shortest one, of four lanes, and uses the first.)

`Estimate` (`ir/loops/cost.rs`) tells the last three apart. It adds up instructions for one
invocation and for a row, and how long a round has to wait for the one before. Before, everything
that LLVM gives up on got eight lanes. That was three times too slow for sparse matrices and for
skinning with a matrix from a table on a Ryzen 9 5900XT, which has no fast way to gather a row. The
numbers in it were found by writing some 30 kernels in all four ways and measuring each. Where it is
wrong, a kernel is slower, and nothing else. To see whether it is right for a kernel, measure that
in all forms: let `MachineKernel::of` take another one.

- **Workgroups of a single invocation** used to keep one lane, because a thread may get fewer of
  them than there are lanes. Now they have two functions: one with an invocation in each lane, and
  one (`MachineKernel::rest`) for those that are left. Threads take as many workgroups together as
  there are lanes, if there are enough for all (`Workgroups::part`). The forces between bodies
  became four to eight times as fast by this, and checksums of pages three to four times.
- **Rows never end in another workgroup** than they started in, unless a workgroup is one
  invocation. With 16 lanes for workgroups of 8, all that depends on the workgroup would differ from
  lane to lane: a vector times a matrix took ten times as long.
- **16 lanes** are too many for Cranelift on x86-64, whose vectors have 128 bits.

**Divisions.** `DivisionRemover` replaces a division by a number from outside of the loop with a
multiplication, whose factor is computed there. Kernels often divide by the width of a picture, and
no processor has an instruction for that in vectors. LLVM does this for constants only.

**Variables of the parts.** When the loop through the invocations is divided, each part gets
variables of its own (`Divider::rename_variables`). What holds for those in the middle would
otherwise have to hold for the rounds before and after it, too.

**Atomic sums of floats** are a loop for each lane (`Memory::add_floats`). Made of exchanges in the
kernel, all lanes would try at once, and one of them succeed each time: with all of them at one
place that took five times as long with the JIT, and twenty times when interpreted. The places are
all read before the first one is changed, because a processor waits for several of them at once, but
for none past an exchange. Without that, 4096 places that four threads shared took a Ryzen 9 5900XT
five times as long. Sums of lanes that meet at one place are not put together first as those of
integers are: the result would be rounded differently.

**Sums.** `SumVectorizer` gives the rounds of a loop that adds up integers to 16 lanes, and those of
floats whose order does not matter (`Local::any_order`).
Cranelift needs that for every such loop. LLVM needs it only for products of bytes (`Dot4`), as it
does not know that four of them are one instruction. Everything beside such a loop has a single lane
then. So the JIT takes this way only if the kernel mostly adds up (`SumVectorizer::is_worth_it`):
with 200 rounds of arithmetic before a sum of 16 numbers, a kernel took four times as long as with 8
lanes. Where the two ways are equal was measured on an M5, with a sum of 16 and of 64 numbers beside
1 to 200 rounds.

For floats in any order, `RustWriter` has a better way: it writes these additions as Rust's
`algebraic_add` (`precompiled/write/order.rs`), so that LLVM makes vectors of the whole loop, also
if it stores something. Only `min` and `max` still need `SumVectorizer`, as LLVM does not know what
a NaN does there.

## What both kinds of machine code do

`RustWriter` (`precompiled/write.rs`) and `CraneliftWriter` (`jit/write.rs`) write a function for a
kernel in the same way, and their files have the same names. Unless workgroups are joined, a call of
the function is one subgroup, and each value is a scalar or a row with an element for each lane.

- **What differs between lanes** is found by `Divergence`. A value that is the same in all lanes is
  kept as one scalar, and so is a variable, if all lanes that can see it write it together: a branch
  around the block that it lives in (its home) does not count. Otherwise the question whether an
  invocation exists, which is around everything, would make each counter of a `while` differ. Such
  loops took four times as long. For one that grows by a constant from lane to lane, as indices do,
  the first lane and the step are kept, so that memory is read as whole vectors.
- **Branches** on values that differ run both ways, with a mask of active lanes. Loops keep a mask
  of the lanes that are still inside. A variable that lives in one block needs no mask when it is
  written, because lanes outside of the block never see it.
- **Barriers** end the function. It returns a number for where to go on, and the caller runs all
  subgroups up to the barrier before the next part. Statements with a barrier inside are written as
  a machine that jumps to a part, and all others as plain branches and loops.
- **Values that are read after a barrier** go through the context, and only these (`Uses`). With all
  that is in scope, kernels with many barriers ran slower than interpreted, and 60 variables with 40
  barriers took 2.7 ms instead of 0.8.
- **Lanes that must not touch memory** read from `Zeros`, and write to the first bytes of the
  context (`MachineKernel::SINK`), so that there is no branch for each lane.
- **Lanes at equal distances in memory**, as with fields of structures, are checked once, by the
  last of them.
- **Loaded `bool`s** count by their lowest bit. Shared memory starts with any bytes, and a mask
  whose bits differ would mix two values, or an index with its limit.
- **Floats with known limits** become integers without a question whether they fit (`Uses::range`).
  Rust's `as` saturates, for which x86-64 takes a dozen instructions, and LLVM made no vectors of
  `f32 as u32` at all. `Word::to_u32` says the same in a way that it does. Pictures with floats
  became three to four times as fast on a Ryzen 9 5900XT.
- **Unsigned numbers below 2^31** become floats as signed ones (`Uses::is_below_sign`): x86 has an
  instruction for these alone, and takes eight for the others.

A kernel whose parts share nothing still is a machine if it has a barrier. It is easy to forget the
parts before the last one where no variable is declared; `tests/language/barriers.rs` has such a
kernel.

Considered and not chosen for barriers: coroutines (`async`) would keep every value that is needed
later in memory all the time. Threads for each invocation, or fibers, cost much more for each
barrier.

## Compiled with the program

The build script writes kernels as Rust (`precompiled/write/`). The code consists of calls of
`precompiled/lanes`, which the compiler of the program inlines. A row is a `Lanes<T, N>`. The
machine for barriers is `loop { match part { .. } }`, which the compiler turns back into jumps.

### Vectors

Rows are arrays, because stable Rust has no portable vectors. The compiler makes vectors of loops
over arrays, but gives up on long chains: 128 products and sums in a row became 2048 scalar
instructions. So `precompiled/vectors` names the instructions for common operations (AVX2, SSE2,
NEON), and leaves all others to the compiler.

`[x; N]` for equal lanes would become a call of `memset_pattern16` on Apple's systems.
`Lanes::splat` avoids that.

On x86-64 there are two versions of each kernel, chosen when the device is opened: one with AVX2,
FMA and F16C (`Instructions::AVX2`), and one with what the program is built for. Every function that
a kernel calls is `#[inline(always)]` without features of its own, and so gets those of the kernel.
`type V` in the kernel says which instructions `vectors` takes. Kernels keep to 256 bits; AVX-512 is
only used for matrix tiles, which are chosen at run time.

### Memory

- **Places are pointers with something added** (`Memory::place`), not numbers that become pointers
  at the end. With the latter LLVM cannot tell whether two of them meet, and makes no vectors.
- **What another thread writes may change between two reads.** Compilers may read twice where the
  source reads once, and an index could then pass the comparison and be another one afterwards.
  `Indices` finds the loads whose values say where memory is reached. These are volatile
  (`Memory::fetch`). The others are not, because that would cost vectors.
- **Lanes that are not active may be read for** where a whole row lies inside of its buffer. What
  they get is thrown away. If another thread writes there at that moment, this is a race by the
  rules of Rust, though not one of the kernel. The interpreter therefore asks whether all lanes are
  active, which costs it a few percent under a condition. In machine code each condition would lose
  its vectors, so this is a known deviation there.
- **A pointer may lead to any address**, so what it leads to is read and written as `Anywhere<T>`, a
  packed structure. Otherwise the compiler would take each address for a multiple of the number's
  size, which is undefined behaviour if it is not, however well today's code works. Buffers are
  always aligned and stay without `Anywhere`: a processor that only loads aligned numbers, as most
  of RISC-V, would read them byte by byte. The interpreter has the same two ways, tiles look at the
  address when they are moved, and Cranelift assumes no alignment except for atomic operations.

### Halves

Halves are held as `f32`, and rounded when they are stored or converted: with F16C, with NEON, or
with integer arithmetic that gives the same. `f64` becomes `f16` by way of an `f32` whose last bit
remembers that something was lost (rounding to odd). Without that the value would be rounded twice
(`Half::round_double`).

### Time for compiling

Each kernel is a module with a file of its own. The compiler divides its work by modules, and its
time for one file grows with the square of the size: 407 kernels of ErtLM, a program for language
models, took more than ten minutes as one file inside of a value, and take 40 seconds on an M5 like
this. What lies inside of a value is one unit, whatever `codegen-units` says. So
`precompiled!(static KERNELS)` writes the modules beside the `static`.

## The JIT

Cranelift has vectors of 128 bits only, so a row is a list of them. Functions that it has no
instruction for are calls of this library (`jit/write/library.rs`), once for each lane. Division by
a constant multiplies with the inverse, as vectors. Products of bytes use `pmaddubsw` on x86-64 if
one factor is known to be small (`CraneliftWriter::has_small_bytes`), because its sums of two
products cannot saturate then. An address whose start is the same in all lanes is computed once, and
only the index is taken out of its vector (`CraneliftWriter::lane_places`). The fields of `Frame`
are found by their offsets, so it is `repr(C)`.

### Where it works

`JITCode::is_supported` compiles an empty kernel once, because a hardened or sandboxed program gets
no memory for code. Where there is no compiler at all, `jit/absent.rs` takes the place of the
module, so that nobody else has to ask for the platform.

- **macOS**: memory for code has to be asked for with `MAP_JIT` (`CodeMemory`). Without it there is
  no error; the system ends the program when the code runs. With the hardened runtime the program
  needs the entitlement `com.apple.security.cs.allow-jit`.
- **Linux on AArch64** has to be asked to show new code to other threads (`membarrier`). Cranelift
  ends the program if the system refuses, as some sandboxes do, so `JITCode::can_synchronize` tries
  it before.
- **Programs for x86-64 on Rosetta** must not get code at an address that had other code before:
  Rosetta may go on running what it translated there. With `munmap`, eight threads that kept
  compiling and dropping kernels crashed within seconds, or got wrong results. So `CodeMemory` gives
  the memory back there, but keeps the address reserved. Giving every kernel whole pages of 16 KiB
  (programs for x86-64 see 4 KiB) is not enough: there were fewer errors, but not none.

### Limits

A kernel that is refused for one of these goes to the interpreter, if that is allowed.

- `JITCode::MOST_STACK` limits a frame. What does not fit into registers is on the stack: 6000
  values that are alive at once took 3 MiB, and kernels also run on threads of the program. Large
  frames touch each page (`enable_probestack`), so that none steps over the end of a stack.
- `JITCode::MOST_INSTRUCTIONS` limits the time for compiling.
- Beyond `JITCode::MOST_OPTIMIZED`, or where the frame gets too large, Cranelift does not optimize.
  It orders the operations of long kernels in a way that keeps most values on the stack, and took up
  to 10 s to be refused for that. Small kernels are up to twice as slow without optimization.
- Variables are used again after their scope (`CraneliftWriter::leave_scope`), because Cranelift
  keeps a table of all blocks for each. With new ones each time, 3200 short loops one after the
  other took 2.6 GB.

## The interpreter

`Writer` (`interpreter/write.rs`) turns a kernel into a list of steps. A step is a function of this
library that does one operation for 32 lanes, in a loop that the compiler of the library made
vectors of. Looking for the next step, which makes interpreters slow, happens once for 32
invocations.

- Every value is a row of 32 elements in the context (`Slot`). `Slots` gives a row to something else
  after the last use of what is in it. What a loop uses from outside lives until its end.
- What is the same in all lanes is computed once and written to the whole row, so that nobody who
  reads it has to know.
- Workgroups of 16 invocations or fewer are put together in a row like those of machine code
  (`MachineKernel::of_small_groups`). With `workgroup = 1`, 31 of 32 lanes would have nothing to do.
- What is the same for every workgroup is written once for a dispatch (`ProcessorProgram::prepare`):
  numbers, addresses, positions in the workgroup (`FixedRow`), and what operations make of only such
  rows (`Writer::is_fixed`). The first made short kernels a third faster. The second, together with
  loads that ask once whether all lanes are inside, made kernels 11 to 21 % faster.
- Masks work as in machine code. All state is in the context, so a barrier only gives back the
  number of the next step.
- A subgroup may have fewer than 32 lanes. The others then compute something that nobody looks at,
  and no operation can end the program, whatever they hold.
- Functions like `sin` are those of the standard library: one step instead of the dozens that a
  polynomial takes (`Target::own_math`).

Considered and not chosen:

- **A compiler of our own for 32-bit x86 and Arm**: much code for processors that few still use for
  this, and no help for systems that allow no code.
- **All invocations of a workgroup at once**, which would need no barriers: the rows of large
  workgroups leave the cache.

## Matrix tiles

Kernels keep to 256 bits and to one row for each operation. Matrix products are therefore a unit of
their own (`ProcessorTile`): code of the library for AVX2, AVX-512 or NEON, which kernels of every
engine call for the tile operations.

| Rows x inner x columns | For |
|---|---|
| 32 x 64 x 64 | Accelerate, on Apple's systems: the only way to the matrix units there. Listed first |
| 12 x 64 x 32 | Vectors |
| 8 x 64 x 16 | Vectors, for short batches and few columns |

The smaller ones also stay on Apple's systems, for few rows. Machine code uses tiles only where
there are such vectors, as it is as fast without them otherwise; the interpreter uses them
everywhere. Tiles are copied out of the matrices as `f32`, which also undoes strides that would fall
on the same places of a cache. Products became four times as fast on a Ryzen 9 5900XT.

The instructions are named, and loops count by themselves. Written with iterators, the same code
took 14 times as long in builds with several codegen units, where the pieces of the iterators were
not inlined.

How products are divided into tiles is in [algorithms.md](../algorithms.md#matrix-products).

## Threads

There is one thread for each core (`DeviceOptions::usual_threads`). The second threads of 16 cores
took 15 % from kernels that read much memory, and gave nothing to matrix products.

### Who runs a submission

A submission runs on the thread of the queue or on one that waits for it, whoever is first
(`Jobs::run_next`). A program that reads its result after each small piece of work would otherwise
wait for two threads to wake up: 169 microseconds for a product that takes 70 like this.

The waiting thread may be any of the program's. `FloatMode` therefore gives it the usual float mode
meanwhile, and `Scratch::with` works without what the thread keeps, which may be gone already if the
thread ends.

### Sharing a dispatch

Threads take workgroups in parts that get smaller towards the end (`Workgroups::take`). Each keeps
its shared memory and contexts for the next dispatch.

Whoever leads a dispatch starts alone (`Team::lead`). It asks others for help if a workgroup took
long enough the last time (`CPUProgram::group_time`), or as soon as the first ones do. Waking all
threads for each dispatch took 190 microseconds of processor time for 16 small workgroups, instead
of 8. How long a kernel takes cannot be told from its code, as it depends on loops and data. The
measurement is repeated until all threads are there, because later workgroups may have more to do
than the first.

Dispatches of a single workgroup have nothing to share. `Executor::run_single_groups` therefore
shares a run of them that do not depend on each other: it measures the first four, and asks for help
with the rest by the same threshold (`Workgroups::WORTH`). All helpers leave before the next
barrier.

### Counting

A kernel for a histogram adds 1 to an element of a small buffer for each invocation. With all
threads that took 27 times as long as with one of them on an M5: each addition takes the memory from
the thread that had it last. `Tally` finds the buffers that a kernel only adds to, or changes in
another way whose order does not matter, without a look at what was there. Each thread then gets a
table in place of the buffer (`Workgroups::with_frame` writes its address into a copy of the
argument block), and adds it to the buffer when no work is left. 4 MiB take 0.23 ms instead of 66
like this.

- As nobody else reaches the table, the kernel needs no atomic operations. `MachineKernel::alone` is
  a second version without them, which goes through invocations one after the other: two lanes may
  meet at one place. It is four times as fast on a Ryzen 9 5900XT, so one thread alone uses it as
  well.
- The table pays from some invocations for each element on, and as long as it fits into a cache
  (`Tally::WORTH`, `MOST_BYTES`).
- Nothing else in the argument block may lead to the same memory, which is asked for each dispatch
  (`Tally::worthwhile`). A kernel with pointers has no tallies, as these may lead anywhere.
- Others may count in the same buffer at the same time, on another queue: the table is added with
  atomic operations.

An algorithm `Histogram` in `mibri::algorithm` was considered. It would have helped only those who
know it, and not the kernels that add to a few buffers beside their other work.

### Waiting for work

The dispatches of a program follow each other closely. A thread of the team therefore looks for work
for up to 100 microseconds before it sleeps (`TeamState::AWAKE`), and a leader looks as long for its
last helpers. This is why the team is not rayon, whose threads went to sleep in between.

Each thread learns how long it is worth to look (`LookingTime`): four times as long as it took
lately until work came, and half as long after each time that none did. With 100 microseconds
always, a program with one small dispatch every 5 ms took 400 to 530 microseconds of processor time
for each on a Ryzen 9 5900XT, though the same dispatch takes 7 when others follow. It takes 90 to
110 like this, and what comes closely is as fast.

## Memory

- **Alignment** (`AlignedMemory`): the allocator is asked for the alignment that every allocator
  gives by itself, and Mibri aligns inside of that. Asked for more, Rust's allocator writes the
  zeros itself, which takes all pages of a buffer from the system before anyone uses them.
- **Large copies** (`HostMemory::copy`) go past the caches with instructions of their own on x86-64.
  The C library's `rep movsb` copies 4 GB/s instead of 17 on a Zen 3 if the target begins a little
  further into its page than the source, which is where allocators put it.
- **Huge pages** on Linux are asked for only for the vector that `Buffer::read` makes
  (`HostMemory::expect`), as new pages took 30 of the 38 ms that reading 64 MiB took. For buffers
  they were a loss: sorting got up to a fifth slower, because places that are evenly far apart fall
  into the same sets of the caches when pages lie side by side.

## Stack

Kernels that were compiled with the program, but without optimization, need much stack: up to 10 MiB
for 6000 values.

- Threads that run kernels have 16 MiB where addresses are plenty (`Team::thread`).
- Threads of the program, which run work that they wait for, have less: 512 KiB on some systems,
  where 400 values were too many. So `ProcessorProgram::stack` estimates what a kernel may take, and
  a waiting thread leaves large ones to the queue's thread (`Job::is_large`).
- The estimate depends on whether the compiler optimizes. The build script knows that (`OPT_LEVEL`)
  and says so in the code (`ProcessorCode::new`). If all kernels were taken for not optimized, most
  would go to the queue's thread, which costs up to a hundred microseconds where a thread waits
  already.
- It is made for the worst statement: a load at another index in each lane takes 1.6 KiB without
  optimization, four times as much as arithmetic. An estimate for arithmetic let 480 loads in a row
  end a program.
