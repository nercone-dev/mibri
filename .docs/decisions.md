# Decisions

Why Mibri is the way it is: what was decided, for which reason, and what else was considered.

## The model

### An invocation is a sequential program

A kernel runs once for each position of a grid. Invocations are independent: they share buffers
and nothing else. There are no workgroups, barriers, shared memory or subgroup operations.

Version 2 had all of these, as compute shaders do. On a processor they force every engine to run
the lanes of a subgroup in step, with masks for each branch: this was most of the code, and most
of the mistakes. What they are used for (reductions, sorting, scans) is written here as several
passes of kernels whose invocations each work through a chunk in a loop. That is the natural shape
on a processor, and good on a GPU.

Given up with them: sorting on GPUs is slower ([below](#what-was-removed-from-version-2)).

### Algorithms are written for lanes that run in step

A GPU runs neighbouring invocations in step. Where each of them went through a chunk of 1024 elements
one by one, all lanes read from different places at once: a running sum of 16 million numbers took 49
milliseconds on an RX 9060 XT. With chunks of 32, whose elements are read and written 16 at a time
(`#[unroll]`), it takes 1.6. So `Reduce`, `Scan` and `Sort` have small chunks and as many passes as
that takes. A processor loses nothing by it.

The price: a running sum of floats that are not negative can fall by a rounding error where a chunk
begins, since offsets are sums of sums. Going through all chunks in one invocation would prevent this,
and take a GPU longer than everything else.

### Work is done in order, on one queue

Everything a device is asked for happens in the order in which it was asked. Version 2 scheduled
commands by what they read and write, with plans, fences and several queues. That bought little:
a GPU runs one dispatch after the other anyway, and the CPU backend uses all cores for each.

### Arithmetic is the same on every device

`ir::Arithmetic` defines every operation to the bit, and every engine has to give those bits.
What targets leave open is closed by writing it out: division by zero, shifts, conversions,
`min` and `max` (a NaN loses; of equal numbers the first), no fused or rearranged floats.
Functions such as `sin` are written in the kernel language (`kernel/math.rs`), so they are the
same everywhere too, at the price of some speed against a native instruction.

Left open: which NaN comes out, quotients and roots on GPUs that round wrongly, and subnormals on
GPUs. These cannot be had without giving up the hardware's own operations.

Why so strict: results that depend on the device make programs hard to test, and a build script
may run on another machine than the program (below). `min` and `max` were first left open for
zeros of both signs, as most targets do. The compiler of the host then assumed one answer where
its own code gave the other, and a kernel compiled with the program disagreed with the same kernel
interpreted.

## Kernels

### Kernels are recorded at run time

The macros compile nothing. They turn a kernel into Rust code that records it, which runs when a
device first meets the kernel. The device is known then, constants and types become part of the
kernel, and a stable compiler is enough.

Considered and not chosen: compiling Rust itself for GPUs (needs a compiler backend for each
target, tied to one nightly), a shading language (kernels would not share types and constants with
the program), and building on wgpu (no CPU backend, no CUDA or HIP). In browsers Mibri talks to WebGPU
itself ([webgpu.md](webgpu.md)).

### Values are plain Rust values, and variables are merged

In a kernel body a number is an `Expr`, a handle of a value. `let mut` variables are ordinary Rust
variables that hold such handles. Where two ways through the kernel meet (after an `if`, around a
loop), the macro passes every variable that is in scope to `Support`, which gives each scalar the
value of the way that was taken (`kernel::Merge`).

Version 2 made each `let mut` a place in memory, and rewrote every read and write of it. That
needed a second representation of every type (a value and a place), and name resolution in the
macro. Here types have one representation, and the macro only rewrites what Rust cannot overload.

All variables in scope are merged, not only those that a block names. A variable that is changed
through a reference or a closure would otherwise keep the value of the block that was recorded
last, silently. As it is, the compiler refuses such code: the variable is borrowed twice.

What remains open: a reference that hides in a tuple (`let t = (&mut x,);`) while its variable is
shadowed, and a `macro_rules!` whose own `x` meets a caller's `x`. The macro sees names, not what
the compiler makes of them.

Arrays and buffers are no values, so nothing can merge them. If a block or a round of a loop leaves
another one behind a name, recording panics (`Merge::places`), as it would silently compute with
the wrong one.

### No dependencies, also not for the macros

The macros parse the subset of Rust that kernels are written in with a parser of their own
(`mibri-macros/src/body.rs`), on the tokens of the compiler. `syn` and `quote` would have been the
only dependencies left. What the parser does not know stays as it is, or is an error at its place.

### Three engines, in one order

A device takes the first engine that can run a kernel: compiled with the program, compiled when
first used, interpreted. What compiles best comes first, what works everywhere last.

- **Precompiled** kernels for processors are Rust source that the build script writes, so the
  compiler of the program compiles them, with all that it knows about the target.
- **The JIT** is our own, for x86, ARM and RISC-V, each with 32 and 64 bits
  ([engines.md](engines.md#machines)). Cranelift did this in version 2 and brought more than half of
  all dependencies. A kernel is a small structured program of scalars, which needs
  far less than a general compiler.
- **The interpreter** computes with `ir::Arithmetic` itself, so it is the definition running.

A kernel that was compiled before is found by a fingerprint: SHA-256 of the kernel as it reaches
the engine, the format and the version. A kernel that changed is simply not found.

Recording must give the same kernel on every machine, since the build script may run elsewhere.
So the builder folds no operation whose result is a NaN (processors differ in which NaN they
give).

### Loops ask before they start

A bounds check in every round keeps compilers from making vectors of a loop. `ir::Loops` divides a
loop into three: the rounds before, in and after the range in which its indices are inside. The
range is computed before the loop.

What makes this right is written at `ir::Loops`. In short: the range is computed with 64 bits
where nothing wraps, the body is not rewritten, and what the question is asked about cannot change
during the loop.

Indices of one buffer that differ by constants (`i * 8 + lane`) are one question, and are named
from one index in the middle (`Access::displacement`): the compiler has to see that eight loads
are neighbours to make one of them, which it cannot through sums that wrap.

Considered and not chosen: checking on the host whether a dispatch stays inside (two programs for
each kernel), assuming that indices are inside (safe code could read what is not its own), and
leaving it to the compiler (LLVM does not divide loops for conditions that may wrap).

The interpreter alone runs kernels that are not divided. It gains nothing from it, and stays the
reference for the engines that do.

## Safety

- Indices are checked by default: loads outside give zero, stores do nothing. A checked load has
  no branch: it reads element 0, which every buffer has, and gives zero.
- Loads that an index or the end of a loop is computed from are read once (`Checks::pin`): another
  invocation may write there, and an engine that read twice could compare one number and use the
  other.
- `Bounds::unchecked` is the one `unsafe` way out. It marks the kernel (`Kernel::trusted`), and the
  validator refuses accesses without a check in any other: the builder is public, so safe code can
  record whatever it likes.
- Invocations that race for an element get undefined numbers, never foreign memory: indices and
  the ends of loops are read once. In kernels that are compiled ahead, other loads are plain reads
  of Rust, for which the language calls a race undefined altogether. Atomic loads would close this,
  and no compiler makes vectors of them. What LLVM does with such a load is to give an undefined
  number, which is what is promised here.
- The arguments of every invocation are compared with the parameters of its kernel.
- A `KernelType` has no padding and takes every pattern of bits; the derive macro checks the layout
  at compile time.

## Memory and devices

- Buffers are zero when they are made. Version 2 left them undefined, which let tests pass on one
  backend and fail on another.
- Drivers are loaded at run time: one binary runs on machines with any of them or none.
- Nothing leaves the machine, and nothing is written unasked.

## What was removed from version 2

Version 2 had more features. Each was real work to keep right on five backends and three engines,
and most mistakes that its history tells of were in them. When version 3 was finished, both were
measured with the same work, to judge again whether something should come back. Times are the least of
many runs in milliseconds, version 2 / version 3; the CPU uses the JIT in both.

| | M5, Metal | RX 9060 XT, Vulkan | RX 9060 XT, HIP | M5, CPU | Ryzen 9 5900XT, CPU |
|---|---|---|---|---|---|
| Open the device | 6.1 / 0.7 | 57 / 25 | 50 / 19 | 0.4 / 0.1 | 2.8 / 0.7 |
| `a * x + y`, 16 M | 1.19 / 1.20 | 0.52 / 0.51 | 0.47 / 0.50 | 1.1 / 1.1 | 3.9 / 4.1 |
| Sums of squares, 4 M in rows of 256 | 0.34 / 0.35 | 0.32 / 0.32 | 0.44 / 0.39 | 0.05 / 0.23 | 0.06 / 0.16 |
| Mandelbrot, 1024² | 0.55 / 0.56 | 0.48 / 0.52 | 0.44 / 0.49 | 3.1 / 23 | 2.8 / 7.3 |
| Sum, 16 M | 0.68 / 0.84 | 0.29 / 0.40 | 0.25 / 0.75 | 0.5 / 1.0 | 0.7 / 1.0 |
| Sort, 4 M | 3.7 / 6.6 | 2.3 / 15 | 1.8 / 13 | 7.2 / 9.2 | 5.7 / 10 |
| Matrix product, 512², any order | 0.25 / 0.25 | 0.24 / 0.30 | 0.15 / 0.31 | 0.35 / 0.20 | 0.33 / 0.58 |
| 1000 runs of 16 invocations | 23 / 1.2 | 16 / 3.2 | 7.9 / 3.1 | 0.6 / 0.5 | 1.7 / 0.8 |
| 2 triangles over 1280 by 720 pixels | 0.19 / 0.36 | 0.07 / 0.35 | 0.60 / 0.80 | 1.2 / 1.9 | 1.2 / 1.8 |
| 100,000 small triangles | 0.86 / 2.7 | 0.33 / 1.6 | 2.1 / 2.3 | 16 / 12 | 13 / 11 |

Version 3 has half of the lines (24,000 in place of 52,000), no dependencies in the place of 71, and
builds in 5 seconds in the place of 28.

| Removed | What it would bring back | Decision |
|---|---|---|
| Workgroups, shared memory, barriers, subgroups | Sorting on GPUs, 2 to 7 times as fast. Everything else is as fast without | **Stays out.** Engines for processors would have to run lanes in step again, with masks for every branch. This was the largest part of the code, and of the mistakes |
| Vectors in the JIT | Loops in kernels that were not compiled ahead, 2 to 7 times as fast | **Stays out.** Kernels that are compiled with the program have it from the compiler, and that is the way that is recommended. A trial for loops whose rounds differ gained a factor of 2 to 2.7 for a second code generator |
| Matrix units | Products of large matrices | **Came back in another form**: `Matrix::product_in_any_order` asks the backend for its own product (`Backend::multiply`). It is one function, not a part of the kernel language. Vulkan's cooperative matrices would make a product of 2048² 2.6 times as fast (8 ms to 3 ms), and could be added there without a change to anything else |
| Hardware render pipelines | Drawing on GPUs, 2 to 5 times as fast through Metal and Vulkan. Not through CUDA and HIP, which have none | **Stays out.** They are a second program model (stages, formats, attachments, passes) for two of five backends, and give other pictures on every GPU. Two milliseconds for 100,000 triangles is enough for user interfaces, pages and many games. A game that needs millions of triangles needs an engine for graphics |
| Textures and samplers | Nothing that was measured: pictures are buffers, and `Image::sample` mixes four pixels | **Stays out** |
| Plans, fences, several queues, indirect runs | Nothing: small runs are faster without | **Stays out** |
| Pointers in buffers | Trees and lists without indices | **Stays out.** An index does the same, and can be checked |
| Compiled kernels in files on disk | The second start with HIP, 0.2 seconds for each kernel. Other drivers keep such files themselves | **Replaced.** `Profile::hip` compiles to machine code when the program is built, so the first start is fast too, and nothing is written on the user's machine |
| Floats of 16 bits as a type | Memory for weights of models | **Came back as conversions** (`from_half`, `to_half`): no operation has to be defined for them |
