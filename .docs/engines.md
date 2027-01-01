# Writing an engine or a backend

What a translator (`src/compile/`) and a backend (`src/backend/`) have to do. The types are in
`src/ir/mod.rs` and `src/backend/mod.rs`; this page says what their comments leave out.

## What arrives

A kernel reaches a translator after `Kernel::lower`:

- It was checked for the `Target` of the backend (`Validator`), so types fit, values exist where
  they are used, and nothing is used that the target lacks.
- For `Shape::Row` (processors) the body is some values followed by `For` loops along x. `Id(X)`
  does not occur; `Bound(Start)` and `Bound(End)` do. `Return` means: go on with the next
  invocation, which is the next round of the outermost `For` around it.
- For `Shape::Invocation` (GPUs) the body is one invocation, and `Return` ends it.
- No access is `checked` any more (`Checks`). A translator refuses a kernel that still has one.

## What operations mean

`ir::Arithmetic` is the definition: the interpreter computes with it. Every other engine has to
give the same bits. What needs care on most targets:

| | |
|---|---|
| Integers | Wrap. Values of 8 and 16 bits wrap at their own width |
| `Div`, `Rem` of integers | Zero for a divisor of zero. The least number divided by -1 is itself, and the remainder is zero |
| `Shl`, `Shr` | The distance counts modulo the width. `Shr` keeps the sign of signed integers |
| `Min`, `Max` of floats | `min(a, b)` is `b` if `b < a` or `a` is a NaN, else `a`; `max` the same with `>`. So a NaN loses against a number, and of two equal numbers, as `+0` and `-0`, the first comes out. The `min` of most targets leaves the zeros open, and compilers reason about them in ways that do not agree with their own code: write the comparison out |
| `RoundEven` | To the nearest integer, and to the even one of two that are as near |
| `CountOnes`, `LeadingZeros`, `TrailingZeros` | The result has the type of the operand. For zero the last two give the width |
| `Cast` | As Rust's `as`: floats to integers saturate and NaN gives 0; integers to floats round to the nearest; `bool` gives 0 or 1 |
| `Bitcast` | The same bits |
| Comparisons of floats | As IEEE 754: with a NaN only `Ne` is true |
| NaN | Which NaN an operation gives, with which sign and digits, is not defined: engines differ, and so do processors. Tests look at the bits of a float only after every NaN was replaced by one |
| Floats in general | Every operation is rounded once, as IEEE 754 says. Nothing may be fused (`a * b + c`), rearranged or assumed to be finite: turn the target's fast math off |
| `Select` | Both values are computed already; it only chooses |
| `Load { volatile: true }` | Read exactly once (see `Checks::pin`) |
| `Access::displacement` | The element is `index + displacement`, a sum that does not wrap. It is only set in loops that were divided for processors (`Loops`); GPUs get zero |
| `Atomic` | Gives the old value. Integers of 32 and 64 bits; `Min` and `Max` by the sign of the type |
| `CompareExchange` | Compares bits, also of floats. Gives the old value |
| Arrays | An element that was not stored to holds an undefined number: always the same one, and nothing from outside of the kernel (see below) |

A `For` runs while `counter < end`, compared by the sign of the type, and adds one. `counter`,
`start` and `end` have one integer type, which need not be `u32`.

## Arguments

A kernel reads its arguments from a block of 64-bit slots (`Kernel::slots`):

| Slot | |
|---|---|
| 0 | The number of invocations along x (low half) and y (high half) |
| 1 | The number along z (low half) |
| 2 | The position that the device counts from along x (low half) and y (high half) |
| 3 | The same along z (low half) |
| Each `Parameter::Value` | One slot, with the bits of the value in the low end |
| Each `Parameter::Buffer` | Two slots: the address of the first element, then the number of elements (low half) |

`Id(axis)` is the position that the device counts from plus the position that the device gives.
A device that starts more invocations than were asked for (to fill a group) must not run the body
for them: the translator compares `Id` with `Size` first.

Where a backend binds buffers instead of passing addresses, the address slot holds zero and the
length slot still holds. Kernels for Metal add the slot to the address: this hides from Apple's
compiler where a pointer comes from.

**Buffers may overlap.** A program may pass one buffer, or slices that share elements, as several
parameters, and see one element as several types. The translator has to keep the compiler behind it
from taking the opposite for granted (Apple's marks every buffer parameter as sharing nothing).

**Variables start as zero** in each invocation. **Arrays** are zero when a kernel starts. For a
processor that is a row, so an invocation may find what another one of its row left. Kernels of the
macros always fill an array first. One that was made with `ir::Builder` need not, and what it reads may
become an index: that is why every element has to hold one definite number, which a language of
shaders does not promise by itself.

## Machines

The JIT (`src/compile/jit/`) goes through a kernel once for all processors. A `Machine` writes the
instructions of one of them. To add a processor is to add a machine, and to name its architecture in
`jit/mod.rs`, `tests/jit.rs`, `tests/random.rs` and, for how it renews its caches, in `jit/memory/`.

| Machine | Integers of 64 bits | |
|---|---|---|
| `X86_64`, `AArch64`, `RISCV<true>` | In registers for integers | |
| `X86_32` | In registers for floats (SSE) | Instructions take operands from the frame and numbers (`Machine::DIRECT`) |
| `AArch32` | In registers for floats (VFP) | NEON computes with them where it exists, and never with floats: it takes subnormal ones for zero |
| `RISCV<false>` | In pairs of registers | |

Why integers of 64 bits are where they are: kernels have few of them, as indices and positions are
`u32`. x86 has 7 registers for integers and ARM 14, some of which every step needs for itself, so
pairs would leave nothing for the `u32`. Both can move 64 bits between the two kinds of registers.
RISC-V with 32 bits cannot, and has 31.

Considered and not chosen:

- **Rewriting integers of 64 bits as two of 32 in `ir`**, before the machines. It needs operations
  that the kernel language does not have (carries, the high half of a product), and hides from x86 and
  NEON that they can add 64 bits at once.
- **Keeping them on the stack always.** Simple, and hashes of 64 bits would mostly wait for memory.
- **One machine for x86 with 32 and 64 bits.** The opcodes are the same and little else: registers,
  calls, operands in memory, everything about 64 bits.

What takes dozens of instructions calls a function of Rust (`Helper`), which computes with
`ir::Arithmetic`, so it is right by definition: quotients of 64 bits on all machines of 32, their
conversions from and to floats, quotients on ARM without divisions, and counting bits on RISC-V
without Zbb. It takes its operands from the frame, and the machine saves what it may change.

Easy to get wrong:

- **RISC-V holds a `u32` with the sign of its bits** in 64-bit registers. An index has to lose it
  before it becomes part of an address.
- **RISC-V converts a NaN to the largest integer**, and divides by zero to -1.
- **ARM shifts by the low byte of a register**: by 32 or more nothing is left, so distances are cut.
- **Jumps with a condition reach 4 kibibytes on RISC-V.** A kernel that needs more is translated again
  with longer ones.
- **The caches of other processors.** On ARM and RISC-V, only the system can renew them for a program
  (`cacheflush`, `riscv_flush_icache`). Neither is known here for systems other than Linux.

## What a backend promises

- **Order.** Work happens in the order in which it was asked for. `Memory::read` and `write`
  return after everything that was started before, and `Backend::wait` after everything. A backend whose
  device cannot be waited for implements `read_async` and `wait_async` and lets `Blocking::wait` wait for them.
- **Memory is zero** when it is allocated, and is at least as large as asked for.
- **Buffers stay alive** as long as work uses them: `run` takes the `Arc`s of its arguments.
- **Engines.** `DeviceOptions::engines` says what is allowed. With `precompiled`, look the kernel up
  by `Fingerprint::of(&kernel, FORMAT)` in `DeviceOptions::precompiled`. With `jit`, translate and
  let the driver compile. A GPU has no interpreter. If nothing is allowed that works, the error is
  `Error::Compile` and says why each engine did not.
- **Errors.** What fails because of input, the device or the driver is an `Error`; nothing panics.
  A driver that is missing means that `list` gives no devices.
- **Drivers are loaded at run time.** Nothing links against a driver or an SDK.

## Checking

`tests/random.rs` runs random kernels on the device that `MIBRI_BACKEND` names, and compares every
result with the interpreter. `MIBRI_SEEDS=0..5000` chooses the seeds. A seed that differs gives a
kernel to look at:

```bash
MIBRI_BACKEND=vulkan MIBRI_SEEDS=17..18 cargo test --test random
```

`tests/language.rs` has kernels that are written with the macros.
