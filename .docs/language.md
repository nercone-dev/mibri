# The kernel language and its representation

A kernel is written as a Rust function, but the host never computes what its body says. A macro
turns the body into calls, and these calls record what the kernel does:

```text
out[i] = x * 2.0;            what the user writes
      |
crates/mibri-macros          turns syntax that Rust cannot overload into calls
      |
src/kernel, src/support.rs   the calls: each works on the builder of the current thread
      |
src/ir                       Builder records, Validator checks, Optimizer cleans up
      |
ir::Kernel                   what all translators start from
```

Why it is done this way is in [decisions.md](decisions.md#kernels-are-recorded-at-run-time).

## From syntax to calls

`#[kernel] fn f(..)` becomes a function that takes the host's types and returns an `Invocation`: a
key, the arguments, and a closure that records the body. The key holds the `TypeId` of the function
for its generic parameters, the values of the constants, and the size of the workgroup. Equal keys
mean equal kernels, so a device compiles each once.

Inside of the closure a `u32` of the kernel is an `Expr<u32>`, which is the number of a value in the
representation. Rust's own operators work on it where they can be overloaded. The rest is rewritten
in `body/`, which has a file for each kind of syntax:

| Source | Becomes |
|---|---|
| `a == b`, `a < b` | `Language::eq(a, b)`, `Language::lt(a, b)`, as Rust's comparisons always give a `bool` |
| `a && b` | `Condition::and`: a branch, unless `b` has no effects |
| `if`, `while`, `for` | `Flow::if_else`, `Flow::while_loop`, `Flow::for_each`, with closures |
| `match` on literals | A chain of `if`s. Any other `match` is decided while the kernel is recorded |
| `x as T` | `Language::cast` |
| `let mut x` | A variable of the kernel, with a `Place` |
| `1`, `1.5` | `Support::integer`, `Support::float`, whose type follows from the use |
| `s.field`, `v.x` on a variable | A part of its `Place`, so that it can be assigned to |

- **Conditions.** A `Condition` is a `bool` or an `Expr<bool>`. With a `bool`, an `if` runs one of
  its closures, and the kernel has only that branch.
- **Integer literals** that are cast or used as an index get that type as a suffix
  (`Translator::typed_literal`). Through `Language::cast` they would become an `i32`, for which
  3,000,000,000 is too large. The macro checks the range itself, because Rust's lint does not look
  at what macros write: `out[4_294_967_296]` would silently be element 0.
- **Structure literals** take the type of the counterpart from `KernelType::Value`. Adding `Value`
  to the name would be simpler, but then users would have to import a name that they never wrote.
- **`if let`** matches something of the host. Its condition is copied as it is, with everything it
  does to values of the host.

## Types

`KernelType` ties a type of the host to its value inside of a kernel (`Value`) and to its place in
memory (`Place`). Structures and vectors are split into scalars (`Leaf`) everywhere. No target ever
sees a structure, so its layout rules do not matter.

## The representation

`ir::Kernel` is a tree of statements with `If`, `For` and `While`, and without jumps. MSL and C++
need this structure, SPIR-V demands it, and the engines for processors tell from it which lanes are
active.

Values are scalars that are assigned once. Variables are separate (`LoadLocal`, `StoreLocal`), so
there are no phi nodes.

Vectors were considered and left out. Every GPU of today computes with scalars, and vectors would
double each translator.

### What operations mean

Every operation has one meaning, which each translator has to reach on its target:

| | |
|---|---|
| Integers | Wrap. The builder makes division by zero give 0, and masks shifts |
| Float to integer | Saturates; NaN gives 0 |
| `Min`, `Max` | A NaN loses |
| `Fma` | Rounds once. The builder alone decides where `a * b + c` becomes one; translators turn the target's own contraction off |
| `Language::precise` | Its products never become part of an `Fma`, not even with a sum outside of it |
| `Local::any_order` | What a loop adds to the variable may be added in any order (`Language::any_order`). Otherwise one after the other |
| Private arrays | Undefined at first. The kernel language fills every one it makes, so targets need not |
| `f16` | Rounded when it goes to memory, is converted or reinterpreted. In between, also in variables, a target without `f16` keeps the precision of `f32` |
| Order of `bool` | `false` is less. The builder makes it of `Not`, `And` and `Or`, because no target compares them |
| Subgroup operations | All lanes that exist take part |
| `Return` | Ends the invocation of a compute kernel. Shaders have none, because what they give is read at their end: `Invocation::build` turns returns into a way there (`Builder::contain_exits`) |
| `Discard` | The pixel is not written, but the invocation goes on, so that the derivatives of its neighbours stay right |

Blocks can lie 200 deep (`Target::deepest`). Everything that goes through a kernel does so
recursively, and the stack of a thread is small, above all in a program built without optimization.

### Where a target lacks an operation

`Target` says what is missing, and the kernel language records something else in its place.

**Functions.** Where a target's `sin` or `exp` is missing or too coarse (`Target::own_math`), `Math`
computes it with polynomials that are written in the kernel language. The remainder of floats is
such a function too. If one of the replaced operations still reaches Vulkan or CUDA, `Format::write`
gives an error.

**`Fma` that may round twice.** GLSL's may. `Math` must not rely on it then (`Target::exact_fma`):
with it, the sine of 100,000 is wrong by one part in 70. `Math::quadrant` has another way for this
case.

**Subgroup operations for a type that is not in `Target::reductions`** are made of shuffles
(`Subgroup::reduce`). All lanes of a subgroup have to get the same result, which takes some care:

- `Subgroup::reduce` and all engines for processors add lanes up in one order: the upper half to the
  lower one, until one lane is left. If each engine had an order of its own, sums of floats would
  depend on whether there is a build script.
- A lane must not use more digits of its own value than the others see. So halves are added as
  `f32`, and nothing is fused with a product (`Builder::precisely`). Derivatives in squares of four
  lanes need the same (`Builder::lane_derivative`). Mistakes of this kind showed only on CUDA and
  HIP.
- Running sums, and sums in subgroups that miss lanes, still differ between the engines of a
  processor for `f64`.

**CUDA's masks.** The PTX translator names the lanes that take part in an operation. It takes those
that exist and not `activemask`, which may change when the hardware splits a warp. This is why all
lanes have to reach such an operation. A shuffle within a square of four lanes (`lane ^ 1`,
`lane ^ 2`, as in derivatives) names only this square (`PTXWriter::square`): a fragment shader may
ask for a derivative, or sample a texture, under a condition that is the same for the square but not
for the warp. With all lanes in the mask it would wait for lanes that never come.

## Builder

`Builder` adds statements, and simplifies on the way: it folds constants, drops `x * 1` and `x + 0`,
and forms `Fma`. It also tracks how large values can be (`Builder::maximum`), so that many indices
need no check. Loops give such limits, also backwards and with steps, and so do conversions from
small integers.

`Builder::build` sets the usual float mode (`FloatMode`). A thread that takes subnormal numbers for
zero, as threads for sound do, would fold constants wrongly, and all other threads would get these
with the kernel.

## Validator

`Validator` runs on every kernel, and translators rely on it. It checks

- types, and whether an operation means anything for them (`UnaryOp::accepts`),
- that values are used where they are visible,
- that statements stand where they are allowed, also by stage,
- that arrays, arguments and tiles exist, and that read-only buffers are not written to.

Its most useful finding is a value that is used outside of the closure it was computed in. Safe code
can do that by carrying an `Expr` out in a `Cell`. The match over `Op` names every operation, so
that a new one cannot be forgotten.

It cannot check addresses, as a pointer without a bound may lead anywhere. This is why reaching the
builder from outside of the crate (`Builder::access`) is `unsafe`.

## Optimizer

`Optimizer` does what the compilers of the targets do not do, or do late:

- Equal computations are done once.
- Computations leave loops they do not depend on. Nothing leaves an `if` alone, as it may not be
  needed. If there is a loop around the `if`, a computation leaves both: it may then run once
  although no lane needed it, instead of in many rounds.
- Variables whose value is known are not read. The CPU gains most from this: unrolled polynomials
  became three times as fast when variables no longer went through a blend with the mask of active
  lanes.
- What nobody reads is dropped (`optimize/unused.rs`). A variable counts as read only if something
  that can be seen from outside depends on it. A sum that is only read to add to it is no result;
  one that was left over in a loop took nine tenths of the time.
- At the end, values and variables get numbers without gaps. Tables that are indexed by them get
  smaller, and a device without `f64` does not refuse a kernel for a constant that was folded away.

## After that

Two more changes depend on the device. `ir::Gatherer` puts small workgroups together
([backends.md](backends.md#small-workgroups-on-gpus)), and `ir::loops` takes bounds checks out of
loops ([decisions.md](decisions.md#loops-ask-before-they-start)).
