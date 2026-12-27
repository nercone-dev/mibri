# The kernel language and its representation

## Staging

`#[kernel] fn f(..)` becomes a function with the host's types that returns an
`Invocation`: a key, the arguments, and a closure that records the body. The key holds
the function's `TypeId` for its generic parameters, the values of the constants and the
workgroup size. Equal keys mean equal kernels, so a device compiles each once.

Recording runs the body with values of another stage: a `u32` of the kernel is an
`Expr<u32>`, the number of a value in the representation. Rust's own operators work on
these where they can be overloaded. What cannot be overloaded, the macros rewrite:

| Source | Becomes |
|---|---|
| `a == b`, `a < b` | `Language::eq(a, b)`, ...: Rust's comparisons always give a `bool` |
| `a && b` | A branch, unless `b` has no effects |
| `if`, `match`, `while`, `for` | `Flow::...` with closures |
| `x as T` | `Language::cast` |
| `let mut x` | A variable of the kernel, with a `Place` |
| `1`, `1.5` | `Language::integer`, `Language::float`, whose type follows from the use |
| `s.field`, `v.x` on a variable | A part of the `Place`, so that it can be assigned to |

A structure literal takes the type of its counterpart from `KernelType::Value`. Pasting `Value` behind the name was simpler, but
the name `PairValue` had to be imported then, and nobody could know.

An integer literal that is cast, or is an index, gets that type as its suffix (`Translator::typed_literal`). Rust lets it follow from the use, but
through `Language::cast` it became an `i32`, for which 3,000,000,000 is too large. The macro checks the range itself, as Rust's lint does not look at what macros
write: `out[4_294_967_296]` was element 0 for a moment.

The condition of an `if let` is copied as it is, with all it does to values of the host.

A `Condition` is a `bool` or an `Expr<bool>`. With a `bool`, an `if` runs one closure and
the kernel contains only that branch.

`KernelType` ties a type to its value inside a kernel (`Value`) and to its place in
memory (`Place`). Structures are split into scalars (`Leaf`) everywhere. The targets
never see a structure, so that no target's layout rules matter.

## Representation

`ir::Kernel` is structured: blocks of statements with `If`, `For` and `While`, no
jumps. MSL and C++ need structure, SPIR-V demands it, and the CPU translator finds from
it which lanes are active. Values are scalars that are assigned once. Variables are
separate (`LoadLocal`, `StoreLocal`), so there are no phi nodes.

Vectors were considered and left out: every GPU of today computes with scalars, and
vectors would double each translator.

### Meaning

Every operation has one meaning, which translators have to reach on their target:

| | |
|---|---|
| Integers | Wrap. The builder makes division by zero give 0 and masks shifts |
| Float to integer | Saturates, NaN gives 0 |
| `Min`, `Max` | A NaN loses |
| `Fma` | Rounds once. Contraction of `a * b + c` happens in the builder and nowhere else; translators turn the target's own contraction off |
| `Language::precise` | Its products are never part of an `Fma`, not even with a sum outside of it |
| Private arrays | Undefined contents: the kernel language fills every one it makes, so targets need not |
| `f16` | Rounded when it goes to memory, is converted or reinterpreted. In between, also in variables, a target without `f16` keeps the precision of `f32` |
| Order of `bool` | `false` is less. The builder makes it of `Not`, `And` and `Or`, because no target compares them |
| Subgroup operations | All lanes that exist take part |
| `Return` | Ends the invocation of a compute kernel. Shaders have none: what they give is read at their end, so `Invocation::build` turns `Flow::return_kernel` into a way there (`Builder::contain_exits`) |
| `Discard` | The pixel is not written, but the invocation goes on, so that derivatives of its neighbours stay right |

Blocks can lie 200 deep (`Target::deepest`). Every step goes through them recursively, and a thread's stack is small,
above all in a program built without optimization.

The PTX translator forms subgroup operations over the lanes that exist and not over
`activemask`, which may change when the hardware splits a warp. This is why all lanes
have to reach them. A shuffle to a lane of the same square (`lane ^ 1`, `lane ^ 2`: derivatives) only names the four lanes of
the square (`PTXWriter::square`): a fragment shader may ask for a derivative, or sample a texture, under a condition that is the same for the
square but not for the warp. With all lanes in the mask it waited for lanes that never came.

Where a target's `sin`, `exp` or `pow` is missing or differs too much, `Math` has
polynomials written in the kernel language (`Target::own_math`). The remainder of
floats is such a function, too. The operation of the representation that they replace is an error on Vulkan and CUDA (`Format::write`).

### Builder

The builder folds constants, simplifies (`x * 1`, `x + 0`), forms `Fma`, and tracks
upper limits of indices to leave out bounds checks. Loops give them, also backwards and with steps, and so do conversions from
small integers.

### Optimizer

It does what the targets' own compilers do not do or do late: equal computations are
done once, computations leave loops they do not depend on, variables whose value is
known are not read, writes nobody reads are dropped. A variable counts as read only if something that can be seen from
outside depends on it (`Uses`): a sum that is only read to add to it is no result. Before, one that was left over in a
loop took nine tenths of the time. It never moves a computation out
of an `if` alone. The CPU gains most: unrolled polynomials became three times as fast when variables
stopped going through a blend with the mask of active lanes.

At the end values and variables get new numbers without gaps. Tables that are indexed by them get smaller, and a kernel is not
refused by a device without `f64` for a constant that was folded away.

A computation inside of an `if` inside of a loop may leave both. It may then run once although
no lane needed it, instead of in many rounds.

### Validator

It checks types and whether operations mean something for them (`UnaryOp::accepts`), visibility,
placement, stages, that arrays, arguments and tiles exist, and that nothing is written to buffers that are read. The match over
`Op` names every operation, so that a new one cannot be forgotten. It
cannot check addresses: a pointer without a bound may lead anywhere. This is why reaching
the builder from outside of the crate (`Builder::access`) is `unsafe`.

It runs on every kernel. Its most useful finding is a value that is used outside of the
closure it was computed in, which safe code can do by smuggling an `Expr` through a
`Cell`. Translators rely on it.
