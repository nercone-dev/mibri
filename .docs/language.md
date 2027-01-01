# The kernel language and its representation

A kernel is written as a Rust function, but the host never computes what its body says. A macro
turns the body into calls, and these calls record what the kernel does:

```text
out[i] = x * 2.0;            what the user writes
      |
crates/mibri-macros          rewrites what Rust cannot overload
      |
src/kernel, src/support.rs   the calls: each works on the builder of the current thread
      |
src/ir                       Builder records, Validator checks
      |
ir::Kernel                   what all translators start from
```

## What the macro rewrites

Values of a kernel are `Expr`s, and Rust's own operators are overloaded for them. The macro
(`mibri-macros/src/body.rs`) parses the body and rewrites only what cannot be overloaded:

| Source | Becomes |
|---|---|
| `let mut x = v` | `let mut x = Support::lift(v)`: a value of the kernel, whatever `v` was |
| `if c { a } else { b }` | `Support::branch`: both blocks are recorded, and the variables merged |
| `match x { 1 => a, _ => b }` | A chain of such `if`s. Any other `match` stays one of the host |
| `while`, `loop`, `for i in a..b` | `Support::repeat` and `Support::count` |
| `#[unroll] for`, `for` over anything but a range | Stays a loop of the host: the body is recorded once for each round |
| `break`, `continue`, `return` | `Loop::exit`, `Loop::next`, `Support::leave` |
| `a == b`, `a < b` | `Support::eq(&a, &b)`, `Support::lt(&a, &b)`: a `bool` for values of the host, an `Expr<bool>` for values of a kernel |
| `a && b` | `Support::and(a, \|\| b)`: an `if`, unless `b` is cheap and has no effects |
| `x as T` | `Support::cast::<T, _>(x)` |
| `a[i]`, `a[i] = v`, `a[i].f += v` | `a.element(i)`, `a.set_element(i, v)`, or both around the change of a field |
| `S { f: v }` | The structure that `S` is inside of kernels (`<S as KernelType>::Value`) |
| `host!(e)` | `e`, as it is |

Everything else is copied: calls, methods, closures, items, macros.

### Variables

A `let mut` variable is a Rust variable that holds a value of the kernel. Assigning to it is plain
Rust. What needs care is where two ways through the kernel meet:

- **`if`.** Both blocks run while the kernel is recorded, one after the other. Before the second,
  the variables get back the values they had before the first. At the end each scalar of each
  variable becomes the value of the block that was taken: the same value if both agree, a `Select`
  if both blocks are a few pure operations (`Branch::SPECULATED`), else a variable of the kernel
  (`ir::Local`) that both blocks store to.
- **Loops.** The variables live in `ir::Local`s while the loop runs: they are loaded at the start
  of the body and stored wherever it ends, repeats or is left. `ir::Tidy` removes the locals of
  variables that the loop did not change.
- **Conditions of the host.** With a `bool`, an `if` runs one block, and the kernel has only that.

The macro passes every `let mut` variable in scope (`Translator::variables`), as
`&mut [&mut dyn Merge]`. Why all of them is in [decisions.md](decisions.md).

A block that ends with `break`, `continue` or `return` gives no value: the macro notes this
(`Node::diverges`), and the `if` takes the value of the other block.

### Literals

Literals stay Rust literals. `x * 2.0` works because `Expr<f32>: Mul<f32>`; a literal alone, as in
`let mut n = 0;`, gets Rust's default type, which is why such literals need a suffix. `Join` makes
`if c { x } else { 0.0 }` work: the type of one block is a parameter of the trait that the other
implements, so the compiler infers the literal from it.

## Types

`KernelType` ties a type of the host to its value inside of a kernel (`Value`), and names its
scalars with their offsets (`layout`). Structures and vectors are split into scalars everywhere:
no target ever sees a structure, so its layout rules do not matter.

Vectors are one type for both sides: `Vector3<f32>` on the host, `Vector3<Expr<f32>>` in a kernel.

`Resource` is what kernels take by reference (`Buffer`, `Image`): it says which arguments it is
made of, and what the kernel gets for it.

## The representation

`ir::Kernel` is a tree of statements with `If`, `Loop` and `For`, and without jumps. C-like
languages need this structure, SPIR-V demands it, and it is easy to translate everywhere else.

Values are scalars that are assigned once. Variables are separate (`LoadLocal`, `StoreLocal`), so
there are no phi nodes.

[engines.md](engines.md) says what each operation means, and what reaches a translator.

## Builder

`Builder` adds statements, and simplifies on the way: it folds constants (but none whose result is
a NaN, see [decisions.md](decisions.md)), drops `x * 1` and `x + 0`, computes equal pure
operations of a block once, and leaves out a store of what was just loaded from the same place
(assigning to one field of an element writes the others back).

`Builder::plainly` records without any of this. The tests compare both ways.
