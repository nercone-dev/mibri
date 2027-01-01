# Writing kernels

A kernel is a function that a device runs many times at once, each time at another position of a
grid. One such run is an *invocation*.

```rust
use mibri::prelude::*;

#[kernel]
fn squares(numbers: &mut [u32]) {
    let i = Grid::id().x;
    numbers[i] *= numbers[i];
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let numbers = device.buffer_from(&[1u32, 2, 3, 4])?;
device.run(squares(&numbers), 4)?;
assert_eq!(numbers.read()?, [1, 4, 9, 16]);
# Ok(())
# }
```

Calling `squares(&numbers)` runs nothing. It gives an `Invocation`: the kernel with its arguments.
`Device::run` takes it together with the size of the grid: a number of invocations, or up to three
of them (`[width, height]`, `[width, height, depth]`).

An invocation is an ordinary sequential program. Invocations do not wait for each other and have no
order; what they share is the buffers.

## Parameters

| Parameter | Argument | |
|---|---|---|
| `x: &[T]` | `&Buffer<T>` | A buffer that the kernel reads |
| `x: &mut [T]` | `&Buffer<T>` | A buffer that the kernel reads and writes |
| `x: &Image<T>`, `x: &mut Image<T>` | `&Image<T>` | A [picture](devices.md#pictures) |
| `x: T` | `T` | A value: a number, a vector, a structure |
| `#[constant] x: T` | `T` | A value that is [compiled into the kernel](#constants-and-generic-kernels) |

If several invocations write the same element, or one writes what another reads, the result is
undefined, unless they use [atomic operations](#atomic-operations).

## Positions

| | |
|---|---|
| `Grid::id()` | The position of the invocation, with `.x`, `.y` and `.z` |
| `Grid::size()` | The size of the grid |
| `x.len()` | The length of a buffer |

Reading outside of a buffer gives zero, and writing there does nothing. Where an index goes in
steps with the position or with a loop (`i`, `i + 1`, `y * width + x`), this costs nothing on
processors: the rounds that are inside are found before the loop starts. A part of a kernel that
is known to be right can go without the checks altogether:

```rust
use mibri::prelude::*;

#[kernel]
fn double(values: &mut [f32], lookup: &[u32]) {
    let i = Grid::id().x;
    // SAFETY: the numbers in `lookup` are indices of `values`.
    unsafe { Bounds::unchecked(|| values[lookup[i]] *= 2.0) };
}
# fn main() {}
```

## Types

| Type | |
|---|---|
| `u8 u16 u32 u64 i8 i16 i32 i64 f32` | On every device |
| `f64` | Where `DeviceInfo::float64` is true: not on Apple's GPUs |
| `bool` | In kernels, not in buffers |
| `Vector2<T>`, `Vector3<T>`, `Vector4<T>` | Vectors without padding, with the names `Float3`, `Int2`, `UInt4` and so on for `f32`, `i32` and `u32` |
| Your structures | With [`#[derive(KernelType)]`](#structures) |
| `[T; N]` | [Arrays](#variables-and-control-flow), as variables only |

A number in a kernel is an `Expr<T>`, and a vector of a kernel is the same `Vector3` with `Expr`s
in it. Rust's operators work on both, also together with numbers of the host (`x * 2.0`). The API
reference of `Expr` lists the functions.

## Arithmetic

Arithmetic means the same on every device, to the last bit:

- Integers wrap. Division and remainder by zero give zero.
- Shifts use the distance modulo the width of the type.
- `as` converts as Rust does: floats to integers saturate, and NaN becomes zero.
- `min` and `max` of a NaN and a number give the number. Of two equal numbers, as `0.0` and
  `-0.0`, they give the first.
- Sums, differences and products of floats are rounded once each, in the order that is written:
  nothing is fused or rearranged.
- `sin`, `exp`, `powf` and the like are written with these operations, so they give the same bits
  everywhere too. In their usual ranges they are within a few units in the last place of the exact
  result; the API reference says where that ends (`powf` with huge results, `sin` of large angles).

Three things remain open:

- Which NaN an operation gives (its sign and digits). Every device gives a NaN.
- Quotients and square roots of floats on GPUs, which some round wrongly in the last place.
- Very small (subnormal) floats, which some GPUs take for zero.

The remainder of floats (`%`) is what the division leaves: exact while the quotient has few digits.

Since sums keep their order, a loop that adds up floats one after the other is as slow on a
processor as it looks. Where the order does not matter to you, give the loop several sums:

```rust
use mibri::prelude::*;

/// The sum of each row of `width` numbers, which is a multiple of 8.
#[kernel]
fn sums(values: &[f32], out: &mut [f32], width: u32) {
    let row = Grid::id().x;
    let mut lanes = [0.0f32; 8];
    for i in 0..width / 8 {
        #[unroll]
        for lane in 0..8u32 {
            lanes[lane] += values[row * width + i * 8 + lane];
        }
    }
    let mut sum = 0.0f32;
    #[unroll]
    for lane in 0..8u32 {
        sum += lanes[lane];
    }
    out[row] = sum;
}
# fn main() {}
```

## Variables and control flow

`let` names a value, and `let mut` makes a variable of the kernel. `if`, `match` on numbers,
`for` over ranges, `while`, `loop`, `break`, `continue` and `return` work as in Rust.

```rust
use mibri::prelude::*;

#[kernel]
fn collatz(numbers: &mut [u32]) {
    let i = Grid::id().x;
    let mut n = numbers[i];
    let mut steps = 0u32;
    while n != 1 {
        n = if n % 2 == 0 { n / 2 } else { 3 * n + 1 };
        steps += 1;
    }
    numbers[i] = steps;
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let numbers = device.buffer_from(&[1u32, 6, 27])?;
device.run(collatz(&numbers), 3)?;
assert_eq!(numbers.read()?, [0, 8, 111]);
# Ok(())
# }
```

An array `let mut a = [0.0f32; 16];` belongs to the invocation. Its indices are checked as those of
buffers are.

### What to write differently than in Rust

| Instead of | Write |
|---|---|
| `if c { a } else { b }` for arrays or buffers, or swapping them there | Which array or buffer a name stands for is fixed: copy elements, or pass indices |
| `f(&mut out[i])` | `let mut x = out[i]; f(&mut x); out[i] = x;`: an element has no address |
| `return` in a closure | The value as its last expression |
| `match` with more than about 100 literals | A buffer to look the values up in |
| `let mut count = 0;` | `let mut count = 0u32;`: a literal that nothing else gives a type needs a suffix |
| `if c { 1.0 } else { 2.0 }` | `if c { 1.0f32 } else { 2.0 }`: the same, where every block gives a literal. The same for the arms of a `match` |
| `values[i as usize]` | `values[i]`: an index is a `u32` |
| `for i in 0..=n` | `for i in 0..n + 1` |
| `for i in 0..8` | `for i in 0..8u32`: the type of the counter |
| `return value;` in a `#[function]` | The value as the last expression |
| `let x: f32 = a * 2.0;` | `let x = a * 2.0;`, or `let x: Expr<f32> = ...` |

The compiler refuses labels on loops, `break` with a value, `let ... else`, and `match` on anything
but literals where the value belongs to the kernel.

### Values of the host

Plain Rust values can be used in a kernel: its constants, and whatever is computed from them. An
`if` on such a value chooses what becomes part of the kernel; a `match` on it works with every
pattern. `#[unroll]` on a `for` makes a loop of the host: the kernel gets its body once for each
round.

What a kernel decides cannot change a value of the host. A `Cell` of the host that is set inside of
an `if` on a value of the kernel is always set, and an unrolled loop cannot be left there (this
panics when the kernel is recorded).

`host!(...)` leaves an expression as it is, where the macro would take it for a part of the
kernel. Assigning to an element of a `Vec` or an array of the host is such a case.

## Functions

Kernels call functions marked `#[function]`. They are written like kernels, take values, `&mut`
references to variables and buffers, and give values:

```rust
use mibri::prelude::*;

#[function]
fn length(v: Float2) -> f32 {
    (v.x * v.x + v.y * v.y).sqrt()
}

#[kernel]
fn lengths(vectors: &[Float2], out: &mut [f32]) {
    let i = Grid::id().x;
    out[i] = length(vectors[i]);
}
# fn main() {}
```

A function is recorded where it is called, so it can call itself only if `#[constant]` parameters
decide when it stops.

## Structures

```rust
use mibri::prelude::*;

#[derive(Clone, Copy, KernelType)]
#[repr(C)]
struct Particle {
    position: Float3,
    mass: f32,
    velocity: Float3,
    age: f32,
}

#[kernel]
fn advance(particles: &mut [Particle], time: f32) {
    let i = Grid::id().x;
    let velocity = particles[i].velocity;
    particles[i].position += velocity * time;
    particles[i].age += time;
}
# fn main() {}
```

A structure needs `#[repr(C)]`, fields whose types kernels know, and no padding: order the fields
by size, or add fields where the gaps would be. The compiler checks all this.

## Constants and generic kernels

`#[constant]` parameters and generic types make one source serve many uses. Each value and type
gives a kernel that is compiled for it:

```rust
use mibri::prelude::*;

#[kernel]
fn power<T: Integer>(values: &mut [T], #[constant] exponent: u32) {
    let i = Grid::id().x;
    let base = values[i];
    let mut result = base;
    #[unroll]
    for _ in 1..exponent {
        result *= base;
    }
    values[i] = result;
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let small = device.buffer_from(&[1u16, 2, 3])?;
let large = device.buffer_from(&[1i64, -2, 3])?;
device.run(power(&small, 2), 3)?;
device.run(power(&large, 5), 3)?;
assert_eq!(small.read()?, [1, 4, 9]);
assert_eq!(large.read()?, [1, -32, 243]);
# Ok(())
# }
```

`#[kernel]` turns the function into code that *records* what it does. When the kernel is first
used on a device, this code runs once on the host, and the recording is compiled for the device
(or found among the kernels that were [compiled with the program](precompiling.md)). So whatever
is computed from plain Rust values is known by then, and costs nothing when the kernel runs.

A constant can be of any type that implements `mibri::Constant`: numbers, `bool`, strings, tuples,
arrays, `Vec` and `Option` of them do.

## Atomic operations

Elements of buffers have atomic operations, for what several invocations change:

```rust
use mibri::prelude::*;

#[kernel]
fn histogram(values: &[u8], bins: &mut [u32]) {
    let value = values[Grid::id().x] as u32;
    bins.atomic_add(value, 1);
}
# fn main() {}
```

| Type | Operations |
|---|---|
| `u32`, `i32` | `atomic_add`, `atomic_min`, `atomic_max`, `atomic_and`, `atomic_or`, `atomic_xor`, `atomic_exchange`, `compare_exchange`, `atomic_update` |
| `u64`, `i64` | The same, where `DeviceInfo::atomic64` is true |
| `f32`, `f64` | `atomic_add`, `atomic_min`, `atomic_max`, `atomic_exchange`, `compare_exchange`, `atomic_update` |

Each gives the value from before, and orders nothing but the element itself.

## Kernels without the macro

A program that makes kernels while it runs builds an `Invocation` itself: a type that names the
kernel, its constants, its arguments, and a body that declares the parameters and computes with
`Expr`. `mibri::support` has what the macros write; `tests/manual.rs` shows a kernel made this way.

## Fast kernels

- **Let neighbours read neighbours.** A GPU runs dozens of invocations with neighbouring numbers in
  step. It is fast where they read elements that lie next to each other: `x[i]`. If each goes through
  a long part of its own, one element after the other (`x[i * 1024 + k]`), they are all in different
  places at once. On an RX 9060 XT this took up to a hundred times longer.
- **Read several elements at once** where each invocation has to have a part of its own: an inner
  loop of 8 or 16 with `#[unroll]`, and parts of not much more than a hundred elements. This also lets
  processors make vectors. `Reduce` and `Scan` are written in this way.
- **Give a processor enough to do.** A grid with few invocations that do little each runs on one
  thread, and starting any run on a GPU costs a few microseconds.
- **Loops whose indices are `start + k`** for a counter `k` need no checks inside on processors: Mibri
  compares their ends once. An index that comes out of memory is checked each time.
- **Small numbers.** `Expr::<f32>::from_half` and `to_half` read and write floats of 16 bits, which
  take half of the memory and of the time to move it.
- **Do not wait for each other.** Give parts of the work elements of their own, and combine them
  afterwards, in the place of atomic operations on one element.
