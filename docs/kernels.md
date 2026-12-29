# Writing kernels

A kernel is a function that a device runs many times at once, each time with another index. One such
run is an *invocation*.

```rust
use mibri::prelude::*;

#[kernel]
fn squares(numbers: &mut [u32]) {
    let i = Global::id().x;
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
`Device::run` and `Commands::dispatch` take it together with the [number of
invocations](commands.md#how-many-invocations).

## Parameters

| Parameter | Argument | |
|---|---|---|
| `x: &[T]` | `&Buffer<T>` | A buffer that the kernel reads |
| `x: &mut [T]` | `&Buffer<T>` | A buffer that the kernel reads and writes |
| `x: T` | `T` | A value: a number, a vector, a structure |
| `#[constant] x: T` | `T` | A value that is [compiled into the kernel](#constants-and-generic-kernels) |
| `x: Texture2D`, `Sampler`, ... | `&Texture`, `&Sampler`, ... | See [rendering.md](rendering.md#textures) |

All invocations share the buffers. If several invocations write the same element, or one writes what
another reads, the result is undefined unless they use [atomic operations](#atomic-operations) or a
[barrier](#workgroups).

## Indices

| | |
|---|---|
| `Global::id()` | The position among all invocations, with `.x`, `.y` and `.z` |
| `Global::size()` | The number of invocations asked for |
| `Group::id()`, `Group::count()` | The position of the [workgroup](#workgroups), and the number of workgroups |
| `Local::id()`, `Local::index()` | The position in the workgroup |
| `Subgroup::lane()`, `Subgroup::size()` | The position in the [subgroup](#subgroups), and its size |
| `Subgroup::id()`, `Subgroup::count()` | The position of the subgroup in the workgroup, and the number of subgroups there |
| `x.len()` | The length of a buffer |

Reading outside of a buffer gives zero, and writing there does nothing. Shared and private arrays
clamp the index instead.

These checks cost little where Mibri can tell that an index fits, and something where it cannot. A
part of a kernel that is known to be right can go without them:

```rust
use mibri::prelude::*;

#[kernel]
fn double(values: &mut [f32]) {
    let i = Global::id().x;
    // SAFETY: the kernel only runs with as many invocations as elements.
    unsafe { Language::unchecked(|| values[i] *= 2.0) };
}
# fn main() {}
```

`Device::open_unchecked` turns the checks off for all kernels of a device.
[performance.md](performance.md#indices-and-loops) says how to write indices that need no check.

## Types

| Type | |
|---|---|
| `u8 u16 u32 u64 i8 i16 i32 i64` | On every device |
| `f32`, `f16` | On every device. Where the hardware has no `f16`, it is computed as `f32` and keeps those digits until it goes to memory |
| `f64` | Where `DeviceInfo::float64` is true: not on Apple GPUs |
| `bool` | In kernels, not in buffers |
| `Float2..4`, `Int2..4`, `UInt2..4`, `Vector<T, N>` | Vectors without padding: a `Float3` takes 12 bytes |
| `Float4x4` | Four columns of `Float4` |
| `Pointer<T>` | An [address](#pointers) in the memory of the device |
| Your structures | With [`#[derive(KernelType)]`](#structures) |

**Vectors** are made with `Float3::new(x, y, z)` on the host, and with `float3(x, y, z)` in a
kernel.

**Literals** such as `0` or `1.5` take the type that their use asks for. Where nothing tells the
type, as in `let mut count = 0u32;`, they need a suffix. For a half, write `1.5 as f16`, except
after `let x: f16 =`.

**Arrays** are variables only: `let mut a = [0.0f32; 16];` makes one, and functions take it as
`&mut a`. They cannot be parameters of kernels or fields of structures.

## Arithmetic

Arithmetic means the same on every device, and nothing is undefined:

- Integers wrap. Division and remainder by zero give zero.
- Shifts use the distance modulo the width of the type.
- `as` converts as Rust does: floats to integers saturate, and NaN becomes zero.
- `min` and `max` of a NaN and a number give the number. `clamp` of a NaN gives the lower limit.

Numbers have most of the functions that Rust's have (`abs`, `min`, `sqrt`, `sin`, `count_ones`,
...), and some more:

| | |
|---|---|
| `condition.select(a, b)` | One of two values, both of which are computed |
| `x.cast::<U>()`, `x.bitcast::<U>()` | The same as `as`, and the same bits as another type |
| `x.mix(y, t)`, `x.step(edge)`, `x.smoothstep(low, high)` | As in shading languages |
| `x.mul_high(y)`, `x.dot4_unsigned(y)`, `x.dot4_signed(y)` | The high half of a product, and products of four packed bytes |
| `a.dot(b)`, `a.cross(b)`, `a.length()`, `a.normalize()`, `a.reflect(normal)` | Of vectors |

A number in a kernel is an `Expr<T>`, and a vector a `Vector`. The API reference of these two types
lists all functions.

The last bits of floats can differ between devices:

- A product and a sum may be computed with one rounding (fused). `Language::precise(|| ...)`
  prevents this, so that all devices agree to the last bit on sums, differences and products.
  Quotients, roots and functions such as `sin` may still differ.
- Sums in a loop keep their order. `Language::any_order` [lets go of it](#sums-in-any-order).
- The accuracy of `sin`, `exp` and similar functions differs. Beyond some millions, `sin` and `cos`
  may be completely wrong, so bring angles into a few turns first.
- `powf` is precise to some units in the last place for results near 1, and to about 80 units where
  the results leave the range of `f32`.
- Very small (subnormal) `f32` may count as zero.

[platforms.md](platforms.md#differences) lists what differs on which backend.

### Sums in any order

`sum += x[i]` in a loop adds up floats one after the other, and each sum is rounded before the next
one starts. A processor has to wait for each of them, and may not keep several sums at once as one
would write it by hand. If the last bits do not matter, say so:

```rust
use mibri::prelude::*;

#[kernel(workgroup = 1)]
fn lengths(vectors: &[f32], out: &mut [f32], width: u32) {
    let row = Global::id().x;
    let mut sum = 0.0f32;
    Language::any_order(|| {
        for i in 0..width {
            let x = vectors[row * width + i];
            sum += x * x;
        }
    });
    out[row] = sum.sqrt();
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let vectors = device.buffer_from(&[3.0f32, 4.0, 6.0, 8.0])?;
let out = device.buffer::<f32>(2)?;
device.run(lengths(&vectors, &out, 2), 2)?;
assert_eq!(out.read()?, [5.0, 10.0]);
# Ok(())
# }
```

It holds for the variables that are assigned to inside of it, and for sums, products, `min` and
`max`. On processors such loops can be eight times as fast. On GPUs, whose lanes each have a sum of
their own, it changes nothing.

## Variables and control flow

`let` names a value, and `let mut` makes a variable. `if`, `match`, `for` over ranges, `while`,
`loop`, `break`, `continue` and `return` work as in Rust.

```rust
use mibri::prelude::*;

#[kernel]
fn collatz(numbers: &mut [u32]) {
    let i = Global::id().x;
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

### What to write differently than in Rust

| Instead of | Write |
|---|---|
| `values[i as usize]` | `values[i]`: an index is a `u32` |
| `for i in 0..4` with `i` below zero | `for i in 0..4i32`: where nothing gives a type, `i` is a `u32` |
| `for i in 0..=n` | `for i in 0..n + 1` |
| `x << n` where `x: u64` and `n: u32` | `x << n as u64`: both sides have one type |
| `x * 0.5` where `x: T` | `x * T::from_f64(0.5)` |
| `let (a, b): (f32, f32) = f(x);` | `let (a, b) = f(x);` |
| `let mut t = (1u32, 2u32);`, `(a, b) = (b, a);` | A variable for each |
| `return (a, b);` | Tuples as the last expression only |
| `\|a: f32\| a * 2.0` | `\|a\| a * 2.0`: closures have parameters without types |
| `f(x)` where the function around it has `x: &mut T` | `f(&mut *x)` |
| `value.x` where `value` is a structure of the host | `host!(value.x)`, see below |

A variable that is declared without a value (`let x: f32;`) is zero until you assign one.

### What is not available

The compiler refuses these with a message:

- Labels on loops, `let ... else`, `if let` on values of the kernel, and `move` closures.
- Copies of whole arrays.
- A `match` that does not end with a `_` arm, or that tests something other than literals. Ranges
  and names cannot be tested.

Kernels cannot allocate memory. They cannot index a `Vec` or an array of the host either: pass a
buffer.

### Values of the host

The macros take some expressions for values of the kernel although they belong to the host. An
example is a field that has the name of a component (`x`, `r`, `xy`) in a structure of the host.
Wrap such an expression in `host!(...)`. The condition of an `if let` needs no `host!`, because all
of it belongs to the host.

A branch can leave the kernel or loop while the other branches give a value of the kernel. This
works in an `if`, and in a `match` on literals. In an `if let`, or a `match` on a type of the host,
every branch has to give a value.

## Functions

Kernels call functions marked `#[function]`. They are written like kernels, and can take and give
values:

```rust
use mibri::prelude::*;

#[function]
fn length(v: Float2) -> f32 {
    (v.x * v.x + v.y * v.y).sqrt()
}

#[kernel]
fn lengths(vectors: &[Float2], out: &mut [f32]) {
    let i = Global::id().x;
    out[i] = length(vectors[i]);
}
# fn main() {}
```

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
    let i = Global::id().x;
    let velocity = particles[i].velocity;
    particles[i].position += velocity * time;
    particles[i].age += time;
}
# fn main() {}
```

A structure needs `#[repr(C)]`, fields whose types kernels know, and no padding. Add explicit fields
where there would be padding. The compiler checks all this. The macro also implements `Pod` and
`Zeroable` of [bytemuck](https://docs.rs/bytemuck).

## Constants and generic kernels

`#[constant]` parameters and generic types make one source serve many uses. Each value and type
gives a kernel that is compiled for it:

```rust
use mibri::prelude::*;

#[kernel]
fn power<T: Integer>(values: &mut [T], #[constant] exponent: u32) {
    let i = Global::id().x;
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

To understand what a constant can do, it helps to know how a kernel is compiled. `#[kernel]` turns
the function into code that *records* what it does. When the kernel is first used on a device, Mibri
runs this code once on the host, compiles the recording for the device, and keeps the result. So
everything that is computed from plain Rust values is already known when the kernel is compiled.
Such values are constants, generic parameters and `Subgroup::size()`.

- An `if` on such a value chooses what goes into the kernel. It costs nothing when the kernel runs.
- `#[unroll]` runs a loop during recording, so that its body appears once for each round. The range
  of the loop must be such a value.
- Arithmetic on such values follows Rust's rules. With `#[constant] n: u32`, `n - 1` panics for zero
  in a debug build.
- Two constants are the same if their `Debug` text is the same. If the `Debug` of your own type
  leaves something out, a kernel for another value may be used.

## Workgroups

Invocations of a workgroup can share memory and wait for each other. The size of the workgroup
belongs to the kernel, and may use the kernel's constants:

```rust
use mibri::prelude::*;

/// Turns around each run of 64 elements.
#[kernel(workgroup = 64)]
fn reverse(values: &mut [u32]) {
    let copies = Group::shared::<u32>(64);
    let (i, local) = (Global::id().x, Local::index());
    copies[local] = values[i];
    Group::barrier();
    values[i] = copies[63 - local];
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let values = device.buffer_from(&(0..128).collect::<Vec<u32>>())?;
device.run(reverse(&values), 128)?;
assert_eq!(values.read()?[..2], [63, 62]);
assert_eq!(values.read()?[64], 127);
# Ok(())
# }
```

- A kernel that uses a barrier, shared memory, subgroup operations or matrix tiles only runs in
  whole workgroups. Ask for a multiple of its size, or for `Dispatch::Groups`. Other kernels run
  with any number of invocations.
- All invocations of a workgroup must reach the same barriers.
- `DeviceInfo` has the largest workgroup and shared memory of a device. 256 invocations and 32 KiB
  are safe on desktop devices.

### Subgroups

A subgroup is the set of invocations that the hardware runs in step. It has 4 to 128 lanes,
depending on the device. Subgroup operations combine the values of the lanes much faster than shared
memory does:

- `Subgroup::add`, `mul`, `min`, `max`, `and`, `or`, `xor`, `any` and `all` give every lane the
  combined value.
- `Subgroup::inclusive_add` and `exclusive_add` give running sums.
- `Subgroup::shuffle` gives the value of another lane. The number of the lane counts modulo the
  size.

All lanes of the subgroup have to reach these operations. Keep them out of branches that lanes take
differently.

If the size of the workgroup is no multiple of the size of the subgroup, the last subgroup has fewer
lanes, and only those count.

## Atomic operations

Elements of buffers and of shared memory have atomic operations:

```rust
use mibri::prelude::*;

#[kernel]
fn histogram(values: &[u8], bins: &mut [u32]) {
    let value = values[Global::id().x] as u32;
    bins[value].atomic_add(1);
}
# fn main() {}
```

| Type | Operations |
|---|---|
| `u32`, `i32` | `atomic_load`, `store`, `exchange`, `compare_exchange`, `add`, `sub`, `min`, `max`, `and`, `or`, `xor` |
| `u64`, `i64` | The same, where `DeviceInfo::atomic64` is true |
| `f32` | `atomic_load`, `store`, `exchange`, `add` |

- Except for `atomic_store`, each gives the value from before.
- They are relaxed: they order nothing but the element itself.
- The buffer has to be a `&mut [T]`, also for `atomic_load`.

## Pointers

`Buffer::pointer` gives a `Pointer<T>`, which fits into buffers and structures. Use it for data that
refers to other data:

```rust
use mibri::prelude::*;
use mibri::Access;

#[kernel]
fn gather(rows: &[Pointer<f32>], out: &mut [f32]) {
    let i = Global::id().x;
    // SAFETY: every row has two elements.
    let row = unsafe { rows[i].view(2) };
    out[i] = row[0] + row[1];
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let first = device.buffer_from(&[1.0f32, 2.0])?;
let second = device.buffer_from(&[3.0f32, 4.0])?;
let rows = device.buffer_from(&[first.pointer(), second.pointer()])?;
let out = device.buffer::<f32>(2)?;

let mut kernel = gather(&rows, &out);
kernel.uses(&first, Access::Read);
kernel.uses(&second, Access::Read);
device.run(kernel, 2)?;
assert_eq!(out.read()?, [3.0, 7.0]);
# Ok(())
# }
```

Mibri cannot see through a pointer, so two things are up to you:

- Call `kernel.uses(&buffer, access)` on the invocation for each buffer that the kernel reaches
  through pointers. Mibri then keeps the buffers alive and waits for them.
- `pointer.view(length)` in the kernel is `unsafe`: there must be that many elements.

Addresses that come from a buffer are always aligned. If you compute one yourself
(`Pointer::from_address`), its numbers have to lie at multiples of their size. Only processors allow
other addresses, and not for atomic operations.

## Limits on nesting

- A `#[function]` can call itself only if `#[constant]` parameters decide when it stops. A recursion
  that the device would have to end panics while the kernel is recorded. So does one of more than
  256 levels.
- Branches and loops can be nested about 200 deep, and about 70 deep with software drivers of
  Vulkan. The arms of a `match` count too, because each lies inside the one before.
- A thread that records a kernel this deep needs 2 MiB of stack in a program without optimization.
  Rust gives that much to the threads it starts.
