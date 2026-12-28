# Kernels

A kernel is a function that a device runs many times at once, each time with
another index. One such run is an *invocation*.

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

Calling `squares(&numbers)` runs nothing. It gives an `Invocation`: the kernel
with its arguments. `Device::run` and `Commands::dispatch` take it together with
the number of invocations: a number, or an array of up to three.

## How a kernel becomes a program

`#[kernel]` turns the function into code that *records* what it does. When a kernel
is first used on a device, Mibri runs the recording once, compiles the result for
the device and keeps it. This has two consequences:

- A kernel's body runs on the host at that time. Whatever it computes from plain
  Rust values (constants, `Subgroup::size()`, generic parameters) is already known
  when the kernel is compiled.
- An `if` on such a value chooses what goes into the kernel, and costs nothing when
  the kernel runs.

## Parameters

| Parameter | Argument | |
|---|---|---|
| `x: &[T]` | `&Buffer<T>` | A buffer the kernel reads |
| `x: &mut [T]` | `&Buffer<T>` | A buffer the kernel reads and writes |
| `x: T` | `T` | A value: a number, a vector, a structure |
| `x: Texture2D`, `Sampler`, ... | `&Texture`, `&Sampler`, ... | See [rendering.md](rendering.md) |
| `#[constant] x: T` | `T` | Part of the kernel: each value gives a kernel compiled for it |

All invocations share the buffers. When several write the same element, or one
writes what another reads, the result is undefined unless they use atomic
operations or a barrier.

Constants and generic parameters make one source serve many uses:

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

Two constants are the same if their `Debug` text is. A type of your own whose `Debug` leaves
something out would get the kernel of another value.

`#[unroll]` runs a loop while the kernel is recorded, so its body appears once for
each round. Its range must be known by then.

## Types

| Type | |
|---|---|
| `u8 u16 u32 u64 i8 i16 i32 i64` | On every device |
| `f32`, `f16` | On every device; `f16` is computed as `f32` where the hardware has none, and keeps those digits until it goes to memory |
| `f64` | Where `DeviceInfo::float64` is true: not on Apple GPUs |
| `bool` | In kernels, not in buffers |
| `Float2..4`, `Int2..4`, `UInt2..4`, `Vector<T, N>` | Vectors without padding: a `Float3` takes 12 bytes |
| `Float4x4` | Four columns of `Float4` |
| `Pointer<T>` | An address in the memory of the device |
| Your structures | With `#[derive(KernelType)]` |

On the host a vector is made with `Float3::new(x, y, z)`, in a kernel with
`float3(x, y, z)`.

Arrays are variables only: `let mut a = [0.0f32; 16];` makes one, and functions take it as
`&mut a`. They are neither parameters of kernels nor fields of structures.

A literal such as `0` or `1.5` takes the type its use asks for. Where nothing tells,
as in `let mut count = 0u32;`, it needs a suffix. For a half say `1.5 as f16`, except after
`let x: f16 =`.

Arithmetic means the same everywhere, and nothing is undefined:

- Integers wrap. Division and remainder by zero give zero.
- Shifts use the distance modulo the width of the type.
- `as` converts as Rust does: floats to integers saturate, and NaN becomes zero.
- `min` and `max` of a NaN and a number give the number, and `clamp` of a NaN the lower limit.
- A product and a sum may be computed with one rounding (fused). Where all devices
  must agree to the last bit, put the computation into `Language::precise(|| ...)`. That holds for sums,
  differences and products. Quotients, roots and functions such as `sin` may still differ.

Arithmetic on constants happens in Rust while the kernel is recorded, by Rust's rules: with
`#[constant] n: u32`, `n - 1` panics for zero in a debug build.

Accuracy of `sin`, `exp` and the like differs between devices, as does whether very
small (subnormal) `f32` count as zero. Beyond some millions, `sin` and `cos` may be wrong
altogether: bring angles into a few turns first. `powf` is precise to some units in the last place for results near
1, and to about 80 of them where the results leave the range of `f32`.

## Variables and control flow

`let` names a value. `let mut` makes a variable. `if`, `match`, `for` over ranges,
`while`, `loop`, `break`, `continue` and `return` work as in Rust, with one difference: in
`for i in 0..4`, where nothing gives a type, `i` is a `u32`, because it mostly is an index.
Write `0..4i32` to go below zero with it. A branch of an `if`, or of a `match` on literals,
can leave where the others give a value of the kernel; with `if let`, or a `match` on a type of
the host, all of them have to give one.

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

Not available, and refused by the compiler with a message: labels on loops,
`let ... else`, `if let` on values of the kernel, `move` closures, copies of whole arrays, and a
`match` that does not end with a `_` arm or tests more than literals (ranges and names cannot be tested). Kernels cannot allocate,
and cannot index a `Vec` or an array of the host: pass a buffer. Two more things differ from Rust: a
variable that a function takes as `x: &mut T` is passed on as `&mut *x`, and the field of a structure of the
host that has the name of a component (`x`, `r`, `xy`) is read with `host!(value.x)` (not in the condition of an `if let`, which is
all of the host), as is anything else of the
host that the macros take for a value of the kernel. A variable that is declared without a value
(`let x: f32;`) is zero until one is assigned.

What else has to be written in another way than in Rust:

| Instead of | Write |
|---|---|
| `x << n` where `x: u64` and `n: u32` | `x << n as u64`: both sides have one type |
| `x * 0.5` where `x: T` | `x * T::from_f64(0.5)` |
| `let (a, b): (f32, f32) = f(x);` | `let (a, b) = f(x);` |
| `let mut t = (1u32, 2u32);`, `(a, b) = (b, a);` | A variable for each |
| `for i in 0..=n` | `for i in 0..n + 1` |
| `values[i as usize]` | `values[i]`: an index is a `u32` |
| `\|a: f32\| a * 2.0` | `\|a\| a * 2.0`: closures have parameters without types |
| `return (a, b);` | Tuples as the last expression only |

Kernels call functions marked `#[function]`, which are written like kernels and can
take and give values:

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

Such a function can call itself only as far as `#[constant]` parameters decide when to stop.
A recursion that the device would have to end panics while the kernel is recorded, as does
one of more than 256 levels. Branches and loops can lie some 200 deep in each other, and 70 with software drivers of
Vulkan. A thread that builds a kernel that deep needs 2 MiB of stack in a program without optimization, which is what Rust gives
to threads that it starts. The arms of a `match` count, too: each lies inside of the one before.

## Indices

| | |
|---|---|
| `Global::id()` | The position among all invocations, with `.x`, `.y` and `.z` |
| `Global::size()` | The number of invocations asked for |
| `Group::id()`, `Group::count()` | The workgroup's position, and the number of workgroups |
| `Local::id()`, `Local::index()` | The position in the workgroup |
| `Subgroup::lane()`, `Subgroup::size()` | The position in the subgroup, and its size |

Reading outside of a buffer gives zero, and writing there does nothing. Shared and
private arrays clamp the index instead. `x.len()` gives the length of a buffer.

These checks cost little where Mibri can tell that an index fits, and something
where it cannot. A part of a kernel that is known to be right can go without:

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

`Device::open_unchecked` does the same for all kernels of a device.

## Workgroups

Invocations of a workgroup can share memory and wait for each other. Its size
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

A kernel whose invocations work together (with a barrier, shared memory or
subgroup operations) only runs in whole workgroups: ask for a multiple of its size,
or for `Dispatch::Groups`. Other kernels run with any number of invocations.

All invocations of a workgroup must reach the same barriers. `DeviceInfo` has the
largest workgroup and shared memory of a device; 256 invocations and 32 KiB are
safe on desktop devices.

### Subgroups

A subgroup is the set of invocations the hardware runs in step: 4 to 128, depending
on the device. `Subgroup::add`, `min`, `max`, `and`, `or`, `xor`, `any`, `all`,
`shuffle` (whose lane counts modulo the size), `inclusive_add` and `exclusive_add` combine the values of its lanes much
faster than shared memory does. If the workgroup is no multiple of the subgroup, its last
subgroup has fewer lanes, and only those count. All lanes of the subgroup have to reach them, so keep
them out of branches that lanes take differently.

## Atomic operations

Elements of buffers and shared memory have `atomic_add`, `atomic_max`,
`atomic_compare_exchange` and so on, for 32-bit integers everywhere and for 64-bit
ones where `DeviceInfo::atomic64` is true. `f32` has `atomic_add`, `atomic_exchange`,
`atomic_load` and `atomic_store`. They are relaxed: they order nothing but the
element itself. The buffer has to be a `&mut [T]`, also to load from it.

```rust
use mibri::prelude::*;

#[kernel]
fn histogram(values: &[u8], bins: &mut [u32]) {
    let value = values[Global::id().x] as u32;
    bins[value].atomic_add(1);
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

A structure needs `#[repr(C)]`, fields that kernels know, and no padding (add
explicit fields instead); the compiler checks this. The macro also implements
`Pod` and `Zeroable` of [bytemuck](https://docs.rs/bytemuck).

## Pointers

`Buffer::pointer` gives a `Pointer<T>`, which fits into buffers and structures, for
data that refers to other data. Two things are up to you, because Mibri cannot see
through a pointer:

- `kernel.uses(&buffer, access)` on the invocation tells which buffers the kernel
  reaches through pointers, so that they stay alive and are waited for.
- `pointer.view(length)` in the kernel is `unsafe`: there must be so many elements. On GPUs their numbers have to lie at multiples of
  their size, which those of a buffer do. An address that you count out yourself (`Pointer::from_address`) may be any other on processors
  only, and not for atomic operations.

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
