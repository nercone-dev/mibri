# Algorithms

`mibri::algorithm` has building blocks to use beside your own kernels. Each is recorded into a list
of [commands](commands.md) like a dispatch.

| | |
|---|---|
| [`Reduce`](#reductions-running-sums-and-sorting) | One value from all elements |
| [`Scan`](#reductions-running-sums-and-sorting) | Running sums |
| [`Sort`](#reductions-running-sums-and-sorting) | Sorts numbers, and values along with them |
| [`MatMul`](#matrix-products) | The product of two matrices |
| [`Luma`, `over_opaque`](#images) | Brightness of pixels, and alpha compositing |
| [`RunLength`](#runs-of-equal-bytes) | Compresses runs of equal bytes |

If one of them fails while it is recorded, nothing of it stays in the list.

## Reductions, running sums and sorting

```rust
use mibri::algorithm::{Operation, Reduce, Scan, Sort};
use mibri::prelude::*;

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let numbers = device.buffer_from(&[3u32, 1, 2])?;
let total = device.buffer::<u32>(1)?;
let starts = device.buffer::<u32>(3)?;

let mut commands = device.commands();
Reduce::new(Operation::Sum).record(&mut commands, &numbers, &total)?;
Scan::exclusive(Operation::Sum).record(&mut commands, &numbers, &starts)?;
Sort::descending().record(&mut commands, &numbers)?;
commands.submit()?;

assert_eq!(total.read()?, [6]);
assert_eq!(starts.read()?, [0, 3, 4]);
assert_eq!(numbers.read()?, [3, 2, 1]);
# Ok(())
# }
```

| | |
|---|---|
| `Reduce::new(operation)` | One value from all elements. The operation is `Sum`, `Product`, `Min` or `Max` |
| `Scan::inclusive(operation)`, `exclusive` | For each element, the value of all up to it, with or without itself. The output may be the same buffer as the input, but must not overlap it otherwise |
| `Sort::ascending()`, `descending` | Sorts numbers of any type in place, and keeps the order of equal ones. `record_pairs` moves values along with their keys. Floats are ordered as by `total_cmp` |

Limits:

- They take up to 2^31 elements.
- On GPUs they need workgroups of 256 invocations (`DeviceInfo::max_workgroup_invocations`), which
  all but a few small GPUs allow.
- Sums and products of floats depend on the order of the operations, which differs between devices.

## Matrix products

```rust
use mibri::algorithm::MatMul;
use mibri::prelude::*;

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let a = device.buffer_from(&[1.0f32, 2.0, 3.0, 4.0])?;
let b = device.buffer_from(&[5.0f32, 6.0, 7.0, 8.0])?;
let c = device.buffer::<f32>(4)?;

let mut commands = device.commands();
MatMul::new(2, 2, 2).record(&mut commands, &a, &b, &c)?;
commands.submit()?;
assert_eq!(c.read()?, [19.0, 22.0, 43.0, 50.0]);
# Ok(())
# }
```

`MatMul::new(rows, inner, columns)` multiplies two matrices that are stored row after row. These
functions change that:

| | |
|---|---|
| `transposed(a, b)` | Says which factors are stored column after column |
| `strides(a, b, c)` | Leaves gaps between rows. Set it after `transposed` |
| `accumulate()` | Adds the product to the result instead of replacing it |

Layers of neural networks often store the weights of each output in a row, which is a transposed
second factor: `MatMul::new(tokens, inputs, outputs).transposed(false, true)`.

`MatMul` uses the device's [matrix units](performance.md#matrix-units) for `f16`, and for `f32`
where they have it. Products with a single row or column have kernels of their own, and are limited
by the speed of the memory.

**Precision of `f16`:** sums of `f16` products are held as `f32`. The exception are Vulkan devices
whose units only add up 16-bit numbers: there, long sums stop growing at some thousands, and end at
65504. Give such devices `f32`, or divide the inner dimension with `accumulate`.

## Images

`Luma::new(width, height, order)` writes one byte of brightness per pixel. It takes interleaved RGB,
BGR, RGBA or BGRA bytes. `over_opaque` is a function for your own kernels that blends a pixel over
an opaque background:

```rust
use mibri::algorithm::{Luma, PixelOrder, over_opaque};
use mibri::prelude::*;

#[kernel]
fn composite(layer: &[u32], image: &mut [u32]) {
    let i = Global::id().x;
    image[i] = over_opaque(layer[i], image[i]);
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let bgra = device.buffer_from(&[0u8, 0, 255, 255, 0, 0, 0, 0])?;
let gray = device.buffer::<u8>(2)?;
let mut commands = device.commands();
Luma::new(2, 1, PixelOrder::BGRA).over_white().record(&mut commands, &bgra, &gray)?;
commands.submit()?;
assert_eq!(gray.read()?, [76, 255]);
# Ok(())
# }
```

`Luma`:

- The result is full-range: the weighted sum of red, green and blue (0.299, 0.587, 0.114), rounded
  to the nearest integer. The bytes are used as stored, without a change of colour space.
- Alpha is ignored. With `over_white()`, pixels with straight alpha are first blended over white,
  and each channel is rounded separately.
- If the rows have padding, give both row strides **in bytes** with `strides`. The padding of the
  output is left alone.
- The input and output must not overlap.

`over_opaque`:

- It takes two `u32` pixels with the same order of channels, and alpha in the top byte. On a
  little-endian device these are the words of an aligned RGBA or BGRA image.
- The front pixel has straight alpha. The alpha of the background is ignored.

## Runs of equal bytes

`RunLength` stores each run of equal bytes as a `u32` start and a `u8` value. This is useful for
masks, and for differences between similar frames.

```rust
use mibri::algorithm::RunLength;
use mibri::prelude::*;

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let data = [0u8, 0, 0, 7, 7, 0];
let input = device.buffer_from(&data)?;
let starts = device.buffer::<u32>(data.len())?;
let values = device.buffer::<u8>(data.len())?;
let count = device.buffer::<u32>(1)?;
let mut commands = device.commands();
RunLength::encode(&mut commands, &input, &starts, &values, &count)?;
commands.submit()?;
let n = count.read()?[0] as usize;
assert_eq!(starts.slice(..n).read()?, [0, 3, 5]);

let out = device.buffer::<u8>(data.len())?;
let mut commands = device.commands();
RunLength::decode(&mut commands, &starts.slice(..n), &values.slice(..n), &out)?;
commands.submit()?;
assert_eq!(out.read()?, data);
# Ok(())
# }
```

**Encoding.** If every byte changes, the result is five times as large as the input. The buffers for
starts and values may be shorter than the input. The encoder still reports the full count, so check
the count before you slice. If it is larger than the buffers, keep the original instead.

**Decoding.** The decoder needs slices of exactly the number of runs, and an output of the original
length. The starts must begin at zero and increase strictly. The decoder does not check this. Wrong
starts give wrong bytes, though nothing outside of the output is written. So validate data from
outside the program first.

The buffers must not overlap, and the original may have up to 2^31 bytes.
