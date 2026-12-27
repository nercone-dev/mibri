# Algorithms

`mibri::algorithm` has building blocks for kernels of your own. Each is recorded into
a list of commands like a dispatch.

```rust
use mibri::algorithm::{MatMul, Operation, Reduce, Scan, Sort};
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

| | |
|---|---|
| `Reduce::new(operation)` | One value from all elements: `Sum`, `Product`, `Min` or `Max` |
| `Scan::inclusive(operation)`, `exclusive` | For each element, the value of all up to it, with or without itself. Input and output may be the same buffer, but not overlap otherwise |
| `Sort::ascending()`, `descending` | Sorts numbers of any type in place, and keeps the order of equal ones. `record_pairs` moves values along with their keys. Floats are ordered as by `total_cmp` |
| `MatMul::new(rows, inner, columns)` | The product of two matrices stored row after row. `transposed` says which factors are stored column after column, `strides` leaves gaps between rows, `accumulate` adds to the result |

If one of them fails while it is recorded, nothing of it stays in the list.

Reductions, scans and sorts take up to 2^31 elements. On GPUs they need workgroups of 256 invocations
(`DeviceInfo::max_workgroup_invocations`), which all but a few small ones allow.

Layers of neural networks often store the weights of each output in a row, which is a transposed
second factor: `MatMul::new(tokens, inputs, outputs).transposed(false, true)`. Products with a single
row or column have kernels of their own, and are limited by the speed of the memory.

Sums of floats depend on the order of the additions, which differs between devices.
The product of matrices uses the device's matrix units for `f16`, and for `f32` where
they have it. Sums of `f16` products are held as `f32`, except on Vulkan devices whose units
only add up 16-bit numbers: there long sums stop growing at some thousands, and end at 65504. Give
such devices `f32`, or divide the inner dimension with `accumulate`.
