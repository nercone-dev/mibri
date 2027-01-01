# Algorithms

`mibri::algorithm` has what many programs need, written as kernels. All of it runs on every device
and, with one exception below, gives the same results there, to the last bit: floats are added in an order that belongs to the
algorithm, not to the device. The API reference says for each which order that is.

| | |
|---|---|
| `Reduce::sum`, `min`, `max` | One number from many |
| `Scan::inclusive`, `exclusive` | Running sums |
| `Sort::sort`, `sort_by_key` | Sorting, stable, with a value for each key if you like |
| `Permute::gather`, `scatter` | Moving elements to where indices say |
| `Histogram::count` | How often each number occurs |
| `Matrix::product` | The product of two matrices, with the same bits everywhere |
| `Matrix::product_in_any_order` | The same as fast as the device can, for `f32` |
| `Buffer::fill`, `copy_from` | One value everywhere, and copies on the device |

```rust
use mibri::Device;
use mibri::algorithm::{Order, Reduce, Scan, Sort};

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let scores = device.buffer_from(&[3.5f32, 1.0, 4.0, 1.5])?;
let players = device.buffer_from(&[0u32, 1, 2, 3])?;

assert_eq!(Reduce::sum(&scores)?, 10.0);

let sums = device.buffer::<f32>(4)?;
Scan::inclusive(&scores, &sums)?;
assert_eq!(sums.read()?, [3.5, 4.5, 8.5, 10.0]);

Sort::sort_by_key(&scores, &players, Order::Descending)?;
assert_eq!(players.read()?, [2, 0, 3, 1]);
# Ok(())
# }
```

`Matrix::product_in_any_order` is the one exception to the same results everywhere: it uses the matrix
units of Apple's processors and GPUs and the wide instructions of others, which round in their own
way. It takes a tenth to two thirds of the time.

They work on slices as on whole buffers. What an algorithm writes must share no elements with what
it reads; otherwise it returns an error.

## Reducing what is computed

`Reduce` and `Histogram` take a `Sequence`: a number for each index. A buffer is one, and
`Products(a, b)` is another, so that `Reduce::sum(&Products(a, b))` is a dot product that stores no
products. Your own is a type that names its buffers (`Resource`) and says how a number is computed
from them:

```rust
use mibri::algorithm::{Reduce, Sequence};
use mibri::prelude::*;
use mibri::Resource;

/// The squares of the differences of two buffers.
struct Differences(Buffer<f32>, Buffer<f32>);

impl Resource for Differences {
    type Read = (View<f32>, View<f32>);
    type Write = Self::Read;

    fn pass(&self, invocation: Invocation, _: bool) -> Invocation {
        invocation.read(&self.0).read(&self.1)
    }

    fn read() -> Self::Read {
        (View::parameter(), View::parameter())
    }

    fn write() -> Self::Read {
        Self::read()
    }
}

impl Sequence for Differences {
    type Item = f32;

    fn device(&self) -> &Device {
        self.0.device()
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn get((a, b): &Self::Read, index: Expr<u32>) -> Expr<f32> {
        let difference = a.get(index) - b.get(index);
        difference * difference
    }
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let (a, b) = (device.buffer_from(&[1.0f32, 5.0])?, device.buffer_from(&[4.0f32, 1.0])?);
assert_eq!(Reduce::sum(&Differences(a, b))?, 25.0);
# Ok(())
# }
```

## Kernels that are compiled ahead

The kernels of an algorithm depend on types and orders, not on sizes. In a [build
script](precompiling.md), call each algorithm once with the types that your program uses.
