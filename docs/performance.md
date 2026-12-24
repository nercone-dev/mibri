# Performance

Mibri compiles each kernel for the device, so the same source is a good start on all
of them. What decides is mostly how a kernel uses memory.

## Rules that hold everywhere

- **Submit work together.** Record several dispatches into one `Commands`. Starting
  work and waiting for it costs from some microseconds to a fraction of a millisecond.
- **Leave data on the device.** Reading results after every step makes both sides
  wait. `fence.is_done()` asks without waiting.
- **Make things known early.** `#[constant]` parameters, generic types and `#[unroll]`
  let the compiler remove work. But each new value compiles another kernel, so use them
  for what has few values.
- **Prefer subgroups to shared memory, and both to atomic operations** on buffers.
- **Pick the narrowest type that suffices.** `f16`, `u8` and `u16` in buffers save
  memory traffic even where the arithmetic uses 32 bits.
- **Give indices a chance.** Checks are left out where Mibri sees that an index fits.
  In tight inner loops over memory, `Language::unchecked` can help; measure first.
- **Use the algorithms.** `MatMul` uses the matrix units of the device. `Tile` gives
  kernels of your own the same units.

## Adapting to the device

A kernel can ask about its target while it is recorded, and choose without cost:

```rust
use mibri::prelude::*;

#[kernel(workgroup = 128)]
fn sums(values: &[f32], out: &mut [f32]) {
    let value = values[Global::id().x];
    let sum = Subgroup::add(value);
    if Subgroup::size() == 128 {
        out[Group::id().x] = sum;
    } else {
        let parts = Group::shared::<f32>(128);
        parts[Subgroup::id()] = sum;
        Group::barrier();
        if Local::index() == 0 {
            let mut total = 0.0f32;
            for i in 0..Subgroup::count() {
                total += parts[i];
            }
            out[Group::id().x] = total;
        }
    }
}

# fn main() -> mibri::Result<()> {
let device = Device::new()?;
let values = device.buffer_from(&[0.5f32; 256])?;
let out = device.buffer::<f32>(2)?;
device.run(sums(&values, &out), 256)?;
assert_eq!(out.read()?, [64.0, 64.0]);
# Ok(())
# }
```

Subgroups have 32 lanes on NVIDIA, Apple and most AMD GPUs, 8 to 32 on Intel, and by
default 8 on the CPU (`DeviceOptions::cpu_subgroup_size`).

## The CPU backend

Lanes of a subgroup become lanes of the processor's vectors, and workgroups are spread
over threads. Memory that is read in order of `Global::id().x` is much faster than
memory that each lane reads from another place.

## Rendering

Metal and Vulkan draw with the rendering hardware. On CPU, CUDA and HIP a rasterizer
written as kernels does the work. It is made for correct pictures on every device and
is well suited to offline pictures and tests; for a game choose Metal or Vulkan. A draw
with many triangles needs memory for them, and takes several steps when
`DeviceOptions::raster_memory` is not enough.

## Measuring

```bash
cargo run --release --example benchmark
```

measures all devices of a machine. Always measure with `--release`: the CPU
backend's compiler and the recording of kernels are part of your program.
