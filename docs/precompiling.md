# Compiling kernels with the program

A build script can compile the kernels together with your program. This is recommended for every
program: on the CPU the kernels become machine code of the same quality as the rest of the
program, and nothing is left to do when the program starts.

Without a build script, kernels are compiled when they are first used, or interpreted where a
system lets no program make code ([engines](devices.md#engines-how-kernels-run)).

## How to do it

**1. Make Mibri a dependency of the build script too:**

```bash
cargo add mibri
```

```bash
cargo add --build mibri --no-default-features
```

**2. Rehearse the program in the build script.** The script goes through the work of the program
once, on a device that computes nothing. Every kernel that this device is asked for becomes a part
of the program. The script needs the source of the kernels, as a module of its own or in a crate
that both depend on.

```rust,no_run
// build.rs
# /*
#[path = "src/kernels.rs"]
mod kernels;
# */
# mod kernels {
#     use mibri::prelude::*;
#     #[kernel]
#     pub fn double(values: &mut [f32]) {
#         let i = Grid::id().x;
#         values[i] = values[i] * 2.0;
#     }
# }

use mibri::{Device, Precompiler, Profile, Result};

/// Whatever the program does with a device.
fn rehearse(device: &Device) -> Result<()> {
    let values = device.buffer::<f32>(16)?;
    device.run(kernels::double(&values), 16)
}

fn main() -> Result<()> {
    let mut precompiler = Precompiler::for_build_script()?;
    precompiler.record(&Profile::processor(), rehearse)?;
    precompiler.finish()
}
```

**3. Give the kernels to the device:**

```rust,ignore
use mibri::{Device, DeviceOptions};

mibri::precompiled!(static KERNELS);

let device = Device::with_options(DeviceOptions { precompiled: vec![&KERNELS], ..DeviceOptions::default() })?;
```

[examples/benchmark](../examples/benchmark) is a whole program that does this.

## What to rehearse

Only kernels that the build script comes across are compiled. Each of these makes another kernel:
other types, and another value of a `#[constant]`. The sizes of buffers and grids do not matter.

Do not let results decide what the rehearsal does next: reading a buffer gives what the host wrote
there last, and zero elsewhere, whatever kernels should have written.

A kernel is found by a fingerprint of everything it is made of. If you change a kernel and the
build script does not run again, the old code is never used by mistake: the kernel is compiled
when it is first used, as if there was no build script. To find such kernels, allow the device
nothing else, and they become errors:

```rust,ignore
let engines = Engines::only(Engine::Precompiled);
let options = DeviceOptions { precompiled: vec![&KERNELS], engines, ..DeviceOptions::default() };
```

If your build script tells Cargo what to watch (`cargo::rerun-if-changed`), name every file with
kernels.

## Kernels for GPUs

A profile says which device the program expects. Call `record` once for each that the program may
run on:

| Profile | What becomes part of the program |
|---|---|
| `Profile::processor()` | Machine code, made by the compiler of your program |
| `Profile::metal()` | Source for Metal |
| `Profile::vulkan(float64, atomic64)` | SPIR-V |
| `Profile::cuda()` | PTX |
| `Profile::webgpu()` | WGSL |
| `Profile::hip("gfx1201")` | Machine code for this architecture of AMD's GPUs, if the machine that builds has ROCm, and source for all others |

`Profile::of(&device)` gives the profile of a device that is there (but for HIP, name the architecture).

- The machine that builds needs no GPU. The drivers still compile what is no machine code when the
  program first uses it, which takes them a few milliseconds.
- **HIP is the exception**: it takes a fifth of a second for each kernel, every time the program
  runs. Name the architectures that you expect (`rocminfo` shows that of a GPU).
- The build script needs the features of the backends that it writes for, also where it runs on
  another system than the program: with `--no-default-features`, add `--features hip` and so on.
- `Profile::vulkan(true, true)` lets kernels use `f64` and atomic operations of 64 bits. A device
  that lacks one of them still runs all kernels that do without. With `false`, a kernel that needs
  them is an error of the build script, and not of the program on such a device.

## Optimization

Kernels for processors are compiled as a part of your crate, with its options. In a debug build
they are as slow as the rest of it. To optimize them anyway, put the `precompiled!` line into a
crate of its own and give that crate `opt-level = 3`:

```toml
[profile.dev.package.my-kernels]
opt-level = 3
```

On x86 (with 64 and 32 bits), each kernel is compiled twice: for every processor, and for those with AVX2. The
program chooses when it runs.

## Details

- `precompiled!(static KERNELS)` also makes a private module with the name `KERNELS`. Attributes
  and a visibility can be written inside: `precompiled!(pub static KERNELS)`.
- The code of the kernels is `unsafe` inside, so a crate with `#![forbid(unsafe_code)]` cannot hold
  it.
- The program and its build script need the same version of Mibri: the version is a part of the
  fingerprint.
