# Compiling kernels with the program

Without preparation, kernels are compiled when they are first used ([devices.md](devices.md#how-kernels-run)). The
driver of a GPU takes between a tenth of a millisecond and a second for each. For the CPU backend Cranelift does it,
whose code is slower than that of Rust's compiler. Where it cannot, because the system lets no program make code, it does
not know the processor, or the feature `jit` is off, kernels are interpreted. That takes many times as
long for most of them ([platforms.md](platforms.md#the-three-engines-of-the-cpu-backend)).

A build script changes that. It goes through the work of the program once, on a device that does nothing,
and every kernel that this device is asked for becomes a part of the program:

| Device | What is in the program |
|---|---|
| Processor | Machine code. Mibri writes the kernels as Rust, and the compiler of your program does the rest |
| Apple's GPUs | A Metal library, if Xcode's Metal Toolchain is installed where the program is built, and source otherwise |
| Vulkan | SPIR-V |
| NVIDIA (CUDA) | PTX |
| AMD (HIP) | Machine code for an architecture, if ROCm is installed where the program is built (no GPU is needed) |

## How to

Mibri has to be a dependency of the build script, too, where it needs no backend:

```toml
[dependencies]
mibri = "1.0.1"

[build-dependencies]
mibri = { version = "1.0.1", default-features = false }
```

The build script needs the source of the kernels: as a module of its own, or in a crate that both depend on.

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
#         let i = Global::id().x;
#         values[i] = values[i] * 2.0;
#     }
# }

use mibri::algorithm::Sort;
use mibri::{Device, Precompiler, Result};

/// Whatever the program does with a device.
fn rehearse(device: &Device) -> Result<()> {
    let values = device.buffer::<f32>(1000)?;
    device.run(kernels::double(&values), 1000)?;
    let mut commands = device.commands();
    Sort::ascending().record(&mut commands, &values)?;
    commands.submit()?;
    Ok(())
}

fn main() -> Result<()> {
    let mut precompiler = Precompiler::for_build_script()?;
    for profile in precompiler.processors()? {
        precompiler.record(profile, rehearse)?;
    }
    precompiler.finish()
}
```

The program takes the kernels from there:

```rust,ignore
use mibri::{Device, DeviceOptions};

mibri::precompiled!(static KERNELS);

let device = Device::with_options(DeviceOptions { precompiled: vec![&KERNELS], ..DeviceOptions::default() })?;
```

`precompiled!()` with nothing in the parentheses gives a value instead, for places where no `static` fits.

[examples/benchmark](../examples/benchmark) is a whole program that does this.

## What to rehearse

Only kernels that the build script comes across are compiled. A kernel is another one for other types, other
values of a `#[constant]`, another workgroup size, and for draws without rendering hardware also for another
blend mode, format, number of samples and pair of shaders. Algorithms choose among kernels by sizes, too: rehearse with
the sizes that you will use. Buffers cost little there, because no kernel runs. What a buffer gives back is what the
host wrote or copied there last, and zero elsewhere, whatever kernels should have written: do not decide by results what is done next.
Textures give zeros. How a dispatch says its size makes no difference: a kernel with a small workgroup, which GPUs run in another
way if the size comes from memory, is compiled for both.

To find what is missing, set `DeviceOptions::engines` to `Engines::only(Engine::Precompiled)`: then a device refuses all
other kernels, and the error names them. Otherwise they go to the next engine, as if there was no build script.
A kernel is found by a hash of all that it is made of. If you change one and it is not compiled
anew, the old code is not used by mistake.

## For which devices

`Precompiler::processors` gives the processors that the program is built for: on x86-64 those with AVX2 and all
others, and one for every other architecture. For GPUs say which ones you expect:

| | |
|---|---|
| `Profile::metal(matrix_units)` | `true` for the GPUs from the M5 on in programs for macOS 26.2 or newer, `false` for all others |
| `Profile::cuda(capability)` | 70, 72, 75 or 80 for 7.0 to 8.0. All later ones use the code for 80 |
| `Profile::hip(architecture)` | Such as `"gfx1200"`: code for one runs on no other. The build dependency needs `features = ["hip"]` for this |
| `Device::profile` | That of a device you have. Print it, to write it down for the build script. The only way for Vulkan, whose drivers differ too much |

Where the compiler for a GPU is not installed, the build script warns, and the device compiles these kernels itself.

GPUs run kernels as fast without this. They only start sooner, which matters most for HIP. A kernel for a
Vulkan device with other abilities than the profile says is translated when it is used.

A program that has all of its kernels can leave Cranelift out, with `default-features = false` and the features it needs
without `jit`.

## Optimization

Loops are written several times: with questions at the ends of buffers and without in between. Expect twice the source of the
kernels, and executables that are some percent larger.


Kernels for processors are compiled as a part of your crate. Without optimization they are slower than
interpreted ones, and large ones need megabytes of stack. Put them into a crate of their own, which is optimized always:

```toml
# In the Cargo.toml of the workspace
[profile.dev.package.my-kernels]
opt-level = 3
debug = false
```

Without the second line a kernel of some thousand operations takes many times as long to compile.

(Not `opt-level = 1`: the compiler of Rust 1.101 was seen to crash there, for one of 700 random kernels.)

Hundreds of kernels are compiled faster by several threads. `codegen-units` says how many, which programs often
set to 1 for a release. Kernels lose nothing by it, as each is a function of its own:

```toml
[profile.release.package.my-kernels]
codegen-units = 16
```

It takes `precompiled!(static KERNELS)` for that. Rust makes one unit of all that lies inside of a value, as of `precompiled!()`.

The code of the kernels is `unsafe` inside. A crate with `#![forbid(unsafe_code)]` cannot hold it, which is another
reason for a crate of its own.

If your build script tells Cargo what to watch (`cargo::rerun-if-changed`), name every file with kernels. It does
not run again by itself when ROCm or Xcode are updated.
