# Compiling kernels with the program

A build script can compile the kernels together with your program. This is recommended for all
programs, and matters most for CPUs and for HIP.

| Device | What becomes part of the program | What you gain |
|---|---|---|
| CPU | Machine code. Mibri writes the kernels as Rust, and the compiler of your program does the rest | Code that is up to twice as fast as that of the JIT, and nothing left to compile |
| Apple's GPUs | A Metal library, if Xcode's Metal Toolchain is installed where the program is built. Otherwise the source | Kernels start sooner |
| Vulkan | SPIR-V | Kernels start sooner |
| NVIDIA (CUDA) | PTX | Kernels start sooner |
| AMD (HIP) | Machine code for one architecture, if ROCm is installed where the program is built. No GPU is needed | Kernels start sooner, which saves a good part of a second for each |

GPUs run the kernels just as fast without this.

Without a build script, kernels are compiled [when they are first
used](devices.md#engines-how-kernels-run). A GPU's driver takes between a tenth of a millisecond and
a second for each. On the CPU, Cranelift compiles them. Where it cannot, kernels are interpreted,
which takes [many times as long](platforms.md#the-three-engines-of-the-cpu-backend) for most of
them. This happens if the system lets no program make code, if Cranelift does not know the
processor, or if the feature `jit` is off.

## How to do it

**1. Make Mibri a dependency of the build script too.** It needs no backend there:

```bash
cargo add mibri
cargo add --build mibri --no-default-features
```

**2. Rehearse the program in the build script.** The script goes through the work of the program
once, on a device that does nothing. Every kernel that this device is asked for becomes a part of
the program. The script needs the source of the kernels, as a module of its own or in a crate that
both depend on.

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

**3. Give the kernels to the device:**

```rust,ignore
use mibri::{Device, DeviceOptions};

mibri::precompiled!(static KERNELS);

let device = Device::with_options(DeviceOptions { precompiled: vec![&KERNELS], ..DeviceOptions::default() })?;
```

**4. In a debug build, optimize the kernels anyway.** Without optimization they are slower than
interpreted ones. See [below](#optimization).

[examples/benchmark](../examples/benchmark) is a whole program that does this.

If your build script tells Cargo what to watch (`cargo::rerun-if-changed`), name every file with
kernels. The script does not run again by itself when ROCm or Xcode are updated.

## What to rehearse

Only kernels that the build script comes across are compiled. Each of these makes another kernel:

- other types,
- another value of a `#[constant]`,
- another size of the workgroup,
- for draws without rendering hardware: another blend mode, format, number of samples, or pair of
  shaders.

Algorithms choose among kernels by size, so rehearse them with the sizes that you will use. Buffers
cost little there, because no kernel runs. It makes no difference whether you rehearse a dispatch
with a fixed size or with `Dispatch::Indirect`.

Do not let results decide what the rehearsal does next. Reading a buffer gives what the host wrote
or copied there last, and zero elsewhere, whatever kernels should have written. Textures give zeros.

## Finding what is missing

Allow the device only kernels that were compiled ahead. It then refuses all others with an error
that names them:

```rust,ignore
let engines = Engines::only(Engine::Precompiled);
let options = DeviceOptions { precompiled: vec![&KERNELS], engines, ..DeviceOptions::default() };
```

Otherwise a missing kernel goes to the next engine, as if there was no build script.

A kernel is found by a hash of everything it is made of. If you change a kernel and it is not
compiled again, the old code is not used by mistake.

A program that has all of its kernels can leave Cranelift out: use `default-features = false`, and
name the features that it needs without `jit`.

## For which devices

`Precompiler::processors` gives the processors that the program is built for. On x86-64 there are
two, those with AVX2 and all others. Every other architecture has one.

For GPUs, say which ones you expect, and call `Precompiler::record` with each profile:

| Profile | |
|---|---|
| `Profile::metal(matrix_units)` | `true` for GPUs from the M5 on, in programs for macOS 26.2 or newer. `false` for all others |
| `Profile::cuda(capability)` | The compute capability, such as 75 for 7.5. There is separate code for 7.0, 7.2, 7.5 and 8.0. All later GPUs use the code for 8.0 |
| `Profile::hip(architecture)` | Such as `"gfx1200"`. Code for one architecture runs on no other. The build dependency needs `features = ["hip"]`, and the program has to be built on Linux or Windows |
| `Device::profile` | The profile of a device that you have. Print it, and write it down in the build script. This is the only way for Vulkan, whose drivers differ too much |

Where the compiler for a GPU is not installed, the build script warns, and the device compiles these
kernels itself. If a Vulkan device has other abilities than the profile says, its kernels are
translated when they are used.

## Optimization

Kernels for processors are compiled as a part of your crate. Without optimization, large ones also
need megabytes of stack. So put the kernels into a crate of their own, and always optimize it:

```toml
# In the Cargo.toml of the workspace
[profile.dev.package.my-kernels]
opt-level = 3
debug = false
```

- `debug = false` matters: with debug information, a kernel of some thousand operations takes many
  times as long to compile.
- Do not use `opt-level = 1`. The compiler of Rust 1.101 was seen to crash there, for one of 700
  random kernels.

Several threads compile hundreds of kernels faster. `codegen-units` says how many there are, and
programs often set it to 1 for a release. Kernels lose nothing by a higher number, because each is a
function of its own:

```toml
[profile.release.package.my-kernels]
codegen-units = 16
```

## Details

- Loops are written several times, with and without checks for the ends of buffers. Expect twice the
  source of the kernels, and executables that are some percent larger.
- The code of the kernels is `unsafe` inside. A crate with `#![forbid(unsafe_code)]` cannot hold it,
  which is another reason for a crate of its own.
- `precompiled!(static KERNELS)` also makes a private module with the name `KERNELS`. Put a `#[cfg]`
  in front of the whole macro.
- The macro allows some lints for that module. A crate with `#![forbid(...)]` of one of them refuses
  it, and has to write the module itself:

  ```rust,ignore
  #[allow(warnings)]
  mod kernels {
      include!(concat!(env!("OUT_DIR"), "/mibri/kernels.rs"));
  }
  static KERNELS: mibri::Precompiled = kernels::PRECOMPILED;
  ```

- Attributes and a visibility can be written inside the macro: `precompiled!(pub static KERNELS)`.
- The program and its build script need [the same version of
  Mibri](stability.md#kernels-that-were-compiled-ahead).
