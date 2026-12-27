# Stability

Mibri follows [semantic versioning](https://doc.rust-lang.org/cargo/reference/semver.html). A program that uses only
what is stable compiles with every later version of the same major one, and means the same there.

| Part | |
|---|---|
| The macros, the kernel language (`mibri::kernel`), `mibri::prelude`, `mibri::algorithm`, `mibri::render` and all names at the top of the crate | Stable |
| `mibri::engine` and `mibri::precompile`: what is also a name at the top of the crate | Stable |
| In `mibri::kernel` what is only there for the macros: `Flow::{function, procedure, uninitialized, enter, if_else_leaving}`, `Language::{integer, float, decimal}`, the traits `Merge`, `Staged`, `Condition`, `Comparable`, `Cast`, `VertexOutput` and `Colors`, and `BaseOf`, `PlaceBase` and `Leaf` | May change in a minor version |
| All else of `mibri::engine` and `mibri::precompile`, and `mibri::ir`, `mibri::compile` and `mibri::backend` | May change in a minor version |
| In `mibri::render` what backends get: `RenderPass`, `ColorAttachment`, `Draw`, `Vertices` and `PipelineState` | May change in a minor version |
| What the macros and build scripts write | No interface at all |

The lower part is public because it is useful alone: to translate kernels without a device, or to bring a backend of
your own. But it is how Mibri works inside, and a new kind of hardware changes that. Name an exact version
(`mibri = "=1.0.0"`) if you build on it. The same holds for functions of the stable part that take or give one of
these types, as `Device::backend` and `Device::from_backend`, and for a `Profile` that is written down field by field.

## What a minor version may do

- **Add variants to enumerations.** Those that can grow are `#[non_exhaustive]`: a `match` on them needs a `_` arm.
- **Add methods to traits that only Mibri implements**, such as `Number`, `Integer`, `Float`, `Merge` and `Condition`. Others cannot implement them.
- **Add fields to structures.** Begin with something whole, and nothing breaks: `..DeviceOptions::default()`,
  `..DrawState::default()`, `..Engines::ALL` or `..Engines::NONE`, or the functions `TextureDescriptor::new`, `TextureRegion::new`,
  `ColorTarget::new` and `DepthTest::new`, `MatMul::new`, `Reduce::new`, `Scan::inclusive` and
  `Sort::ascending`, `..TextureUsage::default()`, and the constant `SamplerDescriptor::LINEAR`. What Mibri tells you (`DeviceInfo`, `MemoryStatus`) is
  there to be read, not to be made. Structures that kernels share with the host (`DrawArguments`, vectors, matrices) stay as they are.
- **Ask for a newer Rust.** `rust-version` in `Cargo.toml` says which.
- **Change what was never promised**: the last bits of `sin`, `exp` and sums of floats, the order of invocations, speed, the
  texts of errors, and which kernels an algorithm is made of.
- **Fix mistakes.** Where Mibri does not do what its documentation says, the documentation counts. A hole that lets safe
  code reach memory that it should not is closed in any version, also if that takes a function away.

## Kernels that were compiled ahead

They belong to one version of Mibri, down to the last number. A build script that uses another version than the program
gives kernels that are not found, and never wrong ones. Cargo takes the same version for both by itself.
