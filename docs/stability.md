# Stability

Mibri follows [semantic versioning](https://doc.rust-lang.org/cargo/reference/semver.html). A
program that uses only what is stable compiles with every later version of the same major one, and
means the same there.

## What is stable

The path of a name says whether it is stable:

| Path | |
|---|---|
| `mibri::*` (the names at the top of the crate, and the macros), `mibri::prelude`, `mibri::kernel`, `mibri::render`, `mibri::algorithm` | Stable |
| `mibri::precompile`, `mibri::ir`, `mibri::compile`, `mibri::backend` | May change in a minor version. What is also a name at the top of the crate is stable there |
| `mibri::support`, and the code that macros and build scripts write | Not an interface. Only the macros use it |

The second group is public because it is useful alone: to translate kernels without a device, or to
add a backend of your own. But it shows how Mibri works inside, and new hardware changes that. If
you build on it, name an exact version in `Cargo.toml` (`=` before the number).

A function of the stable part is an exception if its signature names a type of the second or third
group. Examples are `Device::backend`, `Device::from_backend`, `DeviceQueue::object`,
`Invocation::build`, `Precompiler::recorder`, the bridges from `Expr` to the representation
(`Expr::id`, `Expr::unary` and so on), and what `#[derive(KernelType)]` implements
(`KernelType::leaves`, `KernelType::place`). Call such a function yourself only with an exact
version. The same holds for a `Profile` that is written down field by field. Functions whose bounds
name a trait of `mibri::support`, such as `Flow::if_else`, are stable for the values of kernels.

## What a minor version may do

- **Add variants to enumerations.** Those that can grow are `#[non_exhaustive]`: a `match` on them
  needs a `_` arm.
- **Add methods to traits that only Mibri implements**, such as `Number`, `Integer` and `Float`.
  Others cannot implement them.
- **Add fields to structures.** See [below](#making-structures-that-can-grow) how to write code that
  keeps compiling.
- **Need a newer Rust.** `rust-version` in `Cargo.toml` says which.
- **Change what was never promised:** the last bits of `sin`, `exp` and sums of floats, the order of
  invocations, speed, the texts of errors, and which kernels an algorithm is made of.
- **Fix mistakes.** Where Mibri does not do what its documentation says, the documentation counts.
  If safe code can reach memory that it should not, that is fixed in any version, even if a function
  has to go.

## Making structures that can grow

Start from a complete value, and change the fields you need:

| Structure | Start from |
|---|---|
| `DeviceOptions`, `DrawState`, `TextureUsage` | `..DeviceOptions::default()` and so on |
| `Engines` | `..Engines::ALL` or `..Engines::NONE` |
| `SamplerDescriptor` | `..SamplerDescriptor::LINEAR` |
| All others | Their functions: `TextureDescriptor::new`, `TextureRegion::new`, `ColorTarget::new`, `DepthTest::new`, `MatMul::new`, `Reduce::new`, `Scan::inclusive`, `Sort::ascending` |

`DeviceInfo`, `MemoryStatus` and `TileShape` are made by Mibri for you to read. Do not make them
yourself. Structures that kernels share with the host (`DrawArguments`, vectors, matrices) stay as
they are.

## Kernels that were compiled ahead

They belong to one version of Mibri, down to the last number. If a build script uses another version
than the program, its kernels are not found, and no wrong kernel is ever used. Cargo takes the same
version for both by itself.
