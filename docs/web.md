# Programs in a browser

A program for WebAssembly runs its kernels on the GPU through WebGPU, and on the processor as
everywhere else. The kernels, and what they compute, stay the same.

## What a page needs

The backend is the feature `webgpu`. It is not on by default: a program that has it only starts
together with the module `mibri.js`, which takes its calls to the browser.

```toml
[dependencies]
mibri = { version = "2", default-features = false, features = ["webgpu"] }
```

`mibri.js` lies in the source of Mibri (`src/backend/webgpu/mibri.js`) and belongs to its version. A
build script can write it to where the page takes it from, if it has the feature, too:

```rust,no_run
# #[cfg(feature = "webgpu")]
std::fs::write("web/mibri.js", mibri::backend::webgpu::Script::SOURCE).expect("the script is written");
```

The page hands the module to the program, and the exports of the program to the module:

```html
<script type="module">
    import * as mibri from "./mibri.js";

    const { instance } = await WebAssembly.instantiateStreaming(fetch("program.wasm"), { mibri });
    mibri.attach(instance.exports);
    await mibri.run(instance.exports.main);
</script>
```

With `wasm-bindgen` the page tells where the module lies, and the rest is the same:

```html
<script type="importmap">{ "imports": { "mibri": "./mibri.js" } }</script>
<script type="module">
    import init, { work } from "./program.js";
    import * as mibri from "mibri";

    mibri.attach(await init());
    await work();
</script>
```

[examples/web](../examples/web) is a whole page: a turning triangle, whose pixels are counted.

One `mibri.js` serves one program. Browsers give WebGPU only to pages from `https` and from
`localhost`.

## Waiting for a GPU

A page must not stand still, so a browser has no function that waits for a GPU. There are two ways
around that.

**Functions that end with `_async`** work in every browser and with every library that runs
futures:

```rust
use mibri::prelude::*;

#[kernel]
fn square(numbers: &mut [u32]) {
    let i = Grid::id().x;
    numbers[i] *= numbers[i];
}

async fn work() -> mibri::Result<Vec<u32>> {
    let device = Device::new_async().await?;
    let numbers = device.buffer_from(&[1u32, 2, 3, 4])?;
    device.run(square(&numbers), 4)?;
    numbers.read_async().await
}
# fn main() -> mibri::Result<()> {
#     assert_eq!(mibri::system::Blocking::wait(work())?, [1, 4, 9, 16]);
#     Ok(())
# }
```

| Waits | For programs that cannot wait |
|---|---|
| `Device::new`, `with_options`, `with_backend` | `Device::new_async`, `with_options_async`, `with_backend_async` |
| `Device::wait` | `Device::wait_async` |
| `Buffer::read`, `read_into`, `Image::read` | `read_async`, `read_into_async` |
| `Reduce::fold` (`sum`, `min` and `max` are made of it) | `Reduce::fold_async` |
| `Renderer::draw`, with many triangles | `Renderer::draw_async` |

Everything else returns at once: `run`, `write`, `fill`, `Scan`, `Sort`, `Surface::show`. On other
backends the same functions exist, and hold up the thread.

`mibri::backend::webgpu::Page::spawn` runs a future for programs that have nothing else to do so.

**`run` of `mibri.js`** calls an exported function in a way that lets it wait, while the page goes on.
Inside of it everything works as in a program for a desktop, also `Buffer::read`: the tests of Mibri
run in a browser without a change. This needs JavaScript Promise Integration, which
`mibri.canWait` asks for: Chrome and Edge since 137, Firefox since 153, and Safari 27.

`run` takes an export of the instance itself. With `wasm-bindgen` that is a function of what `init`
gives, not one of the functions in `program.js`.

What would wait anywhere else is `Error::Unavailable`. `Device::new` then opens the processor, as it
does on a machine without a GPU.

## Kernels on the processor

WebAssembly lets no program make code, so the processor runs kernels that were [compiled with the
program](precompiling.md), and interprets the others, which takes a hundred times as long. Compile
them for vectors, which every browser has:

```bash
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown
```

This is as fast as Rust that is written by hand. It uses one thread: Rust starts none in a browser.

`Profile::webgpu()` compiles kernels for WebGPU to WGSL, which the browser still compiles when they
are first used.

## Pictures in a canvas

```rust,ignore
// `number` is what `mibri.canvas(element)` gave the page.
let mut surface = unsafe { Surface::new(&device, Window::Canvas { number }, true) }?;
surface.show(&picture)?;
```

The canvas gets the size of each picture, and the page shows it as large as its style says. Nothing
is copied to the host.

## How fast it is

Milliseconds on an Apple M5 (Chromium 156), with `examples/benchmark`:

| | WebGPU | Metal, without a browser | Processor, one thread of WebAssembly, compiled ahead |
|---|---|---|---|
| `a * x + y`, 16 M | 1.8 | 1.7 | 1.8 |
| Sums of squares, 4 M in rows of 256 | 0.5 | 0.5 | 0.1 |
| Mandelbrot, 1024² | 2.0 | 1.1 | 101 |
| A hash of each number, 16 M | 1.2 | 1.2 | 1.9 |
| Sum, 16 M | 1.0 | 0.9 | 0.8 |
| Sort, 4 M | 6.6 | 6.8 | 57 |
| Matrix product, 512² | 0.9 | 0.8 | 5.5 |

To keep them so:

- **Read seldom.** Each read takes a way to the GPU and back: a fifth of a millisecond in Chromium,
  and about eight milliseconds in Firefox, which looks less often whether the GPU is done. Runs
  between two reads are given to the GPU together.
- **Integers of 64 bits** are made of two of 32. Sums are fast, quotients are slow.
- **Elements of 8 and 16 bits** that are stored alone take two atomic operations. A whole `Rgba8`, or
  another element that fills 4 bytes, is one store.

## What is different

- Kernels take 8 buffers in every browser, and more where it offers them (10 in Chromium and 9 in
  Firefox on an Apple M5).
- The arrays of a kernel have 8 KiB, in which an element counts as at least 4 bytes, and blocks can be about 60 deep.
- There is no `f64`, and there are no atomic operations on 64 bits.
- A buffer that is passed twice, or slices of one buffer, make a kernel of their own. With
  `Engines::only(Engine::Precompiled)` they are an error.
- The browser compiles kernels and makes buffers after the program went on. If it refuses, the next
  function that waits says so, and the device is of no more use.
- Quotients and square roots may be wrong in the last places, and subnormal floats may be zero, as
  on [other GPUs](platforms.md#where-devices-differ).
- With threads of WebAssembly, a device works for the thread that opened it alone.
