# The WebGPU backend

What `src/backend/webgpu/` and `src/compile/wgsl/` do, and why. [`docs/web.md`](../docs/web.md) says how
to use it.

| File | |
|---|---|
| `backend/webgpu/mibri.js` | Everything that is said to the browser, with the queue of a device |
| `backend/webgpu/glue.rs` | The imports: one line for each function of `mibri.js` |
| `backend/webgpu/page.rs` | Tasks of JavaScript as futures, `Page::spawn`, and waiting |
| `backend/webgpu/device.rs` | The backend |
| `compile/wgsl/` | The translator. `gather.rs` joins stores, `*.wgsl` are the definitions that modules begin with |

## Why it is like this

**No `wasm-bindgen`.** Mibri has no dependencies, and the interface is some twenty functions of numbers.
The price: a page has to pass `mibri.js` on by itself. Programs with `wasm-bindgen` work, since it
leaves imports of other modules alone.

**Not a default feature.** A module of WebAssembly whose imports are missing does not start. Programs that
use the processor alone, or run in a host without WebGPU, would stop working.

**The queue is in JavaScript.** It has to give the open pass to the GPU when the program gives
control back (`queueMicrotask`), which only JavaScript can do. The other backends begin with the first run at
once if the GPU is idle; a page cannot know that.

**Runs share a compute pass**, and its arguments one uniform buffer with dynamic offsets. 1000 small
runs take 1.3 milliseconds. `writeBuffer` and `submit` happen in their order, so the next pass can use
the same uniform buffer again.

**Futures and waiting are the same code.** `Blocking::wait` polls a future. Where it is not ready, it
suspends the stack (JSPI) until the future wakes it. So `read` is `read_async` and a wait, and `Reduce` and
`Renderer` are written once. `mibri.js` lets one suspended call exist at a time (`run` queues them):
all stacks share the memory that Rust keeps its stack in, and two that end in another order than they
began would write over each other.

**Errors come later.** WebGPU reports them through error scopes. Every scope is a promise, which whoever
waits awaits too. The first failure stays, as in the queue of Metal.

**Firefox** (162) looks every 100 ms whether the GPU is done, and whenever it is given work.
`Queue.prompt` gives it empty work after 1, 2, 4 ... milliseconds. A read went from 100 ms to 8.

## One memory, one binding

WebGPU refuses a buffer that is bound twice where one of the bindings is written to. Kernels may get
one buffer several times. So a module is written for a way to share (`Writer::write_shared`): parameters
in one memory get one binding, and the slot of the address holds where each begins. A program keeps the
variants that it met. Whole buffers are bound, which also needs no alignment of offsets.

A binding is an array of words. If anything in the kernel needs atomic operations on it, all accesses
of that binding are atomic ones. A store of 8 or 16 bits alone is such a case (`atomicAnd`, then
`atomicOr`), since a neighbour may store to the rest of the word.

## Keeping floats exact

WGSL allows a compiler to fuse, to rearrange, and to assume that nothing is infinite or a NaN. Browsers
make use of it: they compile with fast math for Metal. Chromium has `strictMath` for developers only.
Mibri promises the same bits everywhere, so the translator hides numbers from the compiler: it combines
their bits with a number that is zero in every run, and that only the program knows (the halves of the
slots 1 and 3 of the header that nothing uses).

What was learned, each by a wrong result:

| | |
|---|---|
| Every result is hidden | Or a product is fused with the sum after it |
| One operand is hidden, with the *other* unknown | `x - x` becomes zero also for NaN. With the same unknown, `x ^ u ^ u` is `x` again, and nothing is hidden |
| Not with `\|` or `+` | `0xffffffff \| u` has no unknown bit, and `(0 + u) ^ u` is zero |
| Floats enter functions as their bits | A parameter of the type `f32` is taken for no NaN inside |
| Bits are hidden before they are compared with those of infinity | LLVM knows the comparison as the question for a NaN, and answers no |
| Constants that are zero are hidden | Their sign is forgotten |
| `floor` and its kin get the sign of their operand | `round(-0.3)` was `+0` |

It costs a fifth of the time in a loop that does nothing but compute with floats (Mandelbrot: 1.6 to 1.9
ms), and nothing that can be measured elsewhere. Without it, that kernel gives another picture.

Considered and not chosen: an option to compute loosely. Results that depend on the browser are what
Mibri exists to avoid.

## Faults of compilers

| | |
|---|---|
| Divisors of zero are replaced before the division | As for Metal: a choice after it is taken away |
| Dividends and numbers whose bits are counted are hidden | Apple's compiler computes wrongly with what it knows about them (`compile/c/prelude.metal`) |
| Functions have one `return` | In a large kernel, one that returned early gave the result of another case (Firefox on macOS 27.2; seed 830 of the random kernels) |
| Constant indices outside of an array become 0 | They stand behind a comparison that never holds. Firefox refuses them all the same |

## Not done

- **Machine code for the processor while the program runs.** A kernel could be written as a module of
  WebAssembly. That is a third code generator for what compiling ahead does better.
- **Threads.** They need a standard library that is built for them, which takes an unstable compiler.
- **Hosts beside browsers.** Anything with `navigator.gpu` and JavaScript should do; none was tried.
