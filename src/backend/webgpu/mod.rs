//! WebGPU, for programs that run in a browser as WebAssembly.
//!
//! A program reaches the browser through a small module in JavaScript, [`Script`],
//! which the page gives it. `docs/web.md` shows how.

#[cfg(all(target_arch = "wasm32", not(target_os = "emscripten")))]
mod device;
#[cfg(all(target_arch = "wasm32", not(target_os = "emscripten")))]
mod glue;
#[cfg(all(target_arch = "wasm32", not(target_os = "emscripten")))]
mod page;

#[cfg(all(target_arch = "wasm32", not(target_os = "emscripten")))]
pub use device::WebGPUBackend;
#[cfg(all(target_arch = "wasm32", not(target_os = "emscripten")))]
pub use page::Page;

/// The module `mibri.js`, which a page needs beside the program.
#[derive(Debug)]
pub struct Script;

impl Script {
    /// Its source, which a build script can write to where the page takes it from.
    pub const SOURCE: &'static str = include_str!("mibri.js");
}
