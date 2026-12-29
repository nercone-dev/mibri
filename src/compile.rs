//! Compilers from the intermediate representation to what drivers take, and to what processors
//! run.
//!
//! - [`c`]: source code for Metal and HIP.
//! - [`ptx`]: assembly for CUDA.
//! - [`spirv`]: binaries for Vulkan.
//! - [`processor`]: programs for the CPU, by three engines.

pub mod c;
pub mod processor;
pub mod ptx;
pub mod spirv;
