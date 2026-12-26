//! Compilers from the intermediate representation to what drivers take.

#[cfg(any(feature = "metal", feature = "hip"))]
pub mod c;
#[cfg(feature = "cpu")]
pub mod processor;
#[cfg(feature = "cuda")]
pub mod ptx;
#[cfg(feature = "vulkan")]
pub mod spirv;
