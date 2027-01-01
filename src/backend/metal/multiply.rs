//! The matrices of Metal Performance Shaders, under the names that Apple gives them:
//! the way to whatever a GPU has for products of matrices.

use super::framework::{MTLBuffer, MTLCommandBuffer, MTLDevice};
use super::objc::Object;
use crate::system::Library;
use std::ffi::{CStr, c_void};
use std::sync::OnceLock;

/// The framework, which stays loaded.
struct MPS;

impl MPS {
    /// A new object of a class that `init` has to set up.
    fn alloc(class: &CStr) -> Option<*mut c_void> {
        static FRAMEWORK: OnceLock<Option<Library>> = OnceLock::new();
        const PATH: &str = "/System/Library/Frameworks/MetalPerformanceShaders.framework/MetalPerformanceShaders";
        FRAMEWORK.get_or_init(|| Library::open(&[PATH]).ok()).as_ref()?;
        // SAFETY: every class takes `alloc` without arguments.
        let empty: *mut c_void = unsafe { Object::ask(Object::class(class)?, c"alloc") };
        (!empty.is_null()).then_some(empty)
    }
}

/// A matrix of `f32` in a buffer, row after row.
#[derive(Debug)]
pub struct MPSMatrix(Object);

impl MPSMatrix {
    /// `MPSDataTypeFloat32`.
    const FLOAT32: u32 = 0x1000_0000 | 32;

    /// The matrix of `[rows, columns]` from the byte `offset` on, all of which has to
    /// lie in the buffer.
    pub fn new(buffer: &MTLBuffer, offset: usize, [rows, columns]: [usize; 2]) -> Option<Self> {
        let empty = MPS::alloc(c"MPSMatrix")?;
        let class = Object::class(c"MPSMatrixDescriptor")?;
        // SAFETY: the class gives a descriptor for sizes, the bytes of a row and a
        // type. `init` takes over the object from `alloc`, and takes a buffer, an
        // offset and a descriptor.
        unsafe {
            let arguments = (rows, columns, columns * size_of::<f32>(), Self::FLOAT32);
            let selector = c"matrixDescriptorWithRows:columns:rowBytes:dataType:";
            let descriptor = Object::shared(Object::ask_with(class, selector, arguments))?;
            let arguments = (buffer.as_ptr(), offset, descriptor.as_ptr());
            Object::initialized(empty, c"initWithBuffer:offset:descriptor:", arguments).map(Self)
        }
    }
}

/// The product of two matrices of fixed sizes.
#[derive(Debug)]
pub struct MPSMatrixMultiplication(Object);

impl MPSMatrixMultiplication {
    pub fn new(device: &MTLDevice, [rows, inner, columns]: [usize; 3]) -> Option<Self> {
        let empty = MPS::alloc(c"MPSMatrixMultiplication")?;
        let selector = c"initWithDevice:resultRows:resultColumns:interiorColumns:";
        // SAFETY: `init` takes over the object from `alloc`, and takes a device and
        // three sizes.
        unsafe { Object::initialized(empty, selector, (device.as_ptr(), rows, columns, inner)).map(Self) }
    }

    /// Writes the product into a command buffer without an open encoder.
    pub fn encode(&self, buffer: &MTLCommandBuffer, left: &MPSMatrix, right: &MPSMatrix, result: &MPSMatrix) {
        let arguments = (buffer.as_ptr(), left.0.as_ptr(), right.0.as_ptr(), result.0.as_ptr());
        // SAFETY: the method takes a command buffer and three matrices.
        unsafe { self.0.send(c"encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:", arguments) }
    }
}
