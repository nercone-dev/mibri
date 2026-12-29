//! The same padded argument block goes to processor code, GPU drivers,
//! and the kernels of the software rasterizer.

use crate::ir::{Kernel, Parameter};

/// CUDA and HIP need 16-byte alignment even on hosts where the alignment
/// of a u128 is smaller.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(16))]
struct Word([u32; 4]);

// SAFETY: four u32s fill all 16 bytes, with no padding or invalid patterns.
unsafe impl bytemuck::Zeroable for Word {}
// SAFETY: as above. A word contains no pointers or interior mutability.
unsafe impl bytemuck::Pod for Word {}

/// A kernel or shader argument block, padded to a whole number of 16-byte
/// words. The bytes are in native order. The header precedes all parameters.
#[derive(Clone, Debug, Default)]
pub struct Arguments(Vec<Word>);

impl std::ops::Deref for Arguments {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        bytemuck::cast_slice(&self.0)
    }
}

impl Arguments {
    pub(super) fn new(parameters: usize) -> Self {
        // A buffer takes 16 bytes. Larger arguments grow as needed.
        let mut words = Vec::with_capacity(Kernel::HEADER as usize / 16 + parameters);
        words.resize(Kernel::HEADER as usize / 16, Word::default());
        Self(words)
    }

    /// The offset comes from the preceding parameter, independent of the
    /// final padding. Buffers supply 12 bytes for a 16-byte slot.
    pub(super) fn write(&mut self, parameter: Parameter, bytes: &[u8]) {
        let start = parameter.offset() as usize;
        let end = start + parameter.size() as usize;
        self.0.resize(end.div_ceil(16), Word::default());
        let slot = &mut bytemuck::cast_slice_mut::<_, u8>(&mut self.0)[start..end];
        slot[..bytes.len()].copy_from_slice(bytes);
    }

    /// The device supplies the invocation count for indirect dispatches.
    pub(super) fn header(&mut self, size: Option<[u32; 3]>, first: [u32; 3]) {
        let [x, y, z] = size.unwrap_or([u32::MAX; 3]);
        let header = [x, y, z, size.is_none() as u32, first[0], first[1], first[2], 0];
        bytemuck::cast_slice_mut::<_, u32>(&mut self.0)[..Kernel::HEADER as usize / 4].copy_from_slice(&header);
    }

    /// The block as bytes, for a copy that names other memory.
    #[cfg(feature = "cpu")]
    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        bytemuck::cast_slice_mut(&mut self.0)
    }

    pub(super) fn vectors(&self) -> &[[u32; 4]] {
        bytemuck::cast_slice(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Access;

    #[test]
    fn headers_and_padding_survive_reallocation_and_cloning() {
        let mut block = Arguments::new(0);
        let byte = Parameter::Data { offset: 32, size: 1, align: 1 };
        block.write(byte, &[7]);
        let buffer = Parameter::Buffer { offset: 0, element: 4, align: 4, access: Access::Read };
        for i in 0..64 {
            block.write(buffer.after(33 + i * 16), &[9; 12]);
        }
        block.header(None, [0; 3]);
        let mut copy = block.clone();
        copy.header(Some([17, 2, 3]), [5, 0, 0]);
        for bytes in [&block, &copy] {
            assert!(bytes.as_ptr().addr().is_multiple_of(16));
            assert_eq!(bytes.len(), 1072);
            assert_eq!(bytes[32..40], [7, 0, 0, 0, 0, 0, 0, 0]);
            for slot in bytes[40..].as_chunks::<16>().0 {
                assert_eq!(slot[..12], [9; 12]);
                assert_eq!(slot[12..], [0; 4]);
            }
            assert_eq!(bytes[1064..], [0; 8]);
        }
        assert_eq!(block.vectors()[0], [u32::MAX, u32::MAX, u32::MAX, 1]);
        assert_eq!(&copy.vectors()[..2], &[[17, 2, 3, 0], [5, 0, 0, 0]]);
    }
}
