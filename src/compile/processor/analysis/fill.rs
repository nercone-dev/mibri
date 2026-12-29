//! Loops that only fill bytes.

use crate::ir::*;

/// A loop that writes one byte to a range of a buffer, and does nothing else. Engines have one
/// call for all of its rounds.
pub(in crate::compile::processor) struct ByteFill {
    /// The number of the buffer's parameter.
    pub parameter: u32,
    pub bound: ValueID,
    pub byte: ValueID,
}

impl ByteFill {
    /// The body has to be a single store to neighbouring elements with a check. Then neither the
    /// byte nor the bound can change in the loop.
    pub fn find(kernel: &Kernel, index: ValueID, body: &Block) -> Option<Self> {
        let [Statement::Store { address, value: byte }] = body.as_slice() else { return None };
        let Address {
            root: Root::Parameter(parameter),
            base: None,
            index: at,
            stride: 1,
            offset: 0,
            bound: Some(bound),
        } = *address
        else {
            return None;
        };
        let is_fill =
            at == index && bound != index && kernel.scalar(index) == Scalar::U32 && kernel.scalar(*byte) == Scalar::U8;
        is_fill.then_some(Self { parameter, bound, byte: *byte })
    }
}
