//! The argument block: parameters, and what its header says about the dispatch.

use super::Builder;
use crate::ir::*;

/// An argument block in memory, for a program that is a part of a kernel and
/// has other arguments each time.
#[derive(Clone, Debug)]
pub(super) struct ArgumentTable {
    /// The address of the block, a `U64` value.
    pub(super) address: ValueID,
    /// Bytes of it that parameters have taken.
    pub(super) end: u32,
    pub(super) parameters: Vec<Parameter>,
}

impl Builder {
    /// The invocations of the dispatch along an axis, or the size of the target.
    pub fn dispatch_size(&mut self, axis: u8) -> ValueID {
        match self.size {
            Some(size) => size[axis as usize],
            None => self.emit(Scalar::U32, Op::Argument(Kernel::dispatch_size(axis))),
        }
    }

    /// Adds a parameter behind the others, whatever its offset is, and gives
    /// the offset it gets.
    fn parameter(&mut self, parameter: Parameter) -> u32 {
        if let Some(table) = &mut self.table {
            let parameter = parameter.after(table.end);
            table.end = parameter.offset() + parameter.size();
            table.parameters.push(parameter);
            return parameter.offset();
        }
        let parameter = parameter.after(self.kernel.argument_size);
        self.kernel.argument_size = parameter.offset() + parameter.size();
        self.kernel.parameters.push(parameter);
        parameter.offset()
    }

    /// Adds a buffer of elements of this size and alignment to the parameters
    /// and gives where its elements are and its offset.
    pub fn buffer_parameter(&mut self, element: u32, align: u32, access: Access) -> (Root, u32) {
        let offset = self.parameter(Parameter::Buffer { offset: 0, element, align, access });
        let root = match self.table {
            Some(_) => Root::Pointer(self.argument(Scalar::U64, offset)),
            None => Root::Parameter(self.kernel.parameters.len() as u32 - 1),
        };
        (root, offset)
    }

    /// Reads a scalar of a parameter, at this byte offset.
    pub fn argument(&mut self, scalar: Scalar, offset: u32) -> ValueID {
        let Some(root) = self.table.as_ref().map(|table| Root::Pointer(table.address)) else {
            return self.emit(scalar, Op::Argument(offset));
        };
        let index = self.u32(0);
        self.emit(scalar, Op::Load(Address { root, base: None, index, stride: scalar.size(), offset, bound: None }))
    }

    /// Adds plain data to the parameters and gives its offset.
    pub fn data_parameter(&mut self, size: u32, align: u32) -> u32 {
        self.parameter(Parameter::Data { offset: 0, size, align })
    }

    /// Adds a texture or sampler and gives its handle.
    pub fn handle_parameter(&mut self, kind: HandleKind) -> ValueID {
        let offset = self.parameter(Parameter::Handle { offset: 0, kind });
        self.argument(Scalar::U64, offset)
    }

    /// The position of the workgroup in the whole dispatch.
    pub fn group_id(&mut self, axis: u8) -> ValueID {
        let id = self.emit(Scalar::U32, Op::Builtin(Builtin::GroupID(axis)));
        if self.target.max_groups[axis as usize] == u32::MAX {
            return id;
        }
        let first = self.emit(Scalar::U32, Op::Argument(Kernel::first_group(axis)));
        self.binary(BinaryOp::Add, first, id)
    }

    /// The number of workgroups in the whole dispatch.
    pub fn group_count(&mut self, axis: u8) -> ValueID {
        let count = self.emit(Scalar::U32, Op::Builtin(Builtin::GroupCount(axis)));
        if self.target.max_groups[axis as usize] == u32::MAX {
            return count;
        }
        // The device knows of a part only. Dispatches whose size it reads
        // itself are never split.
        let size = self.emit(Scalar::U32, Op::Argument(Kernel::dispatch_size(axis)));
        let indirect = self.emit(Scalar::U32, Op::Argument(Kernel::IS_INDIRECT));
        let (zero, one, width) = (self.u32(0), self.u32(1), self.u32(self.kernel.workgroup[axis as usize]));
        let indirect = self.compare(CompareOp::Ne, indirect, zero);
        let before = self.binary(BinaryOp::Sub, size, one);
        let last = self.binary(BinaryOp::Div, before, width);
        let whole = self.binary(BinaryOp::Add, last, one);
        self.select(indirect, count, whole)
    }
}
