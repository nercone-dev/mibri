//! The types of Cranelift that hold the numbers of kernels.

use super::CraneliftWriter;
use crate::ir::*;
use cranelift_codegen::ir::{Endianness, InstBuilder, MemFlagsData, Type, Value, types};

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    /// The type of a value that is the same in all lanes.
    pub(super) fn scalar_type(scalar: Scalar) -> Type {
        match scalar {
            Scalar::Bool => types::I8,
            Scalar::I64 | Scalar::U64 => types::I64,
            Scalar::F16 | Scalar::F32 => types::F32,
            Scalar::F64 => types::F64,
            _ => types::I32,
        }
    }

    /// The type of each vector of a row.
    pub(super) fn vector_type(scalar: Scalar) -> Type {
        match scalar {
            Scalar::I64 | Scalar::U64 => types::I64X2,
            Scalar::F16 | Scalar::F32 => types::F32X4,
            Scalar::F64 => types::F64X2,
            _ => types::I32X4,
        }
    }

    pub(super) const fn is_wide(scalar: Scalar) -> bool {
        scalar.size() == 8
    }

    pub(super) const fn lanes_in_vector(scalar: Scalar) -> u32 {
        if Self::is_wide(scalar) { 2 } else { 4 }
    }

    pub(super) const fn vectors_in_row(&self, scalar: Scalar) -> u32 {
        self.lanes / Self::lanes_in_vector(scalar)
    }

    /// Bytes that a lane of a row takes.
    pub(super) const fn lane_size(scalar: Scalar) -> u32 {
        if Self::is_wide(scalar) { 8 } else { 4 }
    }

    pub(super) const fn row_size(&self, scalar: Scalar) -> u32 {
        self.lanes * Self::lane_size(scalar)
    }

    /// The same bits as another type of the same size.
    pub(super) fn retype(&mut self, value: Value, ty: Type) -> Value {
        if self.b.func.dfg.value_type(value) == ty {
            value
        } else {
            self.b.ins().bitcast(ty, MemFlagsData::new().with_endianness(Endianness::Little), value)
        }
    }

    /// The numbers of the lower half of a vector of integers, each with twice the bits.
    pub(super) fn widen_low(&mut self, is_signed: bool, vector: Value) -> Value {
        if is_signed { self.b.ins().swiden_low(vector) } else { self.b.ins().uwiden_low(vector) }
    }

    pub(super) fn widen_high(&mut self, is_signed: bool, vector: Value) -> Value {
        if is_signed { self.b.ins().swiden_high(vector) } else { self.b.ins().uwiden_high(vector) }
    }

    /// Both halves.
    pub(super) fn widen(&mut self, is_signed: bool, vector: Value) -> [Value; 2] {
        [self.widen_low(is_signed, vector), self.widen_high(is_signed, vector)]
    }
}
