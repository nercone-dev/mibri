//! What the lanes of a subgroup do together.

use super::grammar::{Capability, GroupOperation, Op as Code, Scope};
use super::{ID, SPIRVWriter};
use crate::ir::*;

impl<'a> SPIRVWriter<'a> {
    /// Whether lanes work together or ask who they are.
    pub fn uses_subgroups(kernel: &Kernel) -> bool {
        !kernel.tiles.is_empty()
            || kernel.uses(&|op| {
                matches!(
                    op,
                    Op::Subgroup(..)
                        | Op::Shuffle(..)
                        | Op::Any(_)
                        | Op::All(_)
                        | Op::Builtin(
                            Builtin::Lane | Builtin::SubgroupID | Builtin::SubgroupCount | Builtin::SubgroupSize
                        )
                )
            })
    }

    /// Whether a workgroup is made of whole subgroups that work together.
    pub fn has_full_subgroups(kernel: &Kernel, lanes: u32) -> bool {
        Self::uses_subgroups(kernel) && kernel.workgroup.iter().product::<u32>().is_multiple_of(lanes)
    }

    pub(super) fn reduce(&mut self, scalar: Scalar, op: SubgroupOp, a: ValueID) -> ID {
        let ty = self.scalar_type(scalar);
        self.capability(Capability::GroupNonUniformArithmetic);
        let (float, signed) = (scalar.is_float(), scalar.is_signed());
        let code = match op {
            SubgroupOp::Add | SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd if float => Code::GroupNonUniformFAdd,
            SubgroupOp::Add | SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd => Code::GroupNonUniformIAdd,
            SubgroupOp::Mul if float => Code::GroupNonUniformFMul,
            SubgroupOp::Mul => Code::GroupNonUniformIMul,
            SubgroupOp::Min if float => Code::GroupNonUniformFMin,
            SubgroupOp::Min if signed => Code::GroupNonUniformSMin,
            SubgroupOp::Min => Code::GroupNonUniformUMin,
            SubgroupOp::Max if float => Code::GroupNonUniformFMax,
            SubgroupOp::Max if signed => Code::GroupNonUniformSMax,
            SubgroupOp::Max => Code::GroupNonUniformUMax,
            SubgroupOp::And => Code::GroupNonUniformBitwiseAnd,
            SubgroupOp::Or => Code::GroupNonUniformBitwiseOr,
            SubgroupOp::Xor => Code::GroupNonUniformBitwiseXor,
        };
        let operation = match op {
            SubgroupOp::ExclusiveAdd => GroupOperation::ExclusiveScan,
            SubgroupOp::InclusiveAdd => GroupOperation::InclusiveScan,
            _ => GroupOperation::Reduce,
        };
        let operands = [self.word(Scope::Subgroup as u32), operation as u32, self.value(a)];
        self.result(code, ty, &operands)
    }

    pub(super) fn shuffle(&mut self, scalar: Scalar, a: ValueID, lane: ValueID) -> ID {
        let ty = self.scalar_type(scalar);
        self.capability(Capability::GroupNonUniformShuffle);
        let operands = [self.word(Scope::Subgroup as u32), self.value(a), self.value(lane)];
        self.result(Code::GroupNonUniformShuffle, ty, &operands)
    }

    /// Whether any or all lanes have true.
    pub(super) fn vote(&mut self, is_any: bool, a: ValueID) -> ID {
        let ty = self.scalar_type(Scalar::Bool);
        self.capability(Capability::GroupNonUniformVote);
        let code = if is_any { Code::GroupNonUniformAny } else { Code::GroupNonUniformAll };
        let operands = [self.word(Scope::Subgroup as u32), self.value(a)];
        self.result(code, ty, &operands)
    }
}
