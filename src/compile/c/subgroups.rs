//! What the lanes of a subgroup do together.

use super::{CWriter, Dialect};
use crate::ir::*;

impl<'a> CWriter<'a> {
    pub(super) fn reduce(&self, scalar: Scalar, op: SubgroupOp, a: ValueID) -> String {
        let function = match op {
            SubgroupOp::Add => "simd_sum",
            SubgroupOp::Mul => "simd_product",
            SubgroupOp::Min => "simd_min",
            SubgroupOp::Max => "simd_max",
            SubgroupOp::And => "simd_and",
            SubgroupOp::Or => "simd_or",
            SubgroupOp::Xor => "simd_xor",
            SubgroupOp::ExclusiveAdd => "simd_prefix_exclusive_sum",
            SubgroupOp::InclusiveAdd => "simd_prefix_inclusive_sum",
        };
        // The empty sum of the first lane is zero, not its negative.
        let zero = if op == SubgroupOp::ExclusiveAdd && scalar.is_float() { " + 0" } else { "" };
        format!("{function}({}){zero}", self.value(a))
    }

    pub(super) fn shuffle(&self, scalar: Scalar, a: ValueID, lane: ValueID) -> String {
        let is_constant = self.constants[lane.0 as usize].is_some();
        let lane = self.value(lane);
        if self.dialect == Dialect::Metal {
            return format!("simd_shuffle({}, (ushort){lane})", self.value(a));
        }
        let word = self.bitcast(Scalar::I32, a);
        let word = if is_constant {
            // The hardware reads one lane for all at once. The other way goes
            // through the memory of the workgroup.
            format!("__builtin_amdgcn_readlane({word}, {lane} % MIBRI_LANES)")
        } else {
            format!("__shfl({word}, (int){lane})")
        };
        self.dialect.bitcast(scalar, &word)
    }

    /// Whether any or all lanes have true.
    pub(super) fn vote(&self, is_any: bool, a: ValueID) -> String {
        let a = self.value(a);
        match (self.dialect, is_any) {
            (Dialect::Metal, true) => format!("simd_any({a})"),
            (Dialect::Metal, false) => format!("simd_all({a})"),
            (Dialect::HIP, true) => format!("__ballot({a}) != 0"),
            (Dialect::HIP, false) => format!("__ballot(!{a}) == 0"),
        }
    }
}
