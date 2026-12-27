//! What the lanes of a subgroup do together.

use super::{Data, RustWriter};
use crate::ir::*;

impl<'a> RustWriter<'a> {
    /// The function that puts two values together.
    pub(super) fn combination(op: SubgroupOp, scalar: Scalar) -> String {
        let function = match op {
            SubgroupOp::Add | SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd => "Number>::add",
            SubgroupOp::Mul => "Number>::mul",
            SubgroupOp::Min => "Number>::min",
            SubgroupOp::Max => "Number>::max",
            SubgroupOp::And => "Integer>::and",
            SubgroupOp::Or => "Integer>::or",
            SubgroupOp::Xor => "Integer>::xor",
        };
        format!("<{} as {function}", Self::lane_type(scalar))
    }

    /// The values of active lanes, and what changes nothing for the others.
    pub(super) fn contributions(&self, op: SubgroupOp, scalar: Scalar, row: &str) -> String {
        match &self.active {
            Some(active) => {
                let identity = self.splat(scalar, &Self::constant(op.identity(scalar)));
                format!("V::select({}, {row}, {identity})", active.name)
            }
            None => row.to_owned(),
        }
    }

    pub(super) fn reduce(&self, op: SubgroupOp, scalar: Scalar, row: &str) -> String {
        format!("{}.reduce({})", self.contributions(op, scalar, row), Self::combination(op, scalar))
    }

    pub(super) fn shuffle(&self, value: ValueID, lane: ValueID) -> Data {
        if let Some(value) = self.uniform(value) {
            return Data::Uniform(value);
        }
        let scalar = self.kernel.scalar(value);
        let row = self.row(value);
        let one = |lane: String| {
            let value = format!("{row}.lane({lane})");
            Data::Uniform(if scalar == Scalar::Bool { format!("({value} != 0)") } else { value })
        };
        if let Some(lane) = self.uniform(lane) {
            return one(lane);
        }
        let known: Option<Vec<u32>> =
            (0..self.lanes).map(|l| self.uses.known(lane, l, 4).map(|c| c.bits as u32 % self.lanes)).collect();
        let lanes = match known {
            Some(sources) => format!("Lanes({sources:?})"),
            None => self.row(lane),
        };
        Data::Varying(format!("{row}.shuffle({lanes})"))
    }
}
