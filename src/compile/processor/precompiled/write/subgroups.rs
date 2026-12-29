//! What the lanes of a subgroup do together.

use super::{Data, RustWriter};
use crate::compile::processor::machine::MachineKernel;
use crate::ir::*;

impl<'a> RustWriter<'a> {
    /// The values of active lanes, and what changes nothing for the others.
    fn contributions(&self, op: SubgroupOp, scalar: Scalar, row: &str) -> String {
        match &self.active {
            Some(active) => {
                let identity = self.splat(scalar, &Self::constant(op.identity(scalar)));
                format!("V::select({}, {row}, {identity})", active.name)
            }
            None => row.to_owned(),
        }
    }

    pub(super) fn reduce(&self, op: SubgroupOp, scalar: Scalar, row: &str) -> String {
        let combination = Self::binary(scalar, MachineKernel::combination(op)).path();
        format!("{}.reduce({combination})", self.contributions(op, scalar, row))
    }

    /// The sum of all lanes up to each one, with or without its own.
    pub(super) fn scan(&self, op: SubgroupOp, scalar: Scalar, row: &str) -> String {
        let row = self.contributions(op, scalar, row);
        let (nothing, is_inclusive) = (Self::constant(op.identity(scalar)), op == SubgroupOp::InclusiveAdd);
        let combination = Self::binary(scalar, MachineKernel::combination(op)).path();
        format!("{row}.scan({nothing}, {is_inclusive}, {combination})")
    }

    /// Whether any or all of the active lanes have true.
    pub(super) fn vote(&self, is_any: bool, a: ValueID) -> Data {
        let mask = self.row(a);
        Data::Uniform(if is_any {
            format!("V::any({})", self.active_of(&mask))
        } else {
            format!("!V::any(V::without({}, {mask}))", self.active_mask())
        })
    }

    /// For each lane the value of another one.
    pub(super) fn shuffle(&self, value: ValueID, lane: ValueID) -> Data {
        if let Some(value) = self.uniform(value) {
            return Data::Uniform(value);
        }
        let row = self.row(value);
        if let Some(lane) = self.uniform(lane) {
            return Data::Uniform(Self::lane(self.kernel.scalar(value), &row, &lane));
        }
        let lanes = match self.uses.constant_lanes(lane, self.lanes) {
            Some(sources) => format!("Lanes({sources:?})"),
            None => self.row(lane),
        };
        Data::Varying(format!("{row}.shuffle({lanes})"))
    }
}
