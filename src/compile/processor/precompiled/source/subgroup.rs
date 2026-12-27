//! What the lanes of a subgroup do together.

use super::{Data, RustWriter};
use crate::ir::*;

impl<'a> RustWriter<'a> {
    /// What changes nothing.
    pub(super) fn identity(op: SubgroupOp, scalar: Scalar) -> String {
        Self::constant(match (op, scalar) {
            (SubgroupOp::Mul, s) if s.is_float() => Constant::float(s, 1.0),
            (SubgroupOp::Mul, s) => Constant::integer(s, 1),
            // A NaN loses against every number, but not against another.
            (SubgroupOp::Min | SubgroupOp::Max, s) if s.is_float() => Constant::float(s, f64::NAN),
            (SubgroupOp::Min, s) if s.is_signed() => Constant::integer(s, i128::MAX >> (128 - s.bits())),
            (SubgroupOp::Min, s) => Constant::integer(s, (1i128 << s.bits()) - 1),
            (SubgroupOp::Max, s) if s.is_signed() => Constant::integer(s, -(1i128 << (s.bits() - 1))),
            (SubgroupOp::And, s) => Constant::integer(s, -1),
            // (Not 0.0, which would take the sign of a sum of -0.0. But that is what
            // the first lane sees before it.)
            (SubgroupOp::ExclusiveAdd, s) if s.is_float() => Constant::float(s, 0.0),
            (_, s) if s.is_float() => Constant::float(s, -0.0),
            (_, s) => Constant::integer(s, 0),
        })
    }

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
                let identity = self.splat(scalar, &Self::identity(op, scalar));
                format!("V::select({}, {row}, {identity})", active.name)
            }
            None => row.to_owned(),
        }
    }

    pub(super) fn reduce(&self, op: SubgroupOp, scalar: Scalar, row: &str) -> String {
        format!("{}.reduce({})", self.contributions(op, scalar, row), Self::combination(op, scalar))
    }

    /// What a `U32` value is in a lane, if that is known now.
    fn known(&self, value: ValueID, lane: u32, depth: u32) -> Option<Constant> {
        match self.definitions[value.0 as usize]? {
            Op::Constant(constant) => Some(constant),
            Op::Builtin(Builtin::Lane) => Some(Constant::u32(lane)),
            Op::Binary(op, a, b) if depth > 0 => {
                self.known(a, lane, depth - 1)?.binary(op, self.known(b, lane, depth - 1)?)
            }
            _ => None,
        }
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
            (0..self.lanes).map(|l| self.known(lane, l, 4).map(|c| c.bits as u32 % self.lanes)).collect();
        let lanes = match known {
            Some(sources) => format!("Lanes({sources:?})"),
            None => self.row(lane),
        };
        Data::Varying(format!("{row}.shuffle({lanes})"))
    }
}
