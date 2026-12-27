//! Values as scalars, and as rows of all lanes.

use super::{Data, Held, RustWriter, Variable};
use crate::ir::*;

impl<'a> RustWriter<'a> {
    pub(super) fn constant(constant: Constant) -> String {
        match constant.scalar {
            Scalar::Bool => (constant.bits != 0).to_string(),
            Scalar::F16 => format!("f32::from_bits({:#x})", constant.as_f64().map_or(0, |v| (v as f32).to_bits())),
            Scalar::F32 => format!("f32::from_bits({:#x})", constant.bits as u32),
            Scalar::F64 => format!("f64::from_bits({:#x})", constant.bits),
            scalar => format!("({}{})", constant.as_integer().unwrap_or(0), Self::lane_type(scalar)),
        }
    }

    pub(super) fn data(&self, id: ValueID) -> Data {
        if let Some(constant) = self.analysis.constant(id) {
            return Data::Uniform(Self::constant(constant));
        }
        match &self.values[id.0 as usize] {
            Some(data) => data.clone(),
            None => unreachable!("the validator checked that values are computed before they are used"),
        }
    }

    pub(super) fn uniform(&self, id: ValueID) -> Option<String> {
        match self.data(id) {
            Data::Uniform(value) => Some(value),
            _ => None,
        }
    }

    /// The value of the first lane, which stands for all of them in uniform
    /// and linear operations.
    pub(super) fn leading(&self, id: ValueID) -> String {
        match self.data(id) {
            Data::Uniform(value) | Data::Linear(value, _) => value,
            Data::Varying(_) => unreachable!("the value varies between lanes"),
        }
    }

    pub(super) fn row(&self, id: ValueID) -> String {
        let scalar = self.kernel.scalar(id);
        match self.data(id) {
            Data::Uniform(value) => self.splat(scalar, &value),
            Data::Linear(first, step) if scalar == Scalar::I32 => {
                format!("Mask::<{}>::count({first} as u32, {step}).map(|lane| lane as i32)", self.lanes)
            }
            Data::Linear(first, step) => format!("Mask::<{}>::count({first}, {step})", self.lanes),
            Data::Varying(row) => row,
        }
    }

    pub(super) fn first_lane(&self, id: ValueID) -> String {
        match self.data(id) {
            Data::Uniform(value) | Data::Linear(value, _) => value,
            Data::Varying(row) if self.kernel.scalar(id) == Scalar::Bool => format!("({row}.lane(0) != 0)"),
            Data::Varying(row) => format!("{row}.lane(0)"),
        }
    }

    /// Computes a value once and gives it its name.
    pub(super) fn define(&mut self, id: ValueID, data: Data) {
        let scalar = self.kernel.scalar(id);
        let (value, is_row) = match &data {
            Data::Uniform(value) | Data::Linear(value, _) => (value, false),
            Data::Varying(value) => (value, true),
        };
        let held = Held { scalar, is_row };
        let name = format!("v{}", id.0);
        if self.is_machine {
            self.declare_variable(&name, held, value);
            if self.uses.is_kept(id) {
                self.spans.insert(name.clone(), self.uses.values[id.0 as usize]);
                self.scope.push(Variable { name: name.clone(), held });
            }
        } else {
            let ty = self.type_name(held);
            self.line(format!("let {name}: {ty} = {value};"));
        }
        self.values[id.0 as usize] = Some(match data {
            Data::Uniform(_) => Data::Uniform(name),
            Data::Linear(_, step) => Data::Linear(name, step),
            Data::Varying(_) => Data::Varying(name),
        });
    }
}
