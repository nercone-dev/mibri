//! Values as scalars, and as rows of all lanes.

use super::variables::Variable;
use super::{Data, RustWriter};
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
        if let Some(constant) = self.uses.constant(id) {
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
            Data::Varying(row) => Self::lane(self.kernel.scalar(id), &row, "0"),
        }
    }

    /// A value for an operation of one lane or of rows.
    pub(super) fn operand(&self, is_row: bool, id: ValueID) -> String {
        if is_row { self.row(id) } else { self.leading(id) }
    }

    /// Computes a value once and gives it its name.
    pub(super) fn define(&mut self, id: ValueID, data: Data) {
        let (value, is_row) = match &data {
            Data::Uniform(value) | Data::Linear(value, _) => (value, false),
            Data::Varying(value) => (value, true),
        };
        let (scalar, name) = (self.kernel.scalar(id), format!("v{}", id.0));
        let ty = self.type_name(scalar, is_row);
        if self.code.is_machine() {
            self.code.declare(&name, &ty, value);
            if self.uses.is_kept(id) {
                let span = self.uses.values[id.0 as usize];
                self.enter_scope(Variable { name: name.clone(), scalar, is_row }, Some(span));
            }
        } else {
            self.code.line(format!("let {name}: {ty} = {value};"));
        }
        self.values[id.0 as usize] = Some(match data {
            Data::Uniform(_) => Data::Uniform(name),
            Data::Linear(_, step) => Data::Linear(name, step),
            Data::Varying(_) => Data::Varying(name),
        });
    }

    /// A row with the same value in all lanes.
    pub(super) fn splat(&self, scalar: Scalar, value: &str) -> String {
        if scalar == Scalar::Bool {
            format!("Mask::<{}>::all_or_none({value})", self.lanes)
        } else {
            format!("<{}>::splat({value})", self.row_type(scalar))
        }
    }

    /// The value of one lane of a row.
    pub(super) fn lane(scalar: Scalar, row: &str, lane: &str) -> String {
        if scalar == Scalar::Bool { format!("({row}.lane({lane}) != 0)") } else { format!("{row}.lane({lane})") }
    }
}
