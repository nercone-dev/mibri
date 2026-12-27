//! Values as scalars, and as vectors of all lanes.

use super::super::super::analysis::Shape;
use super::{Data, Emitter, Span, Width};
use crate::ir::*;
use cranelift_codegen::ir::{InstBuilder, Value, types};

impl<'a, 'b> Emitter<'a, 'b> {
    pub(super) fn constant(&mut self, constant: Constant) -> Value {
        match constant.scalar {
            Scalar::F16 | Scalar::F32 => {
                let bits = match constant.scalar {
                    Scalar::F16 => half::f16::from_bits(constant.bits as u16).to_f32().to_bits(),
                    _ => constant.bits as u32,
                };
                self.b.ins().f32const(cranelift_codegen::ir::immediates::Ieee32::with_bits(bits))
            }
            Scalar::F64 => self.b.ins().f64const(cranelift_codegen::ir::immediates::Ieee64::with_bits(constant.bits)),
            Scalar::I64 | Scalar::U64 => self.b.ins().iconst(types::I64, constant.bits as i64),
            Scalar::Bool => self.b.ins().iconst(types::I8, constant.bits as i64),
            // The bits are already extended as the type says.
            _ => self.b.ins().iconst(types::I32, constant.bits as u32 as i64),
        }
    }

    pub(super) fn data(&mut self, id: ValueID) -> Data {
        if let Some(constant) = self.analysis.constant(id) {
            return Data::Uniform(self.constant(constant));
        }
        match self.values[id.0 as usize].clone() {
            Some(Data::Kept(shape, variables)) => {
                let values = self.read(&variables);
                match shape {
                    Shape::Uniform => Data::Uniform(values[0]),
                    Shape::Linear(step) => Data::Linear(values[0], step),
                    Shape::Varying => Data::Varying(values),
                }
            }
            Some(data) => data,
            None => unreachable!("the validator checked that values are computed before they are used"),
        }
    }

    pub(super) fn uniform(&mut self, id: ValueID) -> Option<Value> {
        match self.data(id) {
            Data::Uniform(value) => Some(value),
            _ => None,
        }
    }

    /// The value of the first lane, which stands for all of them in uniform
    /// and linear operations.
    pub(super) fn leading(&mut self, id: ValueID) -> Value {
        match self.data(id) {
            Data::Uniform(value) | Data::Linear(value, _) => value,
            Data::Varying(_) | Data::Kept(..) => unreachable!("the value varies between lanes"),
        }
    }

    pub(super) fn splat(&mut self, scalar: Scalar, value: Value) -> Vec<Value> {
        let value = if scalar == Scalar::Bool {
            let wide = self.b.ins().uextend(types::I32, value);
            self.b.ins().ineg(wide)
        } else {
            value
        };
        let vector = self.b.ins().splat(Self::vector_type(scalar), value);
        vec![vector; self.parts(scalar) as usize]
    }

    /// `first + step * lane` as 32-bit lanes.
    pub(super) fn lane_numbers(&mut self, first: Value, step: u32) -> Vec<Value> {
        let base = self.b.ins().splat(types::I32X4, first);
        (0..self.lanes / 4)
            .map(|part| {
                let bytes: Vec<u8> =
                    (0..4).flat_map(|lane| (part * 4 + lane).wrapping_mul(step).to_le_bytes()).collect();
                let constant = self.b.func.dfg.constants.insert(bytes.into());
                let numbers = self.b.ins().vconst(types::I32X4, constant);
                self.b.ins().iadd(base, numbers)
            })
            .collect()
    }

    pub(super) fn varying(&mut self, id: ValueID) -> Vec<Value> {
        match self.data(id) {
            Data::Uniform(value) => self.splat(self.kernel.scalar(id), value),
            Data::Linear(first, step) => self.lane_numbers(first, step),
            Data::Varying(parts) => parts,
            Data::Kept(..) => unreachable!("kept values were read"),
        }
    }

    pub(super) fn define(&mut self, id: ValueID, data: Data) {
        let data = if self.analysis.is_kept(id) {
            match data {
                Data::Uniform(value) => Data::Kept(Shape::Uniform, self.variables(&[value])),
                Data::Linear(value, step) => Data::Kept(Shape::Linear(step), self.variables(&[value])),
                Data::Varying(parts) => Data::Kept(Shape::Varying, self.variables(&parts)),
                kept => kept,
            }
        } else {
            data
        };
        if let Data::Kept(_, variables) = &data {
            // It is there from now on.
            let span = Span { first: 0, ..self.uses.values[id.0 as usize] };
            self.spans.extend(variables.iter().map(|variable| (variable.as_u32(), span)));
        }
        self.values[id.0 as usize] = Some(data);
    }

    pub(super) fn lane(&mut self, scalar: Scalar, parts: &[Value], lane: u32) -> Value {
        let per_part = Self::per_part(scalar);
        self.b.ins().extractlane(parts[(lane / per_part) as usize], (lane % per_part) as u8)
    }

    /// Vectors from one value per lane.
    pub(super) fn gather(&mut self, scalar: Scalar, lanes: &[Value]) -> Vec<Value> {
        let ty = Self::vector_type(scalar);
        lanes
            .chunks(Self::per_part(scalar) as usize)
            .map(|chunk| {
                let mut vector = self.b.ins().scalar_to_vector(ty, chunk[0]);
                for (lane, value) in (1u8..).zip(&chunk[1..]) {
                    vector = self.b.ins().insertlane(vector, *value, lane);
                }
                vector
            })
            .collect()
    }

    /// Computes something lane after lane with scalars.
    pub(super) fn lane_by_lane(
        &mut self,
        result: Scalar,
        operands: &[(Scalar, &[Value])],
        mut f: impl FnMut(&mut Self, &[Value]) -> Value,
    ) -> Vec<Value> {
        let lanes: Vec<_> = (0..self.lanes)
            .map(|lane| {
                let operands: Vec<_> = operands.iter().map(|(s, parts)| self.lane(*s, parts, lane)).collect();
                f(self, &operands)
            })
            .collect();
        self.gather(result, &lanes)
    }

    pub(super) fn first_lane(&mut self, id: ValueID) -> Value {
        match self.uniform(id) {
            Some(value) => value,
            None => {
                let parts = self.varying(id);
                self.lane(self.kernel.scalar(id), &parts, 0)
            }
        }
    }

    pub(super) fn operand(&mut self, width: Width, id: ValueID) -> Vec<Value> {
        match width {
            Width::Scalar => vec![self.leading(id)],
            Width::Vector => self.varying(id),
        }
    }
}
