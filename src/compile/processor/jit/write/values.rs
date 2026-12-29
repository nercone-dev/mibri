//! Values as scalars, and as rows of all lanes.

use super::{CraneliftWriter, Data, Width};
use crate::compile::processor::analysis::Shape;
use crate::ir::*;
use cranelift_codegen::ir::immediates::{Ieee32, Ieee64};
use cranelift_codegen::ir::{InstBuilder, Value, types};

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    pub(super) fn constant(&mut self, constant: Constant) -> Value {
        match constant.scalar {
            Scalar::F16 => {
                let number = half::f16::from_bits(constant.bits as u16).to_f32();
                self.b.ins().f32const(Ieee32::with_bits(number.to_bits()))
            }
            Scalar::F32 => self.b.ins().f32const(Ieee32::with_bits(constant.bits as u32)),
            Scalar::F64 => self.b.ins().f64const(Ieee64::with_bits(constant.bits)),
            Scalar::I64 | Scalar::U64 => self.b.ins().iconst(types::I64, constant.bits as i64),
            Scalar::Bool => self.b.ins().iconst(types::I8, constant.bits as i64),
            // The bits are already extended as the type says.
            _ => self.b.ins().iconst(types::I32, constant.bits as u32 as i64),
        }
    }

    pub(super) fn data(&mut self, id: ValueID) -> Data {
        if let Some(constant) = self.uses.constant(id) {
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

    pub(super) fn row(&mut self, id: ValueID) -> Vec<Value> {
        match self.data(id) {
            Data::Uniform(value) => self.splat(self.kernel.scalar(id), value),
            Data::Linear(first, step) => self.count_lanes(first, step),
            Data::Varying(row) => row,
            Data::Kept(..) => unreachable!("kept values were read"),
        }
    }

    pub(super) fn first_lane(&mut self, id: ValueID) -> Value {
        match self.uniform(id) {
            Some(value) => value,
            None => {
                let row = self.row(id);
                self.lane(self.kernel.scalar(id), &row, 0)
            }
        }
    }

    /// A value for an operation of this width: a scalar or a row.
    pub(super) fn operand(&mut self, width: Width, id: ValueID) -> Vec<Value> {
        match width {
            Width::Scalar => vec![self.leading(id)],
            Width::Vector => self.row(id),
        }
    }

    /// Notes what an operation gave. It becomes a variable if it is needed after a barrier.
    pub(super) fn define(&mut self, id: ValueID, data: Data) {
        let data = if self.uses.is_kept(id) {
            let (shape, values) = match data {
                Data::Uniform(value) => (Shape::Uniform, vec![value]),
                Data::Linear(first, step) => (Shape::Linear(step), vec![first]),
                Data::Varying(row) => (Shape::Varying, row),
                Data::Kept(..) => unreachable!("no operation gives variables"),
            };
            let span = self.uses.values[id.0 as usize];
            Data::Kept(shape, self.new_variables_for(&values, span))
        } else {
            data
        };
        self.values[id.0 as usize] = Some(data);
    }

    /// A row with the same value in all lanes.
    pub(super) fn splat(&mut self, scalar: Scalar, value: Value) -> Vec<Value> {
        let value = if scalar == Scalar::Bool {
            let wide = self.b.ins().uextend(types::I32, value);
            self.b.ins().ineg(wide)
        } else {
            value
        };
        let vector = self.b.ins().splat(Self::vector_type(scalar), value);
        vec![vector; self.vectors_in_row(scalar) as usize]
    }

    /// A vector with the same number in all lanes, of 32 bits.
    pub(super) fn splat_number(&mut self, number: i64) -> Value {
        let number = self.b.ins().iconst(types::I32, number);
        self.b.ins().splat(types::I32X4, number)
    }

    /// `first`, and `step` more for each lane, wrapping, as numbers of 32 bits.
    pub(super) fn count_lanes(&mut self, first: Value, step: u32) -> Vec<Value> {
        let base = self.b.ins().splat(types::I32X4, first);
        let vector = |start: u32| {
            let bytes: Vec<u8> = (start..start + 4).flat_map(|lane| lane.wrapping_mul(step).to_le_bytes()).collect();
            let constant = self.b.func.dfg.constants.insert(bytes.into());
            let numbers = self.b.ins().vconst(types::I32X4, constant);
            self.b.ins().iadd(base, numbers)
        };
        (0..self.lanes).step_by(4).map(vector).collect()
    }

    pub(super) fn lane(&mut self, scalar: Scalar, row: &[Value], lane: u32) -> Value {
        let in_vector = Self::lanes_in_vector(scalar);
        self.b.ins().extractlane(row[(lane / in_vector) as usize], (lane % in_vector) as u8)
    }

    /// A row of one value for each lane.
    pub(super) fn gather(&mut self, scalar: Scalar, lanes: &[Value]) -> Vec<Value> {
        let ty = Self::vector_type(scalar);
        let vectors = lanes.chunks(Self::lanes_in_vector(scalar) as usize).map(|lanes| {
            let mut vector = self.b.ins().scalar_to_vector(ty, lanes[0]);
            for (lane, value) in (1u8..).zip(&lanes[1..]) {
                vector = self.b.ins().insertlane(vector, *value, lane);
            }
            vector
        });
        vectors.collect()
    }

    /// Computes something lane after lane with scalars.
    pub(super) fn lane_by_lane(
        &mut self,
        result: Scalar,
        operands: &[(Scalar, &[Value])],
        mut f: impl FnMut(&mut Self, &[Value]) -> Value,
    ) -> Vec<Value> {
        let lanes = (0..self.lanes).map(|lane| {
            let operands: Vec<_> = operands.iter().map(|(scalar, row)| self.lane(*scalar, row, lane)).collect();
            f(self, &operands)
        });
        let lanes: Vec<_> = lanes.collect();
        self.gather(result, &lanes)
    }
}
