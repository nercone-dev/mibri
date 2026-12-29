//! What the function gets from its caller, and the memory it has.

use super::{CraneliftWriter, Data, LocalSlot};
use crate::compile::processor::Frame;
use crate::compile::processor::analysis::Shape;
use crate::compile::processor::tiles::ProcessorTile;
use crate::ir::*;
use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Value, types};
use cranelift_frontend::FunctionBuilder;
use std::mem::offset_of;

/// What the function reads of its [`Frame`] when it is entered.
pub(super) struct FrameValues {
    /// Where the frame is.
    pub pointer: Value,
    pub arguments: Value,
    pub shared: Value,
    /// The context, which starts with the [sink](crate::compile::processor::machine::MachineKernel::SINK).
    pub context: Value,
    /// The number of the subgroup's first invocation in the workgroup.
    pub first: Value,
    /// Where the buffers among the parameters start.
    pub buffers: Vec<Option<Value>>,
}

impl FrameValues {
    pub fn read(b: &mut FunctionBuilder<'_>, kernel: &Kernel, lanes: u32, pointer: Value) -> Self {
        let flags = MemFlagsData::trusted();
        let [arguments, shared, context] =
            [offset_of!(Frame, arguments), offset_of!(Frame, shared), offset_of!(Frame, context)]
                .map(|offset| b.ins().load(types::I64, flags, pointer, offset as i32));
        let subgroup = b.ins().load(types::I32, flags, pointer, offset_of!(Frame, subgroup) as i32);
        let first = b.ins().imul_imm_s(subgroup, lanes as i64);
        let buffers = kernel.parameters.iter().map(|parameter| match parameter {
            Parameter::Buffer { offset, .. } => Some(b.ins().load(types::I64, flags, arguments, *offset as i32)),
            _ => None,
        });
        let buffers = buffers.collect();
        Self { pointer, arguments, shared, context, first, buffers }
    }
}

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    /// Gives places to variables, arrays and tiles.
    pub(super) fn declare(&mut self) {
        for (index, local) in (0..).zip(&self.kernel.locals) {
            let slot = match local.length {
                Some(length) => LocalSlot::Array(self.reserve(length * self.row_size(local.scalar), 16)),
                None => {
                    let (ty, count) = if self.divergence.is_local_varying(LocalID(index)) {
                        (Self::vector_type(local.scalar), self.vectors_in_row(local.scalar))
                    } else {
                        (Self::scalar_type(local.scalar), 1)
                    };
                    let zero = self.zero(ty);
                    let span = self.uses.locals[index as usize];
                    LocalSlot::Variable(self.new_variables_for(&vec![zero; count as usize], span))
                }
            };
            self.locals.push(slot);
        }
        for tile in &self.kernel.tiles {
            let offset = self.reserve(ProcessorTile::size(tile), 64);
            self.tiles.push(offset);
        }
    }

    pub(super) fn argument(&mut self, offset: u32, scalar: Scalar) -> Data {
        let place = self.b.ins().iadd_imm_s(self.frame.arguments, offset as i64);
        Data::Uniform(self.load_element(scalar, place))
    }

    pub(super) fn builtin(&mut self, id: ValueID, builtin: Builtin) -> Data {
        match builtin {
            Builtin::GroupID(axis) => self.frame_field(offset_of!(Frame, group) + axis as usize * 4),
            Builtin::GroupCount(axis) => self.frame_field(offset_of!(Frame, count) + axis as usize * 4),
            Builtin::SubgroupID => self.frame_field(offset_of!(Frame, subgroup)),
            Builtin::GroupsInRow => self.frame_field(offset_of!(Frame, groups)),
            Builtin::Lane => Data::Linear(self.b.ins().iconst(types::I32, 0), 1),
            Builtin::SubgroupSize => Data::Uniform(self.b.ins().iconst(types::I32, self.lanes as i64)),
            Builtin::SubgroupCount => {
                let count = self.kernel.workgroup.iter().product::<u32>().div_ceil(self.lanes);
                Data::Uniform(self.b.ins().iconst(types::I32, count as i64))
            }
            Builtin::LocalID(axis) => self.local_id(id, axis as usize),
            Builtin::VertexIndex | Builtin::InstanceIndex => {
                unreachable!("vertex shaders are parts of kernels for this backend")
            }
        }
    }

    fn frame_field(&mut self, offset: usize) -> Data {
        Data::Uniform(self.b.ins().load(types::I32, MemFlagsData::trusted(), self.frame.pointer, offset as i32))
    }

    /// The position in the workgroup along an axis.
    fn local_id(&mut self, id: ValueID, axis: usize) -> Data {
        // Invocations between two steps along the axis, and steps.
        let below: u32 = self.kernel.workgroup[..axis].iter().product();
        let width = self.kernel.workgroup[axis];
        let position = |this: &mut Self, invocation: Value| {
            let steps = this.b.ins().udiv_imm_u(invocation, below as i64);
            this.b.ins().urem_imm_u(steps, width as i64)
        };
        match self.divergence.shape(id) {
            Shape::Uniform => Data::Uniform(position(self, self.frame.first)),
            Shape::Linear(step) => Data::Linear(position(self, self.frame.first), step),
            Shape::Varying => {
                let invocations = self.count_lanes(self.frame.first, 1);
                if !below.is_power_of_two() || !width.is_power_of_two() {
                    let row = self.lane_by_lane(Scalar::U32, &[(Scalar::U32, &invocations)], |this, lane| {
                        position(this, lane[0])
                    });
                    return Data::Varying(row);
                }
                let mask = self.splat_number(width as i64 - 1);
                let row = invocations.iter().map(|vector| {
                    let steps = self.b.ins().ushr_imm_s(*vector, below.trailing_zeros() as i64);
                    self.b.ins().band(steps, mask)
                });
                Data::Varying(row.collect())
            }
        }
    }
}
