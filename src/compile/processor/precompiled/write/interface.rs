//! What the function gets from its caller, and the memory it has.

use super::{Data, LocalSlot, RustWriter};
use crate::compile::processor::analysis::Shape;
use crate::compile::processor::tiles::ProcessorTile;
use crate::ir::*;
use std::fmt::Write;

impl<'a> RustWriter<'a> {
    /// What stands before the body.
    pub(super) fn signature(&self, name: &str, features: &str) -> String {
        let mut text = String::new();
        if !features.is_empty() {
            let _ = writeln!(text, "#[target_feature(enable = {features:?})]");
        }
        let _ = writeln!(text, "pub unsafe fn {name}(frame: &Frame, state: u32) -> u32 {{");
        let _ = writeln!(text, "    type V = {};", if features.is_empty() { "Usual" } else { "AVX2" });
        text += "    let arguments = frame.arguments.cast_mut();\n";
        text += "    let shared = frame.shared;\n";
        text += "    let context = frame.context;\n";
        let _ = writeln!(text, "    let first = frame.subgroup * {};", self.lanes);
        for (index, parameter) in self.kernel.parameters.iter().enumerate() {
            if let Parameter::Buffer { offset, .. } = parameter {
                let start = format!("Memory::start(Memory::read::<u64>(arguments.add({offset})))");
                let _ = writeln!(text, "    let p{index} = {start};");
            }
        }
        text
    }

    /// Gives places to variables, arrays and tiles.
    pub(super) fn declare(&mut self) {
        for (index, local) in (0..).zip(&self.kernel.locals) {
            let slot = match local.length {
                Some(length) => LocalSlot::Array(self.reserve(length * self.row_size(local.scalar), 64)),
                None => {
                    let is_row = self.divergence.is_local_varying(LocalID(index));
                    let zero = format!("<{}>::default()", self.type_name(local.scalar, is_row));
                    let span = self.uses.locals[index as usize];
                    LocalSlot::Variable(self.new_variable(local.scalar, is_row, &zero, Some(span)))
                }
            };
            self.locals.push(slot);
        }
        for tile in &self.kernel.tiles {
            let offset = self.reserve(ProcessorTile::size(tile), 64);
            self.tiles.push(offset);
        }
    }

    pub(super) fn argument(&self, offset: u32, scalar: Scalar) -> Data {
        let value = format!("Memory::read::<{}>(arguments.add({offset}))", Self::element(scalar));
        Data::Uniform(Self::loaded(scalar, false, value))
    }

    pub(super) fn builtin(&self, id: ValueID, builtin: Builtin) -> Data {
        match builtin {
            Builtin::GroupID(axis) => Data::Uniform(format!("frame.group[{axis}]")),
            Builtin::GroupCount(axis) => Data::Uniform(format!("frame.count[{axis}]")),
            Builtin::SubgroupID => Data::Uniform("frame.subgroup".to_owned()),
            Builtin::GroupsInRow => Data::Uniform("frame.groups".to_owned()),
            Builtin::Lane => Data::Linear("0".to_owned(), 1),
            Builtin::SubgroupSize => Data::Uniform(self.lanes.to_string()),
            Builtin::SubgroupCount => {
                Data::Uniform(self.kernel.workgroup.iter().product::<u32>().div_ceil(self.lanes).to_string())
            }
            Builtin::LocalID(axis) => self.local_id(id, axis as usize),
            Builtin::VertexIndex | Builtin::InstanceIndex => {
                unreachable!("vertex shaders are parts of kernels for this backend")
            }
        }
    }

    /// The position in the workgroup along an axis.
    fn local_id(&self, id: ValueID, axis: usize) -> Data {
        // Invocations between two steps along the axis, and steps.
        let below: u32 = self.kernel.workgroup[..axis].iter().product();
        let width = self.kernel.workgroup[axis];
        let position = |invocation: &str| format!("{invocation} / {below} % {width}");
        match self.divergence.shape(id) {
            Shape::Uniform => Data::Uniform(position("first")),
            Shape::Linear(step) => Data::Linear(position("first"), step),
            Shape::Varying => {
                let invocations = format!("Mask::<{}>::count(first, 1)", self.lanes);
                Data::Varying(format!("{invocations}.map(|index| {})", position("index")))
            }
        }
    }
}
