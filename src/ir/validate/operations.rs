//! Checks of operations.

use super::Validator;
use crate::ir::*;

impl Validator<'_> {
    pub(super) fn operation(&self, id: ValueID, op: &Op) -> Result<(), String> {
        let result = self.type_of(id)?;
        let accepts = |accepts: bool, op: &dyn std::fmt::Debug| {
            if accepts { Ok(()) } else { Err(format!("{op:?} means nothing for {result:?}")) }
        };
        match op {
            Op::Constant(constant) if constant.scalar != result => Err("a constant has the wrong type".to_owned()),
            Op::Constant(_) => Ok(()),
            Op::Builtin(builtin) => self.builtin(builtin).and_then(|()| Self::gives(result, Scalar::U32)),
            Op::Argument(offset) if offset.saturating_add(result.size()) > self.kernel.argument_size => {
                Err("an argument lies beyond the end of the arguments".to_owned())
            }
            Op::Argument(offset) if !offset.is_multiple_of(result.size()) => {
                Err("an argument lies at no multiple of its size".to_owned())
            }
            Op::Argument(_) => Ok(()),
            Op::Unary(op, a) => accepts(op.accepts(result), op).and_then(|()| self.expect(*a, result)),
            Op::Binary(op, a, b) => {
                accepts(op.accepts(result), op)?;
                self.expect_all(&[*a, *b], result)
            }
            Op::Compare(_, a, b) => {
                Self::gives(result, Scalar::Bool)?;
                self.expect(*b, self.type_of(*a)?)
            }
            Op::Select(c, a, b) => self.expect(*c, Scalar::Bool).and_then(|()| self.expect_all(&[*a, *b], result)),
            Op::Fma(a, b, c) => {
                accepts(result.is_float(), &"Fma").and_then(|()| self.expect_all(&[*a, *b, *c], result))
            }
            Op::Cast(_) if result == Scalar::Bool => Err("numbers are compared with zero, not converted".to_owned()),
            Op::Cast(_) => Ok(()),
            Op::Bitcast(a) => match self.type_of(*a)? {
                from if [from, result].contains(&Scalar::Bool) => Err("a bool has no bits".to_owned()),
                from if from.size() != result.size() => {
                    Err("only types of the same size have the same bits".to_owned())
                }
                _ => Ok(()),
            },
            Op::Dot4 { signed, a, b } => {
                Self::gives(result, if *signed { Scalar::I32 } else { Scalar::U32 })?;
                self.expect_all(&[*a, *b], Scalar::U32)
            }
            Op::Load(_) if result == Scalar::Bool => Err("a bool cannot be loaded from a buffer".to_owned()),
            Op::Load(address) => self.address(address),
            Op::LoadLocal { id, index } => self.local(*id, *index, result),
            Op::LoadShared { id, index } => self.shared(*id, *index, result),
            Op::Subgroup(op, a) => accepts(op.accepts(result), op).and_then(|()| self.expect(*a, result)),
            Op::Shuffle(a, lane) => {
                accepts(result.size() == 4 && result != Scalar::Bool, &"Shuffle")?;
                self.expect(*a, result).and_then(|()| self.expect(*lane, Scalar::U32))
            }
            Op::Any(a) | Op::All(a) => {
                Self::gives(result, Scalar::Bool)?;
                self.expect(*a, Scalar::Bool)
            }
            Op::Atomic { op, place, value } => {
                accepts(op.accepts(result), op)?;
                self.expect(*value, result)?;
                self.exchange(place, result)
            }
            Op::CompareExchange { place, expected, value } => {
                // (Floats are exchanged as their bits.)
                accepts(matches!(result.size(), 4 | 8) && !result.is_float(), &"CompareExchange")?;
                self.expect_all(&[*value, *expected], result)?;
                self.exchange(place, result)
            }
        }
    }

    fn builtin(&self, builtin: &Builtin) -> Result<(), String> {
        let stage = match builtin {
            Builtin::VertexIndex | Builtin::InstanceIndex => Stage::Vertex,
            Builtin::LocalID(axis) | Builtin::GroupID(axis) | Builtin::GroupCount(axis) if *axis > 2 => {
                return Err("there are three axes".to_owned());
            }
            _ => Stage::Compute,
        };
        match stage {
            _ if self.kernel.stage == stage => Ok(()),
            Stage::Vertex => Err("only a vertex shader has vertices".to_owned()),
            _ => Err("shaders have no workgroup, no subgroup and no global index".to_owned()),
        }
    }

    pub(super) fn texture(&self, op: &TextureOp) -> Result<(), String> {
        match op {
            TextureOp::Sample { texture, sampler, at, layer, level, .. } => {
                self.expect_all(&[*texture, *sampler], Scalar::U64)?;
                self.expect_all(at, Scalar::F32)?;
                self.expect(*layer, Scalar::U32)?;
                match level {
                    LevelOfDetail::Level(level) => self.expect(*level, Scalar::F32),
                    LevelOfDetail::Automatic if self.kernel.stage != Stage::Fragment => {
                        Err("only a fragment shader can choose a mip level by itself".to_owned())
                    }
                    LevelOfDetail::Automatic => Ok(()),
                }
            }
            TextureOp::Load { texture, at, level, .. } => {
                self.expect(*texture, Scalar::U64)?;
                self.expect_all(at, Scalar::U32)?;
                self.expect(*level, Scalar::U32)
            }
            TextureOp::LoadStorage { texture, at } => {
                self.expect(*texture, Scalar::U64)?;
                self.expect_all(at, Scalar::U32)
            }
            TextureOp::Size { texture, .. } | TextureOp::StorageSize { texture } => self.expect(*texture, Scalar::U64),
        }
    }
}
