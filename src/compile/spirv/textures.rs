//! Textures and samplers.

use super::grammar::{Capability, Decoration, Op as Code, StorageClass};
use super::{ID, SPIRVWriter, TypeKey, grammar};
use crate::ir::*;

impl<'a> SPIRVWriter<'a> {
    /// Loads something from an array of descriptors.
    fn descriptor(&mut self, key: TypeKey, binding: u32, index: ID) -> ID {
        let ty = self.type_id(key);
        let variable = match self.images.get(&key) {
            Some(id) => *id,
            None => {
                let class = StorageClass::UniformConstant;
                let array = self.type_id(TypeKey::RuntimeArray(ty));
                let id = self.interface_variable(class, array);
                self.decorate(id, Decoration::DescriptorSet, &[0]);
                self.decorate(id, Decoration::Binding, &[binding]);
                if key == TypeKey::StorageImage && self.kernel.stage != Stage::Compute {
                    self.decorate(id, Decoration::NonWritable, &[]);
                }
                self.images.insert(key, id);
                id
            }
        };
        self.capability(Capability::ShaderNonUniform);
        self.capability(match key {
            TypeKey::StorageImage => Capability::StorageImageArrayNonUniformIndexing,
            _ => Capability::SampledImageArrayNonUniformIndexing,
        });
        let pointer = self.pointer_type(StorageClass::UniformConstant, ty);
        let place = self.result(Code::AccessChain, pointer, &[variable, index]);
        let object = self.result(Code::Load, ty, &[place]);
        for id in [index, place, object] {
            self.decorate(id, Decoration::NonUniform, &[]);
        }
        object
    }

    /// One of the two indices in a handle: the first for sampling, the second
    /// for loading texels, which sees the faces of a cube as layers.
    fn index_of(&mut self, handle: ValueID, second: bool) -> ID {
        let (word, wide) = (self.scalar_type(Scalar::U32), self.scalar_type(Scalar::U64));
        let mut handle = self.value(handle);
        if second {
            let shift = self.word(32);
            handle = self.result(Code::ShiftRightLogical, wide, &[handle, shift]);
        }
        self.result(Code::UConvert, word, &[handle])
    }

    pub(super) fn storage_image(&mut self, texture: ValueID) -> ID {
        let index = self.index_of(texture, false);
        self.descriptor(TypeKey::StorageImage, Self::STORAGE, index)
    }

    pub(super) fn texture(&mut self, ids: &[ValueID; 4], op: &TextureOp) {
        let texel = self.vector_type(Scalar::F32, 4);
        let word = self.scalar_type(Scalar::U32);
        let lod = grammar::ImageOperands::LOD;
        let result = match op {
            TextureOp::Sample { texture, sampler, shape, at, layer, level } => {
                let index = self.index_of(*texture, false);
                let image = self.descriptor(TypeKey::Image(*shape), Self::TEXTURES, index);
                let index = self.index_of(*sampler, false);
                let sampler = self.descriptor(TypeKey::Sampler, Self::SAMPLERS, index);
                let combined = self.type_id(TypeKey::SampledImage(*shape));
                let combined = self.result(Code::SampledImage, combined, &[image, sampler]);
                self.decorate(combined, Decoration::NonUniform, &[]);
                let mut place: Vec<ID> = at[..shape.coordinates()].iter().map(|v| self.value(*v)).collect();
                if shape.is_array() {
                    let float = self.scalar_type(Scalar::F32);
                    let layer = self.value(*layer);
                    place.push(self.result(Code::ConvertUToF, float, &[layer]));
                }
                let ty = self.vector_type(Scalar::F32, place.len() as u32);
                let place = self.result(Code::CompositeConstruct, ty, &place);
                match level {
                    LevelOfDetail::Automatic => self.result(Code::ImageSampleImplicitLod, texel, &[combined, place]),
                    LevelOfDetail::Level(level) => {
                        let operands = [combined, place, lod, self.value(*level)];
                        self.result(Code::ImageSampleExplicitLod, texel, &operands)
                    }
                }
            }
            TextureOp::Load { texture, shape, at, level } => {
                let seen = if *shape == TextureShape::Cube { TextureShape::D2Array } else { *shape };
                let index = self.index_of(*texture, true);
                let image = self.descriptor(TypeKey::Image(seen), Self::TEXTURES, index);
                let count = if seen == TextureShape::D2 { 2 } else { 3 };
                let place: Vec<ID> = at[..count].iter().map(|v| self.value(*v)).collect();
                let ty = self.vector_type(Scalar::U32, count as u32);
                let place = self.result(Code::CompositeConstruct, ty, &place);
                let operands = [image, place, lod, self.value(*level)];
                self.result(Code::ImageFetch, texel, &operands)
            }
            TextureOp::Size { texture, shape } => {
                self.capability(Capability::ImageQuery);
                let index = self.index_of(*texture, false);
                let image = self.descriptor(TypeKey::Image(*shape), Self::TEXTURES, index);
                let count = if matches!(shape, TextureShape::D2 | TextureShape::Cube) { 2 } else { 3 };
                let (ty, zero) = (self.vector_type(Scalar::U32, count), self.word(0));
                let size = self.result(Code::ImageQuerySizeLod, ty, &[image, zero]);
                let mut parts: Vec<ID> =
                    (0..count).map(|i| self.result(Code::CompositeExtract, word, &[size, i])).collect();
                if count == 2 {
                    parts.push(self.word(if *shape == TextureShape::Cube { 6 } else { 1 }));
                }
                parts.push(self.result(Code::ImageQueryLevels, word, &[image]));
                for (id, part) in ids.iter().zip(parts) {
                    self.values[id.0 as usize] = Some(part);
                }
                return;
            }
            TextureOp::LoadStorage { texture, at } => {
                let image = self.storage_image(*texture);
                let ty = self.vector_type(Scalar::U32, 2);
                let place = at.map(|v| self.value(v));
                let place = self.result(Code::CompositeConstruct, ty, &place);
                self.result(Code::ImageRead, texel, &[image, place])
            }
            TextureOp::StorageSize { texture } => {
                self.capability(Capability::ImageQuery);
                let image = self.storage_image(*texture);
                let ty = self.vector_type(Scalar::U32, 2);
                let size = self.result(Code::ImageQuerySize, ty, &[image]);
                for (i, id) in (0..).zip(ids) {
                    let part = if i < 2 { self.result(Code::CompositeExtract, word, &[size, i]) } else { self.word(1) };
                    self.values[id.0 as usize] = Some(part);
                }
                return;
            }
        };
        for (i, id) in (0..).zip(ids) {
            let to = self.kernel.scalar(*id);
            let float = self.scalar_type(Scalar::F32);
            let part = self.result(Code::CompositeExtract, float, &[result, i]);
            self.values[id.0 as usize] = Some(self.convert_float(Scalar::F32, to, part));
        }
    }
}
