//! Textures and samplers.

use super::grammar::{Capability, Decoration, Op as Code, StorageClass};
use super::types::TypeKey;
use super::{ID, SPIRVWriter, grammar};
use crate::ir::*;

impl<'a> SPIRVWriter<'a> {
    pub(super) fn texture(&mut self, ids: &[ValueID; 4], op: &TextureOp) {
        let texel = self.vector_type(Scalar::F32, 4);
        let lod = grammar::ImageOperands::LOD;
        let result = match op {
            TextureOp::Sample { texture, sampler, shape, at, layer, level } => {
                let combined = self.sampled_image(*shape, *texture, *sampler);
                let place = self.sampled_place(*shape, at, *layer);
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
                let size = self.texture_size(*shape, *texture);
                return self.assign_parts(ids, size);
            }
            TextureOp::LoadStorage { texture, at } => {
                let image = self.storage_image(*texture);
                let ty = self.vector_type(Scalar::U32, 2);
                let place = at.map(|v| self.value(v));
                let place = self.result(Code::CompositeConstruct, ty, &place);
                self.result(Code::ImageRead, texel, &[image, place])
            }
            TextureOp::StorageSize { texture } => {
                let size = self.storage_size(*texture);
                return self.assign_parts(ids, size);
            }
        };
        for (i, id) in (0..).zip(ids) {
            let to = self.kernel.scalar(*id);
            let float = self.scalar_type(Scalar::F32);
            let part = self.result(Code::CompositeExtract, float, &[result, i]);
            self.values[id.0 as usize] = Some(self.convert_float(Scalar::F32, to, part));
        }
    }

    pub(super) fn store_texture(&mut self, texture: ValueID, at: &[ValueID; 2], value: &[ValueID; 4]) {
        let image = self.storage_image(texture);
        let place = self.vector_type(Scalar::U32, 2);
        let place = self.result(Code::CompositeConstruct, place, &at.map(|v| self.value(v)));
        let texel = self.vector_type(Scalar::F32, 4);
        let texel = self.result(Code::CompositeConstruct, texel, &value.map(|v| self.value(v)));
        self.act(Code::ImageWrite, &[image, place, texel]);
    }

    fn assign_parts(&mut self, ids: &[ValueID; 4], parts: [ID; 4]) {
        for (id, part) in ids.iter().zip(parts) {
            self.values[id.0 as usize] = Some(part);
        }
    }

    /// Width, height, depth (or layers) and mip levels.
    fn texture_size(&mut self, shape: TextureShape, texture: ValueID) -> [ID; 4] {
        self.capability(Capability::ImageQuery);
        let word = self.scalar_type(Scalar::U32);
        let index = self.index_of(texture, false);
        let image = self.descriptor(TypeKey::Image(shape), Self::TEXTURES, index);
        let count = if matches!(shape, TextureShape::D2 | TextureShape::Cube) { 2 } else { 3 };
        let (ty, zero) = (self.vector_type(Scalar::U32, count), self.word(0));
        let size = self.result(Code::ImageQuerySizeLod, ty, &[image, zero]);
        let [width, height] = [0, 1].map(|i| self.result(Code::CompositeExtract, word, &[size, i]));
        let depth = match shape {
            TextureShape::D2 => self.word(1),
            TextureShape::Cube => self.word(6),
            TextureShape::D2Array | TextureShape::D3 => self.result(Code::CompositeExtract, word, &[size, 2]),
        };
        [width, height, depth, self.result(Code::ImageQueryLevels, word, &[image])]
    }

    fn storage_size(&mut self, texture: ValueID) -> [ID; 4] {
        self.capability(Capability::ImageQuery);
        let word = self.scalar_type(Scalar::U32);
        let image = self.storage_image(texture);
        let ty = self.vector_type(Scalar::U32, 2);
        let size = self.result(Code::ImageQuerySize, ty, &[image]);
        let [width, height] = [0, 1].map(|i| self.result(Code::CompositeExtract, word, &[size, i]));
        [width, height, self.word(1), self.word(1)]
    }

    /// A texture together with its sampler.
    fn sampled_image(&mut self, shape: TextureShape, texture: ValueID, sampler: ValueID) -> ID {
        let index = self.index_of(texture, false);
        let image = self.descriptor(TypeKey::Image(shape), Self::TEXTURES, index);
        let index = self.index_of(sampler, false);
        let sampler = self.descriptor(TypeKey::Sampler, Self::SAMPLERS, index);
        let ty = self.type_id(TypeKey::SampledImage(shape));
        let combined = self.result(Code::SampledImage, ty, &[image, sampler]);
        self.decorate(combined, Decoration::NonUniform, &[]);
        combined
    }

    /// The coordinates to sample at, with the layer as the last if there are any.
    fn sampled_place(&mut self, shape: TextureShape, at: &[ValueID; 3], layer: ValueID) -> ID {
        let mut place: Vec<ID> = at[..shape.coordinates()].iter().map(|v| self.value(*v)).collect();
        if shape.is_array() {
            let float = self.scalar_type(Scalar::F32);
            place.push(self.result(Code::ConvertUToF, float, &[self.value(layer)]));
        }
        let ty = self.vector_type(Scalar::F32, place.len() as u32);
        self.result(Code::CompositeConstruct, ty, &place)
    }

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

    fn storage_image(&mut self, texture: ValueID) -> ID {
        let index = self.index_of(texture, false);
        self.descriptor(TypeKey::StorageImage, Self::STORAGE, index)
    }
}
