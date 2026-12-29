//! Types and constants.

use super::grammar::{Capability, Decoration, Op as Code, Scope, StorageClass};
use super::{ID, SPIRVWriter, grammar};
use crate::ir::*;

/// What a type is, so that each is declared once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum TypeKey {
    Void,
    Scalar(Scalar),
    /// An integer with a sign, which only the elements of matrices have.
    Signed(Scalar),
    Vector(Scalar, u32),
    /// Elements, their number and, for memory with a layout, their size.
    Array(ID, u32, u32),
    /// Of descriptors.
    RuntimeArray(ID),
    /// Elements in memory and their size.
    Elements(ID, u32),
    Struct(ID),
    /// Two words, as wide products give them.
    WordPair,
    Pointer(StorageClass, ID),
    Image(TextureShape),
    StorageImage,
    SampledImage(TextureShape),
    Sampler,
    /// Elements, rows, columns and the use in a product.
    Matrix(Scalar, u32, u32, u32),
}

impl<'a> SPIRVWriter<'a> {
    /// The type values of a scalar have; the sign of integers is not one.
    pub(super) fn held(&self, scalar: Scalar) -> Scalar {
        match scalar {
            Scalar::I8 => Scalar::U8,
            Scalar::I16 => Scalar::U16,
            Scalar::I32 => Scalar::U32,
            Scalar::I64 => Scalar::U64,
            Scalar::F16 if !self.options.float16 => Scalar::F32,
            other => other,
        }
    }

    pub(super) fn scalar_type(&mut self, scalar: Scalar) -> ID {
        let held = self.held(scalar);
        self.type_id(TypeKey::Scalar(held))
    }

    pub(super) fn vector_type(&mut self, scalar: Scalar, count: u32) -> ID {
        self.type_id(TypeKey::Vector(scalar, count))
    }

    pub(super) fn pointer_type(&mut self, class: StorageClass, to: ID) -> ID {
        self.type_id(TypeKey::Pointer(class, to))
    }

    pub(super) fn type_id(&mut self, key: TypeKey) -> ID {
        if let Some(id) = self.types.get(&key) {
            return *id;
        }
        let (code, operands) = match key {
            TypeKey::Void => (Code::TypeVoid, vec![]),
            TypeKey::Scalar(Scalar::Bool) => (Code::TypeBool, vec![]),
            TypeKey::Scalar(scalar) if scalar.is_float() => {
                match scalar {
                    Scalar::F16 if self.options.float16 => self.capability(Capability::Float16),
                    Scalar::F64 => self.capability(Capability::Float64),
                    _ => {}
                }
                (Code::TypeFloat, vec![scalar.bits()])
            }
            TypeKey::Scalar(scalar) => {
                match scalar.size() {
                    1 => self.capability(Capability::Int8),
                    2 => self.capability(Capability::Int16),
                    8 => self.capability(Capability::Int64),
                    _ => {}
                }
                (Code::TypeInt, vec![scalar.bits(), 0])
            }
            TypeKey::Signed(scalar) => {
                // For the capability.
                self.scalar_type(scalar);
                (Code::TypeInt, vec![scalar.bits(), 1])
            }
            TypeKey::Vector(scalar, count) => (Code::TypeVector, vec![self.type_id(TypeKey::Scalar(scalar)), count]),
            TypeKey::Array(of, length, _) => (Code::TypeArray, vec![of, self.word(length)]),
            TypeKey::RuntimeArray(of) => {
                self.capability(Capability::RuntimeDescriptorArray);
                (Code::TypeRuntimeArray, vec![of])
            }
            TypeKey::Elements(of, _) => (Code::TypeRuntimeArray, vec![of]),
            TypeKey::Struct(of) => (Code::TypeStruct, vec![of]),
            TypeKey::WordPair => {
                let word = self.scalar_type(Scalar::U32);
                (Code::TypeStruct, vec![word, word])
            }
            TypeKey::Pointer(class, to) => (Code::TypePointer, vec![class as u32, to]),
            TypeKey::Image(shape) => {
                let float = self.scalar_type(Scalar::F32);
                let dim = match shape {
                    TextureShape::D2 | TextureShape::D2Array => grammar::Dim::Dim2D,
                    TextureShape::D3 => grammar::Dim::Dim3D,
                    TextureShape::Cube => grammar::Dim::DimCube,
                };
                let unknown = grammar::ImageFormat::Unknown as u32;
                (Code::TypeImage, vec![float, dim as u32, 0, shape.is_array() as u32, 0, 1, unknown])
            }
            TypeKey::StorageImage => {
                self.capability(Capability::StorageImageReadWithoutFormat);
                self.capability(Capability::StorageImageWriteWithoutFormat);
                let float = self.scalar_type(Scalar::F32);
                let unknown = grammar::ImageFormat::Unknown as u32;
                (Code::TypeImage, vec![float, grammar::Dim::Dim2D as u32, 0, 0, 0, 2, unknown])
            }
            TypeKey::SampledImage(shape) => (Code::TypeSampledImage, vec![self.type_id(TypeKey::Image(shape))]),
            TypeKey::Sampler => (Code::TypeSampler, vec![]),
            TypeKey::Matrix(scalar, rows, columns, role) => {
                self.capability(Capability::CooperativeMatrixKHR);
                self.extensions.insert("SPV_KHR_cooperative_matrix");
                let scalar = self.component_type(scalar);
                let operands = [Scope::Subgroup as u32, rows, columns, role].map(|word| self.word(word));
                (Code::TypeCooperativeMatrixKHR, [vec![scalar], operands.to_vec()].concat())
            }
        };
        let id = self.id();
        Self::instruction(&mut self.globals, code, &[vec![id], operands].concat());
        match key {
            TypeKey::Array(_, _, stride) | TypeKey::Elements(_, stride) if stride > 0 => {
                self.decorate(id, Decoration::ArrayStride, &[stride])
            }
            TypeKey::Struct(_) => {
                self.decorate(id, Decoration::Block, &[]);
                self.decorate_member(id, 0, Decoration::Offset, &[0]);
            }
            _ => {}
        }
        self.types.insert(key, id);
        id
    }

    pub(super) fn word(&mut self, value: u32) -> ID {
        self.constant(Constant::u32(value))
    }

    pub(super) fn constant(&mut self, constant: Constant) -> ID {
        let held = self.held(constant.scalar);
        let bits = match (constant.scalar, held) {
            (Scalar::F16, Scalar::F32) => half::f16::from_bits(constant.bits as u16).to_f32().to_bits() as u64,
            (_, held) if held.size() == 8 => constant.bits,
            (_, held) => constant.bits & (u64::MAX >> (64 - held.bits())),
        };
        if let Some(id) = self.constants.get(&(held, bits)) {
            return *id;
        }
        let ty = self.scalar_type(held);
        let id = match held {
            Scalar::Bool if bits == 1 => self.global(Code::ConstantTrue, ty, &[]),
            Scalar::Bool => self.global(Code::ConstantFalse, ty, &[]),
            held if held.size() == 8 => self.global(Code::Constant, ty, &[bits as u32, (bits >> 32) as u32]),
            _ => self.global(Code::Constant, ty, &[bits as u32]),
        };
        self.constants.insert((held, bits), id);
        id
    }

    pub(super) fn integer(&mut self, scalar: Scalar, value: i128) -> ID {
        self.constant(Constant::integer(scalar, value))
    }

    pub(super) fn float(&mut self, scalar: Scalar, value: f64) -> ID {
        let held = self.held(scalar);
        self.constant(Constant::float(held, value))
    }

    /// The zero of a type.
    pub(super) fn null(&mut self, ty: ID) -> ID {
        if let Some(null) = self.nulls.get(&ty) {
            return *null;
        }
        let null = self.global(Code::ConstantNull, ty, &[]);
        self.nulls.insert(ty, null);
        null
    }
}
