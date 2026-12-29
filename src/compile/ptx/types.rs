//! Types, registers and constants.

use super::PTXWriter;
use crate::ir::*;

impl<'a> PTXWriter<'a> {
    /// The letter of the registers that hold a type.
    pub(super) fn class(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool => "p",
            Scalar::I64 | Scalar::U64 => "d",
            Scalar::F16 | Scalar::F32 => "f",
            Scalar::F64 => "g",
            _ => "r",
        }
    }

    /// The type a class of registers is declared with.
    pub(super) fn class_type(class: &str) -> &'static str {
        match class {
            "p" => "pred",
            "d" => "b64",
            "f" => "f32",
            "g" => "f64",
            "h" => "b16",
            _ => "b32",
        }
    }

    /// The type instructions compute in.
    pub(super) fn type_name(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool => "pred",
            Scalar::I64 => "s64",
            Scalar::U64 => "u64",
            Scalar::F16 | Scalar::F32 => "f32",
            Scalar::F64 => "f64",
            s if s.is_signed() => "s32",
            _ => "u32",
        }
    }

    /// The type of instructions that only take numbers with a sign.
    pub(super) fn signed(scalar: Scalar) -> &'static str {
        match scalar {
            s if s.is_float() => Self::type_name(s),
            s if s.size() == 8 => "s64",
            _ => "s32",
        }
    }

    /// The type of instructions that only see bits.
    pub(super) fn untyped(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool => "pred",
            s if s.size() == 8 => "b64",
            _ => "b32",
        }
    }

    pub(super) fn literal(constant: Constant) -> String {
        match constant.scalar {
            Scalar::F64 => format!("0d{:016X}", constant.bits),
            Scalar::F32 => format!("0f{:08X}", constant.bits as u32),
            Scalar::F16 => format!("0f{:08X}", half::f16::from_bits(constant.bits as u16).to_f32().to_bits()),
            Scalar::U64 => format!("{}U", constant.bits),
            Scalar::I64 if constant.bits as i64 == i64::MIN => "0x8000000000000000".to_owned(),
            Scalar::I64 => (constant.bits as i64).to_string(),
            Scalar::Bool => unreachable!("predicates have no literals"),
            s if s.is_signed() => (constant.bits as i32).to_string(),
            _ => (constant.bits as u32).to_string(),
        }
    }
}
