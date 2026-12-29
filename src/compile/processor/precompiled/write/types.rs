//! The types of Rust that hold the numbers of kernels, in rows and in memory.

use super::RustWriter;
use crate::ir::*;

impl<'a> RustWriter<'a> {
    /// The type of one lane. `F16` is held as `f32`, and a `bool` as a mask
    /// where lanes differ.
    pub(super) const fn lane_type(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool => "u32",
            Scalar::I8 => "i8",
            Scalar::U8 => "u8",
            Scalar::I16 => "i16",
            Scalar::U16 => "u16",
            Scalar::I32 => "i32",
            Scalar::U32 => "u32",
            Scalar::I64 => "i64",
            Scalar::U64 => "u64",
            Scalar::F16 | Scalar::F32 => "f32",
            Scalar::F64 => "f64",
        }
    }

    pub(super) fn row_type(&self, scalar: Scalar) -> String {
        format!("Lanes<{}, {}>", Self::lane_type(scalar), self.lanes)
    }

    /// The type of a value that is a row or the same in all lanes.
    pub(super) fn type_name(&self, scalar: Scalar, is_row: bool) -> String {
        match scalar {
            _ if is_row => self.row_type(scalar),
            Scalar::Bool => "bool".to_owned(),
            _ => Self::lane_type(scalar).to_owned(),
        }
    }

    /// Bytes that a lane of a row takes.
    pub(super) const fn lane_size(scalar: Scalar) -> u32 {
        match scalar {
            Scalar::Bool | Scalar::F16 => 4,
            other => other.size(),
        }
    }

    pub(super) const fn row_size(&self, scalar: Scalar) -> u32 {
        self.lanes * Self::lane_size(scalar)
    }

    /// The type of an element in memory.
    pub(super) const fn element(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool => "Flag",
            Scalar::F16 => "Half",
            other => Self::lane_type(other),
        }
    }

    /// The type of the elements of a row in memory: halves come as their bits.
    pub(super) const fn row_element(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::F16 => "u16",
            other => Self::element(other),
        }
    }

    /// What was read from memory as a value of the kernel: a flag becomes a `bool` or a mask.
    pub(super) fn loaded(scalar: Scalar, is_row: bool, value: String) -> String {
        match (scalar, is_row) {
            (Scalar::Bool, true) => format!("Mask::from_flags({value})"),
            (Scalar::F16, true) => format!("V::halves_to_f32({value})"),
            (Scalar::Bool, false) => format!("({value} != 0)"),
            _ => value,
        }
    }

    /// The other way round.
    pub(super) fn stored(scalar: Scalar, is_row: bool, value: String) -> String {
        match (scalar, is_row) {
            (Scalar::Bool, true) => format!("{value}.flags()"),
            (Scalar::F16, true) => format!("V::f32_to_halves({value})"),
            (Scalar::Bool, false) => format!("({value} as u8)"),
            _ => value,
        }
    }
}
