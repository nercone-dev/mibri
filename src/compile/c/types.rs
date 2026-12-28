//! Types and constants.

use super::CWriter;
use crate::ir::*;

impl<'a> CWriter<'a> {
    pub(super) fn type_name(&self, scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool => "bool",
            Scalar::I8 if self.metal() => "char",
            Scalar::I8 => "signed char",
            Scalar::U8 => "uchar",
            Scalar::I16 => "short",
            Scalar::U16 => "ushort",
            Scalar::I32 => "int",
            Scalar::U32 => "uint",
            Scalar::I64 if self.metal() => "long",
            // (On Windows a `long` has 32 bits, also on the device.)
            Scalar::I64 => "mibri_long",
            Scalar::U64 if self.metal() => "ulong",
            Scalar::U64 => "mibri_ulong",
            Scalar::F16 if self.metal() => "half",
            Scalar::F16 => "mibri_half",
            Scalar::F32 => "float",
            Scalar::F64 => "double",
        }
    }

    pub(super) fn literal(&self, constant: Constant) -> String {
        let name = self.type_name(constant.scalar);
        let long = if self.metal() { "l" } else { "ll" };
        if let Some(value) = constant.as_f64() {
            if value.is_finite() {
                return match constant.scalar {
                    Scalar::F32 => format!("{:?}f", f32::from_bits(constant.bits as u32)),
                    Scalar::F64 => format!("{value:?}"),
                    _ => format!("{name}({value:?}f)"),
                };
            }
            let bits = match constant.scalar {
                Scalar::F16 => format!("ushort({:#x})", constant.bits),
                Scalar::F32 => format!("{:#x}u", constant.bits),
                _ => format!("{:#x}u{long}", constant.bits),
            };
            return self.bitcast(constant.scalar, &bits);
        }
        match constant.scalar {
            Scalar::Bool => (constant.bits == 1).to_string(),
            Scalar::U32 => format!("{}u", constant.bits),
            Scalar::U64 => format!("{}u{long}", constant.bits),
            Scalar::I32 if constant.bits as i32 == i32::MIN => "(-2147483647 - 1)".to_owned(),
            Scalar::I32 => format!("({})", constant.bits as i32),
            Scalar::I64 if constant.bits as i64 == i64::MIN => format!("(-9223372036854775807{long} - 1{long})"),
            Scalar::I64 => format!("({}{long})", constant.bits as i64),
            _ => format!("(({name}){})", constant.bits as i64),
        }
    }

    pub(super) fn bitcast(&self, to: Scalar, value: &str) -> String {
        let name = self.type_name(to);
        if self.metal() { format!("as_type<{name}>({value})") } else { format!("__builtin_bit_cast({name}, {value})") }
    }
}
