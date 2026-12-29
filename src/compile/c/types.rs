//! Types and constants.

use super::CWriter;
use crate::ir::*;

impl<'a> CWriter<'a> {
    pub(super) fn type_name(&self, scalar: Scalar) -> &'static str {
        self.dialect.type_name(scalar)
    }

    pub(super) fn literal(&self, constant: Constant) -> String {
        let (name, long) = (self.type_name(constant.scalar), self.dialect.long_suffix());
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
            return self.dialect.bitcast(constant.scalar, &bits);
        }
        match constant.scalar {
            Scalar::Bool => (constant.bits == 1).to_string(),
            Scalar::U32 => format!("{}u", constant.bits),
            Scalar::U64 => format!("{}u{long}", constant.bits),
            // C has no negative literals, and the positive number would not fit.
            Scalar::I32 if constant.bits as i32 == i32::MIN => "(-2147483647 - 1)".to_owned(),
            Scalar::I32 => format!("({})", constant.bits as i32),
            Scalar::I64 if constant.bits as i64 == i64::MIN => format!("(-9223372036854775807{long} - 1{long})"),
            Scalar::I64 => format!("({}{long})", constant.bits as i64),
            _ => format!("(({name}){})", constant.bits as i64),
        }
    }
}
