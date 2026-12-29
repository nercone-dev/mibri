//! From one type to another.

use super::RustWriter;
use super::function::LaneFunction;
use crate::ir::*;

impl<'a> RustWriter<'a> {
    const ROUND: LaneFunction = LaneFunction::Named("Half::round");

    pub(super) fn cast(&self, is_row: bool, to: Scalar, a: ValueID) -> String {
        let from = self.kernel.scalar(a);
        let mut value = self.operand(is_row, a);
        let mut held = Self::lane_type(from);
        match from {
            Scalar::Bool if is_row => value = format!("{value}.map(|mask| mask & 1)"),
            Scalar::Bool => value = format!("({value} as u32)"),
            Scalar::F16 if !self.uses.is_rounded(a) => value = Self::ROUND.call(is_row, &[value]),
            // Numbers with a sign become floats at once on every processor,
            // those without in many steps on x86.
            Scalar::U32 if to.is_float() && self.uses.is_below_sign(a, 4) => {
                value = LaneFunction::Convert { from: held, to: "i32" }.call(is_row, &[value]);
                held = "i32";
            }
            _ => {}
        }
        // Nobody has to ask whether a number is one of the type, which takes some processors many steps.
        let is_inside = matches!(from, Scalar::F16 | Scalar::F32)
            && (matches!(to, Scalar::I8 | Scalar::U8 | Scalar::I16 | Scalar::U16 | Scalar::I32)
                || to == Scalar::U32 && self.uses.fits(a, Scalar::I32))
            && self.uses.fits(a, to);
        if is_inside {
            value = LaneFunction::Named("Word::to_i32_unchecked").call(is_row, &[value]);
            held = "i32";
        }
        match (from, to) {
            (Scalar::F16, Scalar::F16) => value,
            (Scalar::F64, Scalar::F16) => LaneFunction::Named("Half::round_double").call(is_row, &[value]),
            (_, Scalar::F16) => {
                let single = LaneFunction::Convert { from: held, to: "f32" }.call(is_row, &[value]);
                Self::ROUND.call(is_row, &[single])
            }
            _ => LaneFunction::Convert { from: held, to: Self::lane_type(to) }.call(is_row, &[value]),
        }
    }

    /// The same bits as another type. A half is held as something else.
    pub(super) fn bitcast(&self, is_row: bool, from: Scalar, to: Scalar, value: &str) -> String {
        let value = match from {
            Scalar::F16 => LaneFunction::Named("Half::to_word").call(is_row, &[value.to_owned()]),
            _ => value.to_owned(),
        };
        let bits = |scalar: Scalar| Self::lane_type(if scalar == Scalar::F16 { Scalar::U16 } else { scalar });
        let value = match (bits(from), bits(to)) {
            (from, to) if from == to => value,
            (_, to) if is_row => format!("{value}.reinterpret::<{to}>()"),
            (from, to) => format!("<{from} as Reinterpret<{to}>>::reinterpret({value})"),
        };
        if to == Scalar::F16 { LaneFunction::Named("Half::from_word").call(is_row, &[value]) } else { value }
    }
}
