//! Conversions between types.

use super::PTXWriter;
use crate::ir::*;

impl<'a> PTXWriter<'a> {
    pub(super) fn cast(&mut self, to: &str, scalar: Scalar, a: ValueID) {
        let from = self.kernel.scalar(a);
        let mut a = self.value(a);
        if from == Scalar::F16 {
            // It may have more digits until now.
            let (half, rounded) = (self.half_bits(&a), self.register("f"));
            self.line(format!("cvt.f32.f16 {rounded}, {half};"));
            a = rounded;
        }
        let (ty, of) = (Self::type_name(scalar), Self::type_name(from));
        match (from.is_float(), scalar.is_float()) {
            _ if from == Scalar::Bool => {
                let number = self.word_from_predicate(&a);
                match scalar.is_float() {
                    true => self.line(format!("cvt.rn.{ty}.u32 {to}, {number};")),
                    false if scalar.size() == 8 => self.line(format!("cvt.u64.u32 {to}, {number};")),
                    false => self.line(format!("mov.b32 {to}, {number};")),
                }
            }
            (true, true) => {
                match (from, scalar) {
                    (Scalar::F64, Scalar::F64) => self.line(format!("mov.f64 {to}, {a};")),
                    (Scalar::F64, _) => self.line(format!("cvt.rn.f32.f64 {to}, {a};")),
                    (_, Scalar::F64) => self.line(format!("cvt.f64.f32 {to}, {a};")),
                    _ => self.line(format!("mov.f32 {to}, {a};")),
                }
                self.round_to_half(to, scalar);
            }
            (false, true) => {
                self.line(format!("cvt.rn.{ty}.{of} {to}, {a};"));
                self.round_to_half(to, scalar);
            }
            (true, false) => self.saturate(to, scalar, from, &a),
            (false, false) => {
                match (from.size() == 8, scalar.size() == 8) {
                    (false, true) if from.is_signed() => self.line(format!("cvt.s64.s32 {to}, {a};")),
                    (false, true) => self.line(format!("cvt.u64.u32 {to}, {a};")),
                    (true, true) => self.line(format!("mov.b64 {to}, {a};")),
                    (true, false) => self.line(format!("cvt.u32.u64 {to}, {a};")),
                    (false, false) => self.line(format!("mov.b32 {to}, {a};")),
                }
                self.wrap(to, scalar);
            }
        }
    }

    /// Converts a float as Rust's `as`: beyond the limits it gives the limit,
    /// for NaN zero.
    fn saturate(&mut self, to: &str, scalar: Scalar, from: Scalar, a: &str) {
        // The instruction has the limits of 32 and 64 bits. Smaller types are
        // reached through 32.
        let is_small = scalar.size() < 4;
        let (ty, of) = (if is_small { "s32" } else { Self::type_name(scalar) }, Self::type_name(from));
        let zero = if scalar.size() == 8 { "0U" } else { "0" };
        let (number, converted) = (self.register("p"), self.register(Self::class(scalar)));
        self.line(format!("cvt.rzi.{ty}.{of} {converted}, {a};"));
        self.line(format!("setp.num.{of} {number}, {a}, {a};"));
        self.line(format!("selp.{} {to}, {converted}, {zero}, {number};", Self::untyped(scalar)));
        if is_small {
            let (low, high) = if scalar.is_signed() {
                (-(1i64 << (scalar.bits() - 1)), (1i64 << (scalar.bits() - 1)) - 1)
            } else {
                (0, (1i64 << scalar.bits()) - 1)
            };
            self.line(format!("max.s32 {to}, {to}, {low};"));
            self.line(format!("min.s32 {to}, {to}, {high};"));
        }
    }

    pub(super) fn bitcast(&mut self, to: &str, scalar: Scalar, a: ValueID) {
        let from = self.kernel.scalar(a);
        let a = self.value(a);
        match (from, scalar) {
            (Scalar::F16, Scalar::F16) => self.line(format!("mov.f32 {to}, {a};")),
            (Scalar::F16, _) => {
                let half = self.half_bits(&a);
                self.line(format!("cvt.u32.u16 {to}, {half};"));
                self.wrap(to, scalar);
            }
            (_, Scalar::F16) => {
                let half = self.register("h");
                self.line(format!("cvt.u16.u32 {half}, {a};"));
                self.line(format!("cvt.f32.f16 {to}, {half};"));
            }
            _ => {
                self.line(format!("mov.{} {to}, {a};", Self::untyped(scalar)));
                self.wrap(to, scalar);
            }
        }
    }

    /// A predicate as 0 or 1.
    pub(super) fn word_from_predicate(&mut self, predicate: &str) -> String {
        let number = self.register("r");
        self.line(format!("selp.b32 {number}, 1, 0, {predicate};"));
        number
    }

    /// An `f32` as the bits of the nearest half.
    pub(super) fn half_bits(&mut self, value: &str) -> String {
        let half = self.register("h");
        self.line(format!("cvt.rn.f16.f32 {half}, {value};"));
        half
    }

    /// Rounds an `f32` that stands for a half.
    fn round_to_half(&mut self, to: &str, scalar: Scalar) {
        if scalar == Scalar::F16 {
            let half = self.half_bits(to);
            self.line(format!("cvt.f32.f16 {to}, {half};"));
        }
    }

    /// Brings a 32-bit result back to the range of a smaller integer.
    pub(super) fn wrap(&mut self, to: &str, scalar: Scalar) {
        if !scalar.is_integer() || scalar.size() >= 4 {
            return;
        }
        let missing = 32 - scalar.bits();
        if scalar.is_signed() {
            self.line(format!("shl.b32 {to}, {to}, {missing};"));
            self.line(format!("shr.s32 {to}, {to}, {missing};"));
        } else {
            self.line(format!("and.b32 {to}, {to}, {};", u32::MAX >> missing));
        }
    }
}
