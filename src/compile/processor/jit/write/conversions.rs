//! From one type to another.

use super::library::Library;
use super::{CraneliftWriter, Width};
use crate::ir::*;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{InstBuilder, Value, types};

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    pub(super) fn cast(&mut self, width: Width, to: Scalar, a: ValueID) -> Vec<Value> {
        let from = self.kernel.scalar(a);
        let mut values = self.operand(width, a);
        if from == Scalar::F16 && !self.uses.is_rounded(a) {
            values = values.iter().map(|value| self.round_to_half(width, *value)).collect();
        }
        // Numbers with a sign become floats at once on every processor,
        // those without in eight steps on x86.
        let from = if from == Scalar::U32 && self.uses.is_below_sign(a, 4) { Scalar::I32 } else { from };
        // Nobody has to ask whether a number is one of the type, which takes some processors many steps.
        let is_known = matches!(from, Scalar::F16 | Scalar::F32)
            && to.is_integer()
            && to.size() <= 4
            && self.uses.fits(a, Scalar::I32)
            && self.uses.fits(a, to);
        if is_known {
            return values.into_iter().map(|value| self.cut_off(width, value)).collect();
        }
        self.convert(width, from, to, &values)
    }

    /// The integers that are left of numbers without their fractions, which have to fit into 32 bits with
    /// a sign.
    fn cut_off(&mut self, width: Width, value: Value) -> Value {
        if !cfg!(target_arch = "x86_64") {
            let ty = if width == Width::Vector { types::I32X4 } else { types::I32 };
            return self.b.ins().fcvt_to_sint_sat(ty, value);
        }
        if width == Width::Vector {
            return self.b.ins().x86_cvtt2dq(types::I32X4, value);
        }
        let vector = self.b.ins().scalar_to_vector(types::F32X4, value);
        let vector = self.b.ins().x86_cvtt2dq(types::I32X4, vector);
        self.b.ins().extractlane(vector, 0)
    }

    fn convert(&mut self, width: Width, from: Scalar, to: Scalar, a: &[Value]) -> Vec<Value> {
        // Halves are computed with as `f32`.
        if to == Scalar::F16 {
            if from == Scalar::F64 {
                let round = |this: &mut Self, a: &[Value]| this.call(Library::round_double as *const (), a, types::F32);
                return match width {
                    Width::Scalar => vec![round(self, a)],
                    Width::Vector => self.lane_by_lane(to, &[(from, a)], round),
                };
            }
            let single = self.convert(width, from, Scalar::F32, a);
            return single.into_iter().map(|value| self.round_to_half(width, value)).collect();
        }
        let from = if from == Scalar::F16 { Scalar::F32 } else { from };
        if from == to {
            return a.to_vec();
        }
        if width == Width::Scalar {
            return vec![self.convert_scalar(from, to, a[0])];
        }
        if from == Scalar::Bool {
            let one = self.splat_number(1);
            let numbers: Vec<_> = a.iter().map(|a| self.b.ins().band(*a, one)).collect();
            return self.convert(width, Scalar::U32, to, &numbers);
        }
        let are_integers = from.is_integer() && to.is_integer();
        match (Self::is_wide(from), Self::is_wide(to)) {
            (false, false) => a.iter().map(|a| self.convert_vector(from, to, *a)).collect(),
            (false, true) if are_integers => a.iter().flat_map(|a| self.widen(from.is_signed(), *a)).collect(),
            (true, false) if are_integers => {
                let narrowed = self.narrow(a);
                narrowed.into_iter().map(|vector| self.wrap(to, vector)).collect()
            }
            (true, true) if are_integers => a.to_vec(),
            _ => self.lane_by_lane(to, &[(from, a)], |this, a| this.convert_scalar(from, to, a[0])),
        }
    }

    fn convert_scalar(&mut self, from: Scalar, to: Scalar, a: Value) -> Value {
        let ty = Self::scalar_type(to);
        if from == Scalar::Bool {
            let number = self.b.ins().uextend(types::I32, a);
            return if to == Scalar::U32 { number } else { self.convert_scalar(Scalar::U32, to, number) };
        }
        match (from.is_float(), to.is_float()) {
            (true, true) if to == Scalar::F64 => self.b.ins().fpromote(ty, a),
            (true, true) => self.b.ins().fdemote(ty, a),
            (true, false) if to.is_signed() || to.size() < 4 => {
                let value = self.b.ins().fcvt_to_sint_sat(ty, a);
                self.saturate(Width::Scalar, to, value)
            }
            (true, false) => self.b.ins().fcvt_to_uint_sat(ty, a),
            (false, true) if from.is_signed() => self.b.ins().fcvt_from_sint(ty, a),
            (false, true) => self.b.ins().fcvt_from_uint(ty, a),
            (false, false) => match (Self::is_wide(from), Self::is_wide(to)) {
                (false, true) if from.is_signed() => self.b.ins().sextend(types::I64, a),
                (false, true) => self.b.ins().uextend(types::I64, a),
                (true, false) => {
                    let low = self.b.ins().ireduce(types::I32, a);
                    self.wrap(to, low)
                }
                (true, true) => a,
                (false, false) => self.wrap(to, a),
            },
        }
    }

    /// Between types of up to 32 bits.
    fn convert_vector(&mut self, from: Scalar, to: Scalar, a: Value) -> Value {
        match (from.is_float(), to.is_float()) {
            (true, false) if !to.is_signed() && to.size() == 4 => self.b.ins().fcvt_to_uint_sat(types::I32X4, a),
            (true, false) => {
                let value = self.b.ins().fcvt_to_sint_sat(types::I32X4, a);
                self.saturate(Width::Vector, to, value)
            }
            (false, true) if from.is_signed() => self.b.ins().fcvt_from_sint(types::F32X4, a),
            (false, true) => self.b.ins().fcvt_from_uint(types::F32X4, a),
            _ => self.wrap(to, a),
        }
    }

    /// Brings a 32-bit number to the nearest one of a smaller type.
    fn saturate(&mut self, width: Width, to: Scalar, value: Value) -> Value {
        if to.size() >= 4 {
            return value;
        }
        let (low, high) = if to.is_signed() {
            (-(1i64 << (to.bits() - 1)), (1i64 << (to.bits() - 1)) - 1)
        } else {
            (0, (1i64 << to.bits()) - 1)
        };
        let [low, high] = [low, high].map(|limit| {
            let limit = self.b.ins().iconst(types::I32, limit as u32 as i64);
            if width == Width::Vector { self.b.ins().splat(types::I32X4, limit) } else { limit }
        });
        let value = self.b.ins().smax(value, low);
        self.b.ins().smin(value, high)
    }

    /// The low halves of 64-bit lanes.
    pub(super) fn narrow(&mut self, row: &[Value]) -> Vec<Value> {
        let bytes = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27];
        let narrowed = row.chunks(2).map(|pair| {
            let both = self.shuffle_bytes(pair[0], pair[1], &bytes);
            self.retype(both, types::I32X4)
        });
        narrowed.collect()
    }

    /// The same bits as another type. A half is held as something else.
    pub(super) fn bitcast(&mut self, width: Width, from: Scalar, to: Scalar, value: Value) -> Value {
        match (from, to) {
            (Scalar::F16, _) => {
                let bits = self.word_from_half(width, value);
                self.wrap(to, bits)
            }
            (_, Scalar::F16) => {
                let bits = self.wrap(Scalar::U16, value);
                self.half_from_word(width, bits)
            }
            _ => {
                let ty = if width == Width::Vector { Self::vector_type(to) } else { Self::scalar_type(to) };
                let value = self.retype(value, ty);
                self.wrap(to, value)
            }
        }
    }

    pub(super) fn round_to_half(&mut self, width: Width, value: Value) -> Value {
        let bits = self.word_from_half(width, value);
        self.half_from_word(width, bits)
    }

    /// The bits of the half next to an `f32`, ties to even.
    pub(super) fn word_from_half(&mut self, width: Width, value: Value) -> Value {
        if width == Width::Vector {
            return self.words_from_halves(value);
        }
        let vector = self.b.ins().scalar_to_vector(types::F32X4, value);
        let vector = self.words_from_halves(vector);
        self.b.ins().extractlane(vector, 0)
    }

    /// A half as `f32`, from its bits.
    pub(super) fn half_from_word(&mut self, width: Width, bits: Value) -> Value {
        if width == Width::Vector {
            return self.halves_from_words(bits);
        }
        let vector = self.b.ins().scalar_to_vector(types::I32X4, bits);
        let vector = self.halves_from_words(vector);
        self.b.ins().extractlane(vector, 0)
    }

    fn halves_from_words(&mut self, bits: Value) -> Value {
        let magnitude_mask = self.splat_number(0x7fff);
        let magnitude = self.b.ins().band(bits, magnitude_mask);
        let sign = self.b.ins().bxor(bits, magnitude);
        let sign = self.b.ins().ishl_imm_s(sign, 16);
        // The exponent is 112 too small, also for subnormal halves.
        let shifted = self.b.ins().ishl_imm_s(magnitude, 13);
        let shifted = self.retype(shifted, types::F32X4);
        let factor = self.splat_number(0x7780_0000);
        let factor = self.retype(factor, types::F32X4);
        let scaled = self.b.ins().fmul(shifted, factor);
        let scaled = self.retype(scaled, types::I32X4);
        let largest = self.splat_number(0x7bff);
        let special = self.b.ins().icmp(IntCC::SignedGreaterThan, magnitude, largest);
        let exponent = self.splat_number(0x7f80_0000);
        let exponent = self.b.ins().band(special, exponent);
        let result = self.b.ins().bor(scaled, exponent);
        let result = self.b.ins().bor(result, sign);
        self.retype(result, types::F32X4)
    }

    fn words_from_halves(&mut self, value: Value) -> Value {
        let bits = self.retype(value, types::I32X4);
        let sign_mask = self.splat_number(0x8000_0000);
        let sign = self.b.ins().band(bits, sign_mask);
        let magnitude = self.b.ins().bxor(bits, sign);
        // Subnormal: adding 0.5 leaves the wanted bits at the end of the sum.
        let half = self.splat_number(0x3f00_0000);
        let half_float = self.retype(half, types::F32X4);
        let magnitude_float = self.retype(magnitude, types::F32X4);
        let sum = self.b.ins().fadd(magnitude_float, half_float);
        let sum = self.retype(sum, types::I32X4);
        let subnormal = self.b.ins().isub(sum, half);
        // Normal: the exponent gets smaller by 112, and the rest is rounded.
        let odd = self.b.ins().ushr_imm_s(magnitude, 13);
        let one = self.splat_number(1);
        let odd = self.b.ins().band(odd, one);
        let adjustment = self.splat_number(0xc800_0fff);
        let normal = self.b.ins().iadd(magnitude, adjustment);
        let normal = self.b.ins().iadd(normal, odd);
        let normal = self.b.ins().ushr_imm_s(normal, 13);
        let first_normal = self.splat_number(113 << 23);
        let is_subnormal = self.b.ins().icmp(IntCC::SignedLessThan, magnitude, first_normal);
        let finite = self.b.ins().bitselect(is_subnormal, subnormal, normal);
        let too_large = self.splat_number(0x4780_0000);
        let is_finite = self.b.ins().icmp(IntCC::SignedLessThan, magnitude, too_large);
        let infinity = self.splat_number(0x7f80_0000);
        let is_nan = self.b.ins().icmp(IntCC::SignedGreaterThan, magnitude, infinity);
        // The upper bits of a NaN are kept. If they are zero it needs another.
        let half_infinity = self.splat_number(0x7c00);
        let payload = self.b.ins().ushr_imm_s(magnitude, 13);
        let mantissa = self.splat_number(0x03ff);
        let payload = self.b.ins().band(payload, mantissa);
        let (quiet, zero) = (self.splat_number(0x0200), self.splat_number(0));
        let is_empty = self.b.ins().icmp(IntCC::Equal, payload, zero);
        let payload = self.b.ins().bitselect(is_empty, quiet, payload);
        let nan = self.b.ins().bor(half_infinity, payload);
        let special = self.b.ins().bitselect(is_nan, nan, half_infinity);
        let result = self.b.ins().bitselect(is_finite, finite, special);
        let sign = self.b.ins().ushr_imm_s(sign, 16);
        self.b.ins().bor(result, sign)
    }
}
