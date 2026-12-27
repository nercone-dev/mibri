//! From one type to another.

use super::host::Host;
use super::{Emitter, Width};
use crate::ir::*;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{InstBuilder, Value, types};

impl<'a, 'b> Emitter<'a, 'b> {
    /// Halves, as bits in 32-bit lanes, to `f32`.
    pub(super) fn halves_to_floats(&mut self, bits: Value) -> Value {
        let number = |this: &mut Self, bits: u32| {
            let scalar = this.b.ins().iconst(types::I32, bits as i64);
            this.b.ins().splat(types::I32X4, scalar)
        };
        let magnitude_mask = number(self, 0x7fff);
        let magnitude = self.b.ins().band(bits, magnitude_mask);
        let sign = self.b.ins().bxor(bits, magnitude);
        let sign = self.b.ins().ishl_imm_s(sign, 16);
        // The exponent is 112 too small, also for subnormal halves.
        let shifted = self.b.ins().ishl_imm_s(magnitude, 13);
        let shifted = self.retype(shifted, types::F32X4);
        let factor = number(self, 0x7780_0000);
        let factor = self.retype(factor, types::F32X4);
        let scaled = self.b.ins().fmul(shifted, factor);
        let scaled = self.retype(scaled, types::I32X4);
        let largest = number(self, 0x7bff);
        let special = self.b.ins().icmp(IntCC::SignedGreaterThan, magnitude, largest);
        let exponent = number(self, 0x7f80_0000);
        let exponent = self.b.ins().band(special, exponent);
        let result = self.b.ins().bor(scaled, exponent);
        let result = self.b.ins().bor(result, sign);
        self.retype(result, types::F32X4)
    }

    /// `f32` to the bits of the nearest half, ties to even.
    pub(super) fn halves_from_floats(&mut self, value: Value) -> Value {
        let number = |this: &mut Self, bits: u32| {
            let scalar = this.b.ins().iconst(types::I32, bits as i64);
            this.b.ins().splat(types::I32X4, scalar)
        };
        let bits = self.retype(value, types::I32X4);
        let sign_mask = number(self, 0x8000_0000);
        let sign = self.b.ins().band(bits, sign_mask);
        let magnitude = self.b.ins().bxor(bits, sign);
        // Subnormal: adding 0.5 leaves the wanted bits at the end of the sum.
        let half = number(self, 0x3f00_0000);
        let half_float = self.retype(half, types::F32X4);
        let magnitude_float = self.retype(magnitude, types::F32X4);
        let sum = self.b.ins().fadd(magnitude_float, half_float);
        let sum = self.retype(sum, types::I32X4);
        let subnormal = self.b.ins().isub(sum, half);
        // Normal: the exponent gets smaller by 112, and the rest is rounded.
        let odd = self.b.ins().ushr_imm_s(magnitude, 13);
        let one = number(self, 1);
        let odd = self.b.ins().band(odd, one);
        let adjustment = number(self, 0xc800_0fff);
        let normal = self.b.ins().iadd(magnitude, adjustment);
        let normal = self.b.ins().iadd(normal, odd);
        let normal = self.b.ins().ushr_imm_s(normal, 13);
        let first_normal = number(self, 113 << 23);
        let is_subnormal = self.b.ins().icmp(IntCC::SignedLessThan, magnitude, first_normal);
        let finite = self.b.ins().bitselect(is_subnormal, subnormal, normal);
        let too_large = number(self, 0x4780_0000);
        let is_finite = self.b.ins().icmp(IntCC::SignedLessThan, magnitude, too_large);
        let infinity = number(self, 0x7f80_0000);
        let is_nan = self.b.ins().icmp(IntCC::SignedGreaterThan, magnitude, infinity);
        // The upper bits of a NaN are kept. If they are zero it needs another.
        let half_infinity = number(self, 0x7c00);
        let payload = self.b.ins().ushr_imm_s(magnitude, 13);
        let mantissa = number(self, 0x03ff);
        let payload = self.b.ins().band(payload, mantissa);
        let (quiet, zero) = (number(self, 0x0200), number(self, 0));
        let is_empty = self.b.ins().icmp(IntCC::Equal, payload, zero);
        let payload = self.b.ins().bitselect(is_empty, quiet, payload);
        let nan = self.b.ins().bor(half_infinity, payload);
        let special = self.b.ins().bitselect(is_nan, nan, half_infinity);
        let result = self.b.ins().bitselect(is_finite, finite, special);
        let sign = self.b.ins().ushr_imm_s(sign, 16);
        self.b.ins().bor(result, sign)
    }

    pub(super) fn scalar_from_half(&mut self, bits: Value) -> Value {
        let vector = self.b.ins().scalar_to_vector(types::I32X4, bits);
        let vector = self.halves_to_floats(vector);
        self.b.ins().extractlane(vector, 0)
    }

    pub(super) fn half_from_scalar(&mut self, value: Value) -> Value {
        let vector = self.b.ins().scalar_to_vector(types::F32X4, value);
        let vector = self.halves_from_floats(vector);
        self.b.ins().extractlane(vector, 0)
    }

    fn half_bits(&mut self, width: Width, value: Value) -> Value {
        if width == Width::Vector { self.halves_from_floats(value) } else { self.half_from_scalar(value) }
    }

    fn half_value(&mut self, width: Width, bits: Value) -> Value {
        if width == Width::Vector { self.halves_to_floats(bits) } else { self.scalar_from_half(bits) }
    }

    pub(super) fn round_half(&mut self, width: Width, value: Value) -> Value {
        let bits = self.half_bits(width, value);
        self.half_value(width, bits)
    }

    /// Whether a half is known to have no more digits than its type.
    pub(super) fn is_rounded(&self, id: ValueID) -> bool {
        let definition = self.definitions[id.0 as usize];
        let is_exact = |op: &Op| {
            // (Private variables and arrays hold what was computed.)
            matches!(op, Op::Constant(_) | Op::Argument(_) | Op::Load(_) | Op::LoadShared { .. })
                || matches!(op, Op::Cast(_) | Op::Bitcast(_))
        };
        definition.as_ref().is_some_and(is_exact)
    }

    pub(super) fn reinterpret(&mut self, width: Width, from: Scalar, to: Scalar, value: Value) -> Value {
        match (from, to) {
            (Scalar::F16, _) => {
                let bits = self.half_bits(width, value);
                self.wrap(to, bits)
            }
            (_, Scalar::F16) => {
                let bits = self.wrap(Scalar::U16, value);
                self.half_value(width, bits)
            }
            _ => {
                let ty = if width == Width::Vector { Self::vector_type(to) } else { Self::scalar_type(to) };
                let value = self.retype(value, ty);
                self.wrap(to, value)
            }
        }
    }

    pub(super) fn cast(&mut self, width: Width, from: Scalar, to: Scalar, a: &[Value]) -> Vec<Value> {
        // Halves are computed with as `f32`.
        if to == Scalar::F16 {
            if from == Scalar::F64 {
                let round = Host::round_double as *const () as usize;
                return match width {
                    Width::Scalar => vec![self.call_host(round, a, types::F32)],
                    Width::Vector => {
                        self.lane_by_lane(to, &[(from, a)], |this, a| this.call_host(round, a, types::F32))
                    }
                };
            }
            let single = self.cast(width, from, Scalar::F32, a);
            return single.into_iter().map(|value| self.round_half(width, value)).collect();
        }
        let from = if from == Scalar::F16 { Scalar::F32 } else { from };
        if from == to {
            return a.to_vec();
        }
        if width == Width::Scalar {
            return vec![self.cast_scalar(from, to, a[0])];
        }
        if from == Scalar::Bool {
            let one = self.b.ins().iconst(types::I32, 1);
            let one = self.b.ins().splat(types::I32X4, one);
            let numbers: Vec<_> = a.iter().map(|a| self.b.ins().band(*a, one)).collect();
            return self.cast(width, Scalar::U32, to, &numbers);
        }
        match (Self::is_wide(from), Self::is_wide(to)) {
            (false, false) => a.iter().map(|a| self.cast_part(from, to, *a)).collect(),
            (false, true) if from.is_integer() && to.is_integer() => a
                .iter()
                .flat_map(|a| {
                    if from.is_signed() {
                        [self.b.ins().swiden_low(*a), self.b.ins().swiden_high(*a)]
                    } else {
                        [self.b.ins().uwiden_low(*a), self.b.ins().uwiden_high(*a)]
                    }
                })
                .collect(),
            (true, false) if from.is_integer() && to.is_integer() => {
                let narrowed = self.narrow(a);
                narrowed.into_iter().map(|part| self.wrap(to, part)).collect()
            }
            (true, true) if from.is_integer() && to.is_integer() => a.to_vec(),
            _ => self.lane_by_lane(to, &[(from, a)], |this, a| this.cast_scalar(from, to, a[0])),
        }
    }

    /// Between types of up to 32 bits.
    fn cast_part(&mut self, from: Scalar, to: Scalar, a: Value) -> Value {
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

    fn cast_scalar(&mut self, from: Scalar, to: Scalar, a: Value) -> Value {
        let ty = Self::scalar_type(to);
        if from == Scalar::Bool {
            let number = self.b.ins().uextend(types::I32, a);
            return if to == Scalar::U32 { number } else { self.cast_scalar(Scalar::U32, to, number) };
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
}
