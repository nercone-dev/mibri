//! Conversions between types.

use super::grammar::{GlslStd450Op as GLOp, Op as Code};
use super::{ID, SPIRVWriter};
use crate::ir::*;

impl<'a> SPIRVWriter<'a> {
    pub(super) fn cast(&mut self, from: Scalar, to: Scalar, a: ID) -> ID {
        let ty = self.scalar_type(to);
        if from == Scalar::Bool {
            let (one, zero) = if to.is_float() {
                (self.float(to, 1.0), self.float(to, 0.0))
            } else {
                (self.integer(to, 1), self.integer(to, 0))
            };
            return self.result(Code::Select, ty, &[a, one, zero]);
        }
        if self.held(Scalar::F16) == Scalar::F32 {
            // Halves have more digits here until they are converted.
            if from == Scalar::F16 {
                let single = self.round_to_half(a);
                return if to == Scalar::F32 { single } else { self.cast(Scalar::F32, to, single) };
            }
            if to == Scalar::F16 {
                let single = if from == Scalar::F32 { a } else { self.cast(from, Scalar::F32, a) };
                return self.round_to_half(single);
            }
        }
        match (from.is_float(), to.is_float()) {
            (true, true) => self.convert_float(from, to, a),
            (false, true) if from.is_signed() => self.result(Code::ConvertSToF, ty, &[a]),
            (false, true) => self.result(Code::ConvertUToF, ty, &[a]),
            (true, false) if from == Scalar::F16 => {
                let single = self.convert_float(from, Scalar::F32, a);
                self.cast(Scalar::F32, to, single)
            }
            (true, false) => self.saturate(from, to, a),
            (false, false) if from.size() == to.size() => a,
            (false, false) if from.is_signed() => self.result(Code::SConvert, ty, &[a]),
            (false, false) => self.result(Code::UConvert, ty, &[a]),
        }
    }

    /// Converts a float as Rust's `as`: beyond the limits it gives the limit,
    /// for NaN zero. The instruction itself is undefined there.
    fn saturate(&mut self, from: Scalar, to: Scalar, a: ID) -> ID {
        let (ty, float) = (self.scalar_type(to), self.scalar_type(from));
        let (low, high) = if to.is_signed() {
            (-(1i128 << (to.bits() - 1)), (1i128 << (to.bits() - 1)) - 1)
        } else {
            (0, (1i128 << to.bits()) - 1)
        };
        // The first float beyond the limit, and the last one before.
        let beyond = (high + 1) as f64;
        let digits = if from == Scalar::F64 { 53 } else { 24 };
        let last = if to.bits() > digits { beyond - beyond / 2f64.powi(digits as i32) } else { high as f64 };
        let (least, last) = (self.float(from, low as f64), self.float(from, last));
        let bounded = self.library_call(GLOp::NMax, float, &[a, least]);
        let bounded = self.library_call(GLOp::NMin, float, &[bounded, last]);
        let code = if to.is_signed() { Code::ConvertFToS } else { Code::ConvertFToU };
        let number = self.result(code, ty, &[bounded]);
        let (beyond, highest) = (self.float(from, beyond), self.integer(to, high));
        let too_large = self.compare(from, CompareOp::Ge, a, beyond);
        let number = self.result(Code::Select, ty, &[too_large, highest, number]);
        let (is_nan, zero) = (self.compare(from, CompareOp::Ne, a, a), self.integer(to, 0));
        self.result(Code::Select, ty, &[is_nan, zero, number])
    }

    pub(super) fn bitcast(&mut self, from: Scalar, to: Scalar, a: ID) -> ID {
        let (held_from, held_to) = (self.held(from), self.held(to));
        if held_from == held_to {
            return a;
        }
        let ty = self.scalar_type(to);
        if from == Scalar::F16 && held_from == Scalar::F32 {
            let word = self.word_from_half(a);
            return self.result(Code::UConvert, ty, &[word]);
        }
        if to == Scalar::F16 && held_to == Scalar::F32 {
            let word = self.scalar_type(Scalar::U32);
            let word = self.result(Code::UConvert, word, &[a]);
            return self.half_from_word(word);
        }
        self.result(Code::Bitcast, ty, &[a])
    }

    /// The low 16 bits of a word as a half.
    pub(super) fn half_from_word(&mut self, word: ID) -> ID {
        let pair = self.vector_type(Scalar::F32, 2);
        let float = self.scalar_type(Scalar::F32);
        let pair = self.library_call(GLOp::UnpackHalf2x16, pair, &[word]);
        let value = self.result(Code::CompositeExtract, float, &[pair, 0]);
        self.convert_float(Scalar::F32, Scalar::F16, value)
    }

    /// The bits of the nearest half in the low 16 of a word.
    pub(super) fn word_from_half(&mut self, value: ID) -> ID {
        let value = self.convert_float(Scalar::F16, Scalar::F32, value);
        let (pair, zero) = (self.vector_type(Scalar::F32, 2), self.float(Scalar::F32, 0.0));
        let pair = self.result(Code::CompositeConstruct, pair, &[value, zero]);
        let word = self.scalar_type(Scalar::U32);
        self.library_call(GLOp::PackHalf2x16, word, &[pair])
    }

    /// The nearest half of an `f32` that stands for one.
    fn round_to_half(&mut self, value: ID) -> ID {
        let word = self.word_from_half(value);
        self.half_from_word(word)
    }

    /// Converts between float types as they are held.
    pub(super) fn convert_float(&mut self, from: Scalar, to: Scalar, value: ID) -> ID {
        if self.held(from) == self.held(to) {
            return value;
        }
        let ty = self.scalar_type(to);
        self.result(Code::FConvert, ty, &[value])
    }
}
