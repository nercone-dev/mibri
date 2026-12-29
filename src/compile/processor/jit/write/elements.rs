//! Elements on their way between memory and vectors. Those of small types have fewer bits in
//! memory than the lanes that hold them, and halves are held as `f32`.

use super::{CraneliftWriter, Width};
use crate::ir::*;
use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Value, types};

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    pub(super) fn flags() -> MemFlagsData {
        MemFlagsData::new().with_notrap()
    }

    pub(super) fn load_element(&mut self, scalar: Scalar, place: Value) -> Value {
        let held = self.load_word(scalar, place);
        if scalar == Scalar::F16 { self.half_from_word(Width::Scalar, held) } else { held }
    }

    pub(super) fn store_element(&mut self, scalar: Scalar, value: Value, place: Value) {
        let value = if scalar == Scalar::F16 { self.word_from_half(Width::Scalar, value) } else { value };
        self.store_word(scalar, value, place);
    }

    /// Loads an element as [`scalar_type`](Self::scalar_type) says, but halves as their
    /// bits in 32. Of a `bool` one bit counts: shared memory that nobody wrote
    /// to can hold any byte, and all of the bits of a mask have to be equal.
    fn load_word(&mut self, scalar: Scalar, place: Value) -> Value {
        let flags = Self::flags();
        match scalar {
            Scalar::Bool => {
                let byte = self.b.ins().load(types::I8, flags, place, 0);
                self.b.ins().band_imm_s(byte, 1)
            }
            Scalar::I8 => self.b.ins().sload8(types::I32, flags, place, 0),
            Scalar::U8 => self.b.ins().uload8(types::I32, flags, place, 0),
            Scalar::I16 => self.b.ins().sload16(types::I32, flags, place, 0),
            Scalar::U16 | Scalar::F16 => self.b.ins().uload16(types::I32, flags, place, 0),
            _ => self.b.ins().load(Self::scalar_type(scalar), flags, place, 0),
        }
    }

    fn store_word(&mut self, scalar: Scalar, value: Value, place: Value) {
        let flags = Self::flags();
        match scalar.size() {
            1 if scalar != Scalar::Bool => self.b.ins().istore8(flags, value, place, 0),
            2 => self.b.ins().istore16(flags, value, place, 0),
            _ => self.b.ins().store(flags, value, place, 0),
        };
    }

    /// A row of the elements in these places, one for each lane.
    pub(super) fn load_lanes(&mut self, scalar: Scalar, places: &[Value]) -> Vec<Value> {
        let lanes = places.iter().map(|place| {
            if scalar == Scalar::Bool {
                let byte = self.b.ins().uload8(types::I32, Self::flags(), *place, 0);
                let bit = self.b.ins().band_imm_s(byte, 1);
                return self.b.ins().ineg(bit);
            }
            self.load_word(scalar, *place)
        });
        let lanes: Vec<_> = lanes.collect();
        if scalar == Scalar::F16 {
            let bits = self.gather(Scalar::U32, &lanes);
            return bits.into_iter().map(|vector| self.half_from_word(Width::Vector, vector)).collect();
        }
        self.gather(scalar, &lanes)
    }

    pub(super) fn store_lanes(&mut self, scalar: Scalar, row: &[Value], places: &[Value]) {
        let row = self.stored(scalar, row);
        let held = if scalar == Scalar::F16 { Scalar::U16 } else { scalar };
        for (lane, place) in (0..).zip(places) {
            let value = self.lane(held, &row, lane);
            if scalar == Scalar::Bool {
                let bit = self.b.ins().band_imm_s(value, 1);
                self.b.ins().istore8(Self::flags(), bit, *place, 0);
            } else {
                self.store_word(held, value, *place);
            }
        }
    }

    /// Halves as their bits, everything else as it is.
    fn stored(&mut self, scalar: Scalar, row: &[Value]) -> Vec<Value> {
        if scalar == Scalar::F16 {
            row.iter().map(|vector| self.word_from_half(Width::Vector, *vector)).collect()
        } else {
            row.to_vec()
        }
    }

    /// A row of neighbouring elements.
    pub(super) fn load_row(&mut self, scalar: Scalar, place: Value) -> Vec<Value> {
        let flags = Self::flags();
        match scalar {
            Scalar::Bool => {
                let places = self.strided_places(place, 1);
                self.load_lanes(scalar, &places)
            }
            Scalar::I8 | Scalar::U8 => self.load_bytes(scalar.is_signed(), place),
            Scalar::I16 | Scalar::U16 | Scalar::F16 => {
                let vectors = (0..self.lanes as i32 / 4).map(|vector| match scalar {
                    Scalar::I16 => self.b.ins().sload16x4(flags, place, vector * 8),
                    Scalar::U16 => self.b.ins().uload16x4(flags, place, vector * 8),
                    _ => {
                        let bits = self.b.ins().uload16x4(flags, place, vector * 8);
                        self.half_from_word(Width::Vector, bits)
                    }
                });
                vectors.collect()
            }
            _ => self.load_vectors(scalar, place),
        }
    }

    /// A row that is in memory as it is held.
    pub(super) fn load_vectors(&mut self, scalar: Scalar, place: Value) -> Vec<Value> {
        let ty = Self::vector_type(scalar);
        let vectors = 0..self.vectors_in_row(scalar) as i32;
        vectors.map(|vector| self.b.ins().load(ty, Self::flags(), place, vector * 16)).collect()
    }

    pub(super) fn store_vectors(&mut self, row: &[Value], place: Value) {
        for (vector, value) in (0..).zip(row) {
            self.b.ins().store(Self::flags(), *value, place, vector * 16);
        }
    }

    /// A row of neighbouring numbers of 8 bits, up to eight with each load.
    fn load_bytes(&mut self, is_signed: bool, place: Value) -> Vec<Value> {
        // (Four lanes must not read eight bytes.)
        let has_pairs = self.lanes >= 8;
        let (at_once, ty) = if has_pairs { (types::I64, types::I64X2) } else { (types::I32, types::I32X4) };
        let mut row = Vec::new();
        for start in (0..self.lanes as i32).step_by(8) {
            let bytes = self.b.ins().load(at_once, Self::flags(), place, start);
            let bytes = self.b.ins().scalar_to_vector(ty, bytes);
            let bytes = self.retype(bytes, types::I8X16);
            let words = self.widen_low(is_signed, bytes);
            row.push(self.widen_low(is_signed, words));
            if has_pairs {
                row.push(self.widen_high(is_signed, words));
            }
        }
        row
    }

    pub(super) fn store_row(&mut self, scalar: Scalar, row: &[Value], place: Value) {
        if scalar == Scalar::Bool {
            let places = self.strided_places(place, 1);
            return self.store_lanes(scalar, row, &places);
        }
        let row = self.stored(scalar, row);
        if scalar.size() >= 4 {
            return self.store_vectors(&row, place);
        }
        // The values fit, so saturating changes none of them.
        let narrow = |this: &mut Self, low: Value, high: Value| {
            if scalar.is_signed() { this.b.ins().snarrow(low, high) } else { this.b.ins().unarrow(low, high) }
        };
        let mut offset = 0;
        for pair in row.chunks(2) {
            let mut numbers = narrow(self, pair[0], pair[pair.len() - 1]);
            if scalar.size() == 1 {
                numbers = narrow(self, numbers, numbers);
            }
            let bytes = pair.len() as i32 * 4 * scalar.size() as i32;
            let lowest = match bytes {
                16 => None,
                8 => Some(types::I64X2),
                _ => Some(types::I32X4),
            };
            if let Some(ty) = lowest {
                let vector = self.retype(numbers, ty);
                numbers = self.b.ins().extractlane(vector, 0);
            }
            self.b.ins().store(Self::flags(), numbers, place, offset);
            offset += bytes;
        }
    }
}
