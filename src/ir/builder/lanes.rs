//! What a lane takes from another one.

use super::Builder;
use crate::ir::*;

impl Builder {
    /// The value of another lane. Targets move 32 bits at a time; other sizes
    /// are made of that.
    pub fn shuffle(&mut self, a: ValueID, lane: ValueID) -> ValueID {
        let scalar = self.scalar(a);
        match scalar {
            Scalar::Bool => {
                let (one, zero) = (self.u32(1), self.u32(0));
                let word = self.select(a, one, zero);
                let moved = self.emit(Scalar::U32, Op::Shuffle(word, lane));
                self.compare(CompareOp::Ne, moved, zero)
            }
            _ if scalar.size() == 4 => self.emit(scalar, Op::Shuffle(a, lane)),
            _ if scalar.size() == 8 => {
                let (low, high) = self.halves(a);
                let low = self.emit(Scalar::U32, Op::Shuffle(low, lane));
                let high = self.emit(Scalar::U32, Op::Shuffle(high, lane));
                let whole = self.join(low, high);
                self.bitcast(whole, scalar)
            }
            _ => {
                let raw = if scalar == Scalar::F16 { self.bitcast(a, Scalar::U16) } else { a };
                let narrow = self.scalar(raw);
                let word = self.cast(raw, Scalar::U32);
                let moved = self.emit(Scalar::U32, Op::Shuffle(word, lane));
                let raw = self.cast(moved, narrow);
                self.bitcast(raw, scalar)
            }
        }
    }

    /// The derivative in a fragment shader that runs inside a compute kernel,
    /// where four lanes hold a square of pixels: bit 0 of the lane is x, bit 1
    /// is y.
    pub(super) fn lane_derivative(&mut self, a: ValueID, bit: u32) -> ValueID {
        let scalar = self.scalar(a);
        if scalar == Scalar::F16 {
            // (Some targets keep more digits of a half than its neighbour sees.)
            let single = self.cast(a, Scalar::F32);
            let derivative = self.lane_derivative(single, bit);
            return self.cast(derivative, scalar);
        }
        let lane = self.emit(Scalar::U32, Op::Builtin(Builtin::Lane));
        let bit = self.u32(bit);
        let zero = self.u32(0);
        let neighbour = self.binary(BinaryOp::Xor, lane, bit);
        let other = self.shuffle(a, neighbour);
        let side = self.binary(BinaryOp::And, lane, bit);
        let first = self.compare(CompareOp::Eq, side, zero);
        // Not fused with a product: where both lanes have the same, the derivative is zero.
        let forward = self.emit(scalar, Op::Binary(BinaryOp::Sub, other, a));
        let backward = self.emit(scalar, Op::Binary(BinaryOp::Sub, a, other));
        self.select(first, forward, backward)
    }
}
