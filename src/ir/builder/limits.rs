//! How large values can be, so that indices need not be compared.

use super::Builder;
use crate::ir::*;

impl Builder {
    /// The largest value a `U32` value can have, as far as it follows from how
    /// it is computed.
    pub fn maximum(&self, value: ValueID) -> u32 {
        self.maximum_within(value, 8)
    }

    fn maximum_within(&self, value: ValueID, depth: u32) -> u32 {
        if let Some(maximum) = self.limits.get(&value) {
            return *maximum;
        }
        if depth == 0 || self.scalar(value) != Scalar::U32 {
            return u32::MAX;
        }
        let of = |v: ValueID| self.maximum_within(v, depth - 1);
        match self.definition(value) {
            Some(Op::Constant(constant)) => constant.bits as u32,
            Some(Op::Builtin(Builtin::LocalID(axis))) => self.kernel.workgroup[axis as usize] - 1,
            Some(Op::Builtin(Builtin::Lane)) => self.target.subgroup_size.max(1) - 1,
            Some(Op::Binary(op, a, b)) => match op {
                BinaryOp::Add => of(a).saturating_add(of(b)),
                BinaryOp::Mul => of(a).saturating_mul(of(b)),
                BinaryOp::Min | BinaryOp::And => of(a).min(of(b)),
                BinaryOp::Max => of(a).max(of(b)),
                // Every bit up to the highest one of both.
                BinaryOp::Or | BinaryOp::Xor => u32::MAX.checked_shr(of(a).max(of(b)).leading_zeros()).unwrap_or(0),
                BinaryOp::Shr | BinaryOp::Div => match self.constant_of(b) {
                    Some(c) if op == BinaryOp::Shr => of(a).wrapping_shr(c.bits as u32),
                    Some(c) => of(a).checked_div(c.bits as u32).unwrap_or(0),
                    None => of(a),
                },
                BinaryOp::Rem => of(a).min(of(b).max(1) - 1),
                BinaryOp::Shl => match self.constant_of(b) {
                    Some(c) => of(a).saturating_mul(1 << (c.bits as u32 & 31)),
                    None => u32::MAX,
                },
                _ => u32::MAX,
            },
            Some(Op::Select(_, a, b)) => of(a).max(of(b)),
            Some(Op::Cast(a)) => match self.scalar(a) {
                Scalar::Bool => 1,
                Scalar::U8 => u8::MAX.into(),
                Scalar::U16 => u16::MAX.into(),
                _ => u32::MAX,
            },
            _ => u32::MAX,
        }
    }

    /// Notes that `value` never exceeds `maximum`.
    pub fn limit(&mut self, value: ValueID, maximum: u32) {
        self.limits.insert(value, maximum);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{Expr, Flow, Global, Variable, View};
    use crate::precompile::Profile;

    /// What is known of indices, so that they need not be compared: `limits` are those of values.
    fn check(describe: impl Fn(&dyn Fn(ValueID, u32))) {
        let target = Profile::metal(false).target;
        let expect = |value: ValueID, limit: u32| {
            assert_eq!(Builder::with(|b| b.maximum(value)), limit);
        };
        Builder::build("limits", Stage::Compute, [1; 3], &target, || describe(&expect)).unwrap();
    }

    #[test]
    fn small_integers_and_loops_have_limits() {
        check(|expect| {
            let bytes = View::<u8>::parameter(Access::Read);
            expect(bytes.at(Global::id().x()).get().cast::<u32>().id(), 255);
            let ranges = [
                Flow::range::<u32>(0, 16),
                Flow::range::<u32>(3, 16).rev(),
                Flow::range::<u32>(0, 16).step_by(3),
                Flow::range::<u32>(0, 16).step_by(3).rev(),
            ];
            for range in ranges {
                Flow::for_each(range, |i: Expr<u32>| expect(i.id(), 15));
            }
            Flow::for_each(Flow::range::<u32>(0, Global::id().x()).rev(), |i| expect(i.id(), u32::MAX));
        });
    }
}
