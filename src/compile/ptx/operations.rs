//! Operations that compute a value from others.

use super::PTXWriter;
use crate::ir::*;

impl<'a> PTXWriter<'a> {
    pub(super) fn assign(&mut self, id: ValueID, op: &Op) {
        let scalar = self.kernel.scalar(id);
        let to = format!("%v{}", id.0);
        match op {
            Op::Constant(_) => {}
            Op::Atomic { .. } | Op::CompareExchange { .. } => self.atomic(id, op),
            Op::Builtin(builtin) => {
                if *builtin == Builtin::Lane {
                    self.lanes.insert(id);
                }
                self.builtin(&to, *builtin);
            }
            Op::Argument(offset) => self.load("param", &format!("args+{offset}"), &to, scalar, ""),
            Op::Load(address) => {
                let (place, guard) = self.place(address);
                self.load("global", &place, &to, scalar, &guard);
            }
            Op::LoadLocal { id, index: None } => self.copy(scalar, &to, &format!("%l{}", id.0)),
            Op::LoadLocal { id, index: Some(index) } => {
                let place = self.element(&format!("l{}", id.0), *index, scalar);
                self.load("local", &place, &to, scalar, "");
            }
            Op::LoadShared { id, index } => {
                let place = self.element(&format!("s{}", id.0), *index, scalar);
                self.load("shared", &place, &to, scalar, "");
            }
            Op::Unary(op, a) => {
                let a = self.value(*a);
                self.unary(&to, scalar, *op, &a);
            }
            Op::Binary(op, a, b) => {
                let is_side = |value: &ValueID| self.constants[value.0 as usize].is_some_and(|c| c.bits < 4);
                if *op == BinaryOp::Xor && self.lanes.contains(a) && is_side(b) {
                    self.neighbours.insert(id);
                }
                self.binary(&to, scalar, *op, *a, *b);
            }
            Op::Compare(op, a, b) => {
                let of = self.kernel.scalar(*a);
                let name = match op {
                    CompareOp::Eq => "eq",
                    // A NaN is not equal to anything.
                    CompareOp::Ne if of.is_float() => "neu",
                    CompareOp::Ne => "ne",
                    CompareOp::Lt => "lt",
                    CompareOp::Le => "le",
                    CompareOp::Gt => "gt",
                    CompareOp::Ge => "ge",
                };
                let (a, b) = (self.value(*a), self.operand(*b));
                if of == Scalar::Bool {
                    self.line(format!("xor.pred {to}, {a}, {b};"));
                    if *op == CompareOp::Eq {
                        self.line(format!("not.pred {to}, {to};"));
                    }
                } else {
                    self.line(format!("setp.{name}.{} {to}, {a}, {b};", Self::held(of)));
                }
            }
            Op::Select(condition, a, b) => {
                let (condition, a, b) = (self.operand(*condition), self.operand(*a), self.operand(*b));
                if scalar == Scalar::Bool {
                    let (yes, no, other) = (self.register("p"), self.register("p"), self.register("p"));
                    self.line(format!("and.pred {yes}, {condition}, {a};"));
                    self.line(format!("not.pred {other}, {condition};"));
                    self.line(format!("and.pred {no}, {other}, {b};"));
                    self.line(format!("or.pred {to}, {yes}, {no};"));
                } else {
                    self.line(format!("selp.{} {to}, {a}, {b}, {condition};", Self::untyped(scalar)));
                }
            }
            Op::Fma(a, b, c) => {
                let [a, b, c] = [a, b, c].map(|v| self.value(*v));
                self.line(format!("fma.rn.{} {to}, {a}, {b}, {c};", Self::held(scalar)));
            }
            Op::Cast(a) => self.cast(&to, scalar, *a),
            Op::Bitcast(a) => self.reinterpret(&to, scalar, *a),
            Op::Dot4 { signed, a, b } => {
                let (a, b) = (self.value(*a), self.value(*b));
                let ty = if *signed { "s32" } else { "u32" };
                self.line(format!("dp4a.{ty}.{ty} {to}, {a}, {b}, 0;"));
            }
            Op::Shuffle(a, lane) => {
                let is_square = self.neighbours.contains(lane);
                let (a, lane, mut mask) = (self.value(*a), self.operand(*lane), self.members());
                if is_square {
                    mask = self.square(&mask);
                }
                self.line(format!("shfl.sync.idx.b32 {to}, {a}, {lane}, {}, {mask};", Self::LANES - 1));
            }
            Op::Any(a) | Op::All(a) => {
                let name = if matches!(op, Op::Any(_)) { "any" } else { "all" };
                let (a, mask) = (self.value(*a), self.members());
                self.line(format!("vote.sync.{name}.pred {to}, {a}, {mask};"));
            }
            Op::Subgroup(..) => unreachable!("reductions are made of shuffles for this target"),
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

    fn unary(&mut self, to: &str, scalar: Scalar, op: UnaryOp, a: &str) {
        let (ty, bits) = (Self::held(scalar), Self::untyped(scalar));
        let signed = if scalar.is_float() { ty } else { ["s32", "s64"][(scalar.size() == 8) as usize] };
        match op {
            UnaryOp::Neg => {
                self.line(format!("neg.{signed} {to}, {a};"));
                self.wrap(to, scalar);
            }
            UnaryOp::Not => {
                self.line(format!("not.{bits} {to}, {a};"));
                self.wrap(to, scalar);
            }
            UnaryOp::Abs if scalar.is_float() || scalar.is_signed() => {
                self.line(format!("abs.{ty} {to}, {a};"));
                self.wrap(to, scalar);
            }
            UnaryOp::Abs => self.line(format!("mov.{bits} {to}, {a};")),
            UnaryOp::Floor => self.line(format!("cvt.rmi.{ty}.{ty} {to}, {a};")),
            UnaryOp::Ceil => self.line(format!("cvt.rpi.{ty}.{ty} {to}, {a};")),
            UnaryOp::Round => self.line(format!("cvt.rni.{ty}.{ty} {to}, {a};")),
            UnaryOp::Trunc => self.line(format!("cvt.rzi.{ty}.{ty} {to}, {a};")),
            UnaryOp::Sqrt => self.line(format!("sqrt.rn.{ty} {to}, {a};")),
            UnaryOp::Rsqrt if scalar == Scalar::F64 => {
                self.line(format!("sqrt.rn.f64 {to}, {a};"));
                self.line(format!("rcp.rn.f64 {to}, {to};"));
            }
            UnaryOp::Rsqrt => self.line(format!("rsqrt.approx.f32 {to}, {a};")),
            UnaryOp::CountOnes => self.line(format!("popc.b32 {to}, {a};")),
            UnaryOp::LeadingZeros => self.line(format!("clz.b32 {to}, {a};")),
            UnaryOp::TrailingZeros => {
                let reversed = self.register("r");
                self.line(format!("brev.b32 {reversed}, {a};"));
                self.line(format!("clz.b32 {to}, {reversed};"));
            }
            UnaryOp::ReverseBits => self.line(format!("brev.b32 {to}, {a};")),
            UnaryOp::Exp
            | UnaryOp::Exp2
            | UnaryOp::Ln
            | UnaryOp::Log2
            | UnaryOp::Sin
            | UnaryOp::Cos
            | UnaryOp::Tanh => unreachable!("this target uses Mibri's own functions"),
            UnaryOp::DerivativeX | UnaryOp::DerivativeY => {
                unreachable!("derivatives of kernels are made of shuffles")
            }
        }
    }

    fn binary(&mut self, to: &str, scalar: Scalar, op: BinaryOp, a: ValueID, b: ValueID) {
        let (ty, bits, float) = (Self::held(scalar), Self::untyped(scalar), scalar.is_float());
        let (a, mut b) = (self.value(a), self.operand(b));
        if matches!(op, BinaryOp::Shl | BinaryOp::Shr) && scalar.size() == 8 {
            // Amounts are always 32-bit numbers.
            if b.starts_with('%') {
                let amount = self.register("r");
                self.line(format!("cvt.u32.u64 {amount}, {b};"));
                b = amount;
            } else {
                b = b.trim_end_matches('U').to_owned();
            }
        }
        let instruction = match op {
            // With a rounding mode nothing is contracted.
            BinaryOp::Add if float => format!("add.rn.{ty}"),
            BinaryOp::Sub if float => format!("sub.rn.{ty}"),
            BinaryOp::Mul if float => format!("mul.rn.{ty}"),
            BinaryOp::Div if float => format!("div.rn.{ty}"),
            BinaryOp::Add => format!("add.{ty}"),
            BinaryOp::Sub => format!("sub.{ty}"),
            BinaryOp::Mul => format!("mul.lo.{ty}"),
            BinaryOp::Div => format!("div.{ty}"),
            BinaryOp::Rem if !float => format!("rem.{ty}"),
            BinaryOp::Min => format!("min.{ty}"),
            BinaryOp::Max => format!("max.{ty}"),
            BinaryOp::And => format!("and.{bits}"),
            BinaryOp::Or => format!("or.{bits}"),
            BinaryOp::Xor => format!("xor.{bits}"),
            BinaryOp::Shl => format!("shl.{bits}"),
            BinaryOp::Shr => format!("shr.{ty}"),
            BinaryOp::MulHigh => format!("mul.hi.{ty}"),
            BinaryOp::Rem | BinaryOp::Atan2 => unreachable!("this target uses Mibri's own functions"),
        };
        self.line(format!("{instruction} {to}, {a}, {b};"));
        // The others stay in the range of their operands. (The minimum divided
        // by -1 does not, but the builder makes a negation of it.)
        if matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Shl) {
            self.wrap(to, scalar);
        }
    }
}
