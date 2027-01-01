use super::{Class, Writer};
use crate::ir::{BinaryOp, Scalar, UnaryOp, Value};

impl Writer<'_> {
    /// Brings a small integer that was computed with 32 bits back to its type.
    pub(super) fn wrap(&mut self, to: &str, scalar: Scalar) {
        let small = match scalar {
            Scalar::U8 => "u32.u8",
            Scalar::U16 => "u32.u16",
            Scalar::I8 => "s32.s8",
            Scalar::I16 => "s32.s16",
            _ => return,
        };
        self.line(format!("cvt.{small} {to}, {to};"));
    }

    /// An integer with zeros above its bits, for instructions that look at them.
    fn zero_extended(&mut self, a: Value) -> String {
        let (scalar, a) = (self.kernel.scalar(a), Self::value(a));
        if !scalar.is_signed() || scalar.bytes() >= 4 {
            return a;
        }
        let extended = self.register(Class::Word);
        self.line(format!("cvt.u32.u{} {extended}, {a};", scalar.bits()));
        extended
    }

    pub(super) fn unary(&mut self, to: &str, op: UnaryOp, a: Value) {
        let scalar = self.kernel.scalar(a);
        let (name, kind, class) = (Self::value(a), Self::kind(scalar), Class::of(scalar));
        let bits = class.bits();
        match op {
            UnaryOp::Neg if scalar.is_float() => self.line(format!("neg.{kind} {to}, {name};")),
            // (`neg` and `abs` leave open what they make of the least number.)
            UnaryOp::Neg => self.line(format!("sub.{kind} {to}, 0, {name};")),
            UnaryOp::Not => self.line(format!("not.{bits} {to}, {name};")),
            UnaryOp::Abs if scalar.is_float() => self.line(format!("abs.{kind} {to}, {name};")),
            UnaryOp::Abs => {
                self.line(format!("sub.{kind} {to}, 0, {name};"));
                self.line(format!("max.{kind} {to}, {to}, {name};"));
            }
            UnaryOp::Sqrt => self.line(format!("sqrt.rn.{kind} {to}, {name};")),
            UnaryOp::Floor => self.line(format!("cvt.rmi.{kind}.{kind} {to}, {name};")),
            UnaryOp::Ceil => self.line(format!("cvt.rpi.{kind}.{kind} {to}, {name};")),
            UnaryOp::Trunc => self.line(format!("cvt.rzi.{kind}.{kind} {to}, {name};")),
            UnaryOp::RoundEven => self.line(format!("cvt.rni.{kind}.{kind} {to}, {name};")),
            UnaryOp::CountOnes | UnaryOp::LeadingZeros | UnaryOp::TrailingZeros => self.count(to, op, a),
        }
        self.wrap(to, scalar);
    }

    /// Counts bits. The instructions give 32 bits, whatever they count in.
    fn count(&mut self, to: &str, op: UnaryOp, a: Value) {
        let scalar = self.kernel.scalar(a);
        let (class, width) = (Class::of(scalar), scalar.bits());
        let (mut from, bits) = (self.zero_extended(a), class.bits());
        if op == UnaryOp::TrailingZeros {
            let reversed = self.register(class);
            if width < 32 {
                // A one above the bits, which is found where they are all zero.
                self.line(format!("or.b32 {reversed}, {from}, {};", 1u32 << width));
                from = reversed.clone();
            }
            self.line(format!("brev.{bits} {reversed}, {from};"));
            from = reversed;
        }
        let name = if op == UnaryOp::CountOnes { "popc" } else { "clz" };
        let count = self.register(Class::Word);
        self.line(format!("{name}.{bits} {count}, {from};"));
        if op == UnaryOp::LeadingZeros && width < 32 {
            self.line(format!("sub.u32 {count}, {count}, {};", 32 - width));
        }
        match class {
            Class::Long => self.line(format!("cvt.u64.u32 {to}, {count};")),
            _ => self.line(format!("mov.b32 {to}, {count};")),
        }
    }

    pub(super) fn binary(&mut self, to: &str, op: BinaryOp, a: Value, b: Value) {
        let scalar = self.kernel.scalar(a);
        let (kind, bits, float) = (Self::kind(scalar), Self::bits(scalar), scalar.is_float());
        // With a rounding named, nothing is fused.
        let rounding = if float { ".rn" } else { "" };
        let name = match op {
            BinaryOp::Add => format!("add{rounding}.{kind}"),
            BinaryOp::Sub => format!("sub{rounding}.{kind}"),
            BinaryOp::Mul if float => format!("mul.rn.{kind}"),
            BinaryOp::Mul => format!("mul.lo.{kind}"),
            BinaryOp::Div if float => format!("div.rn.{kind}"),
            BinaryOp::Div | BinaryOp::Rem => return self.divide(to, op == BinaryOp::Rem, a, b),
            BinaryOp::And => format!("and.{bits}"),
            BinaryOp::Or => format!("or.{bits}"),
            BinaryOp::Xor => format!("xor.{bits}"),
            BinaryOp::Shl | BinaryOp::Shr => return self.shift(to, op, a, b),
            BinaryOp::Min | BinaryOp::Max if float => return self.extreme(to, op, a, b),
            BinaryOp::Min => format!("min.{kind}"),
            BinaryOp::Max => format!("max.{kind}"),
            BinaryOp::Eq | BinaryOp::Ne if scalar == Scalar::Bool => {
                self.line(format!("xor.pred {to}, {}, {};", Self::value(a), Self::value(b)));
                if op == BinaryOp::Eq {
                    self.line(format!("not.pred {to}, {to};"));
                }
                return;
            }
            BinaryOp::Eq => format!("setp.eq.{kind}"),
            // (`ne` is false for a NaN.)
            BinaryOp::Ne if float => format!("setp.neu.{kind}"),
            BinaryOp::Ne => format!("setp.ne.{kind}"),
            BinaryOp::Lt => format!("setp.lt.{kind}"),
            BinaryOp::Le => format!("setp.le.{kind}"),
        };
        self.line(format!("{name} {to}, {}, {};", Self::value(a), Self::value(b)));
        if !op.is_comparison() {
            self.wrap(to, scalar);
        }
    }

    /// The size of an integer without its sign, as an unsigned one: that of the
    /// least number has no other place.
    fn magnitude(&mut self, a: Value) -> String {
        let (scalar, a) = (self.kernel.scalar(a), Self::value(a));
        if !scalar.is_signed() {
            return a;
        }
        let (kind, size) = (Self::kind(scalar), self.register(Class::of(scalar)));
        self.line(format!("sub.{kind} {size}, 0, {a};"));
        self.line(format!("max.{kind} {size}, {size}, {a};"));
        size
    }

    /// The quotient or the remainder of two integers.
    ///
    /// The instructions leave open what they give for a divisor of zero, for the
    /// least number by -1, and which sign a remainder has. So sizes without signs
    /// are divided, and nothing is divided by zero but zero by one.
    fn divide(&mut self, to: &str, remainder: bool, a: Value, b: Value) {
        let scalar = self.kernel.scalar(a);
        let (kind, unsigned, class) = (Self::kind(scalar), Self::kind(scalar.unsigned()), Class::of(scalar));
        let (bits, zero) = (class.bits(), self.register(Class::Predicate));
        let (dividend, divisor) = (self.magnitude(a), self.magnitude(b));
        let [above, below] = std::array::from_fn(|_| self.register(class));
        self.line(format!("setp.eq.{kind} {zero}, {}, 0;", Self::value(b)));
        self.line(format!("selp.{bits} {above}, 0, {dividend}, {zero};"));
        self.line(format!("selp.{bits} {below}, 1, {divisor}, {zero};"));
        let name = if remainder { "rem" } else { "div" };
        self.line(format!("{name}.{unsigned} {to}, {above}, {below};"));
        if scalar.is_signed() {
            // A remainder has the sign of the dividend, a quotient that of both.
            let (sign, negative, other) = (self.register(class), self.register(Class::Predicate), self.register(class));
            match remainder {
                true => self.line(format!("mov.{bits} {sign}, {};", Self::value(a))),
                false => self.line(format!("xor.{bits} {sign}, {}, {};", Self::value(a), Self::value(b))),
            }
            self.line(format!("setp.lt.{kind} {negative}, {sign}, 0;"));
            self.line(format!("sub.{kind} {other}, 0, {to};"));
            self.line(format!("selp.{bits} {to}, {other}, {to}, {negative};"));
        }
        self.wrap(to, scalar);
    }

    fn shift(&mut self, to: &str, op: BinaryOp, a: Value, b: Value) {
        let scalar = self.kernel.scalar(a);
        let distance = self.register(Class::Word);
        // The distance is a number of 32 bits, and beyond the width everything is
        // shifted out.
        match Class::of(scalar) {
            Class::Long => self.line(format!("cvt.u32.u64 {distance}, {};", Self::value(b))),
            _ => self.line(format!("mov.b32 {distance}, {};", Self::value(b))),
        }
        self.line(format!("and.b32 {distance}, {distance}, {};", scalar.bits() - 1));
        let name = match op {
            BinaryOp::Shl => format!("shl.{}", Self::bits(scalar)),
            _ => format!("shr.{}", Self::kind(scalar)),
        };
        self.line(format!("{name} {to}, {}, {distance};", Self::value(a)));
        self.wrap(to, scalar);
    }

    /// The lesser or the greater one of two floats. (`min` and `max` leave open
    /// which of two zeros comes out.)
    fn extreme(&mut self, to: &str, op: BinaryOp, a: Value, b: Value) {
        let scalar = self.kernel.scalar(a);
        let (kind, bits) = (Self::kind(scalar), Self::bits(scalar));
        let (a, b) = (Self::value(a), Self::value(b));
        let (nan, second) = (self.register(Class::Predicate), self.register(Class::Predicate));
        let order = if op == BinaryOp::Min { "lt" } else { "gt" };
        self.line(format!("setp.nan.{kind} {nan}, {a}, {a};"));
        self.line(format!("setp.{order}.or.{kind} {second}, {b}, {a}, {nan};"));
        self.line(format!("selp.{bits} {to}, {b}, {a}, {second};"));
    }

    pub(super) fn select(&mut self, to: &str, scalar: Scalar, condition: Value, a: Value, b: Value) {
        let [condition, a, b] = [condition, a, b].map(Self::value);
        if scalar != Scalar::Bool {
            return self.line(format!("selp.{} {to}, {a}, {b}, {condition};", Self::bits(scalar)));
        }
        let (first, second) = (self.register(Class::Predicate), self.register(Class::Predicate));
        self.line(format!("and.pred {first}, {condition}, {a};"));
        self.line(format!("not.pred {second}, {condition};"));
        self.line(format!("and.pred {second}, {second}, {b};"));
        self.line(format!("or.pred {to}, {first}, {second};"));
    }

    pub(super) fn cast(&mut self, to: &str, a: Value, scalar: Scalar) {
        let (from, a) = (self.kernel.scalar(a), Self::value(a));
        let (kind, of) = (Self::kind(scalar), Self::kind(from));
        match (from.is_float(), scalar.is_float()) {
            _ if from == Scalar::Bool => {
                let number = self.register(Class::Word);
                self.line(format!("selp.b32 {number}, 1, 0, {a};"));
                match scalar.is_float() {
                    true => self.line(format!("cvt.rn.{kind}.u32 {to}, {number};")),
                    false => self.line(format!("cvt.{kind}.u32 {to}, {number};")),
                }
            }
            (true, false) => self.saturate(to, scalar, from, &a),
            (true, true) if from == scalar => self.line(format!("mov.{} {to}, {a};", Self::bits(scalar))),
            (true, true) if from == Scalar::F32 => self.line(format!("cvt.f64.f32 {to}, {a};")),
            (_, true) => self.line(format!("cvt.rn.{kind}.{of} {to}, {a};")),
            (false, false) => {
                // Numbers are extended by the sign of what they were.
                match (Class::of(from), Class::of(scalar)) {
                    (Class::Word, Class::Long) if from.is_signed() => self.line(format!("cvt.s64.s32 {to}, {a};")),
                    (Class::Word, Class::Long) => self.line(format!("cvt.u64.u32 {to}, {a};")),
                    (Class::Long, Class::Word) => self.line(format!("cvt.u32.u64 {to}, {a};")),
                    (_, class) => self.line(format!("mov.{} {to}, {a};", class.bits())),
                }
                self.wrap(to, scalar);
            }
        }
    }

    /// A float as an integer, as Rust's `as`.
    ///
    /// The instruction gives the limits of 32 and 64 bits for what is beyond them,
    /// and leaves small integers and NaN to others. (ZLUDA forgets the limits where
    /// its compiler knows the number.) So all of that is written out.
    fn saturate(&mut self, to: &str, scalar: Scalar, from: Scalar, a: &str) {
        let (kind, of, bits) = (Self::kind(scalar), Self::kind(from), Self::bits(scalar));
        let sign = scalar.is_signed() as u32;
        // Powers of two, which every float type has exactly.
        let limit = 2f64.powi((scalar.bits() - sign) as i32);
        let literal = |number: f64| match from {
            Scalar::F32 => format!("0f{:08x}", (number as f32).to_bits()),
            _ => format!("0d{:016x}", number.to_bits()),
        };
        let (nan, beyond) = (self.register(Class::Predicate), self.register(Class::Predicate));
        let above = self.register(Class::of(from));
        self.line(format!("setp.nan.{of} {nan}, {a}, {a};"));
        self.line(format!("setp.ge.{of} {beyond}, {a}, {};", literal(limit)));
        self.line(format!("max.{of} {above}, {a}, {};", literal(-limit * sign as f64)));
        self.line(format!("cvt.rzi.{kind}.{of} {to}, {above};"));
        self.line(format!("selp.{bits} {to}, {:#x}, {to}, {beyond};", scalar.mask() >> sign));
        self.line(format!("selp.{bits} {to}, 0, {to}, {nan};"));
    }
}
