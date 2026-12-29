//! The values of a kernel that is being changed.

use crate::ir::*;

/// What is known of each value, and new ones.
pub(crate) struct Values {
    pub(crate) scalars: Vec<Scalar>,
    pub(crate) definitions: Vec<Option<Op>>,
    /// Whether lanes may have different ones.
    varying: Vec<bool>,
}

impl Values {
    pub(crate) fn of(kernel: &Kernel, varying: Vec<bool>) -> Self {
        let mut definitions = vec![None; kernel.values.len()];
        Statement::walk(&kernel.body, &mut |statement| {
            if let Statement::Let(id, op) = statement {
                definitions[id.0 as usize] = Some(*op);
            }
        });
        Self { scalars: kernel.values.clone(), definitions, varying }
    }

    pub(crate) fn scalar(&self, id: ValueID) -> Scalar {
        self.scalars[id.0 as usize]
    }

    pub(crate) fn definition(&self, id: ValueID) -> Option<Op> {
        self.definitions[id.0 as usize]
    }

    pub(crate) fn constant_of(&self, id: ValueID) -> Option<Constant> {
        match self.definition(id) {
            Some(Op::Constant(constant)) => Some(constant),
            _ => None,
        }
    }

    /// An index as another number and a constant that is added to it. (Both have 32 bits and wrap.)
    /// `is_whole` says of which sums nobody may ask what they are made of.
    pub(super) fn split(&self, id: ValueID, is_whole: &dyn Fn(ValueID) -> bool) -> (ValueID, i64) {
        let number = |id: ValueID| self.constant_of(id).map(|constant| constant.bits as u32 as i32 as i64);
        let (mut id, mut sum) = (id, 0i64);
        loop {
            if is_whole(id) {
                return (id, sum);
            }
            let (base, constant) = match self.definition(id) {
                Some(Op::Binary(BinaryOp::Add, a, b)) => match (number(a), number(b)) {
                    (_, Some(constant)) => (a, constant),
                    (Some(constant), _) => (b, constant),
                    _ => return (id, sum),
                },
                Some(Op::Binary(BinaryOp::Sub, a, b)) if let Some(constant) = number(b) => (a, -constant),
                _ => return (id, sum),
            };
            let next = sum + constant;
            // (Otherwise the constants alone would wrap.)
            if next.abs() >= 1 << 31 || !self.scalar(id).is_integer32() {
                return (id, sum);
            }
            (id, sum) = (base, next);
        }
    }

    pub(crate) fn is_varying(&self, id: ValueID) -> bool {
        self.varying[id.0 as usize]
    }

    pub(crate) fn new_value(&mut self, scalar: Scalar, op: Option<Op>, varying: bool) -> ValueID {
        self.scalars.push(scalar);
        self.definitions.push(op);
        self.varying.push(varying);
        ValueID(self.scalars.len() as u32 - 1)
    }

    /// Computes something at the end of a block. (The optimizer finds what is computed twice.)
    pub(crate) fn emit(&mut self, out: &mut Block, scalar: Scalar, op: Op) -> ValueID {
        let mut varying = matches!(op, Op::Builtin(Builtin::Lane));
        let mut operands = op;
        operands.operands(&mut |id| varying |= self.is_varying(*id));
        let id = self.new_value(scalar, Some(op), varying);
        out.push(Statement::Let(id, op));
        id
    }

    pub(crate) fn integer(&mut self, out: &mut Block, scalar: Scalar, value: i64) -> ValueID {
        self.emit(out, scalar, Op::Constant(Constant::integer(scalar, value as i128)))
    }

    pub(crate) fn bool(&mut self, out: &mut Block, value: bool) -> ValueID {
        self.emit(out, Scalar::Bool, Op::Constant(Constant::bool(value)))
    }

    pub(crate) fn binary(&mut self, out: &mut Block, op: BinaryOp, a: ValueID, b: ValueID) -> ValueID {
        let scalar = self.scalar(a);
        self.emit(out, scalar, Op::Binary(op, a, b))
    }

    /// An operation with a number.
    pub(crate) fn with(&mut self, out: &mut Block, op: BinaryOp, a: ValueID, b: i64) -> ValueID {
        let is_nothing = match op {
            BinaryOp::Add | BinaryOp::Sub => b == 0,
            BinaryOp::Mul | BinaryOp::Div => b == 1,
            _ => false,
        };
        if is_nothing {
            return a;
        }
        let b = self.integer(out, self.scalar(a), b);
        self.binary(out, op, a, b)
    }

    pub(crate) fn compare(&mut self, out: &mut Block, op: CompareOp, a: ValueID, b: ValueID) -> ValueID {
        self.emit(out, Scalar::Bool, Op::Compare(op, a, b))
    }

    pub(crate) fn cast(&mut self, out: &mut Block, a: ValueID, to: Scalar) -> ValueID {
        if self.scalar(a) == to { a } else { self.emit(out, to, Op::Cast(a)) }
    }

    /// The number with 64 bits that a value has if its 32 bits are taken as one with a sign.
    pub(crate) fn sign_extend(&mut self, out: &mut Block, a: ValueID) -> ValueID {
        let signed = self.cast(out, a, Scalar::I32);
        self.cast(out, signed, Scalar::I64)
    }

    /// A value that is visible at the end of this block, which stands before a loop that uses it.
    /// A constant may have been written inside of the loop, so it is written again.
    pub(crate) fn before(&mut self, out: &mut Block, id: ValueID) -> ValueID {
        match self.constant_of(id) {
            Some(constant) => self.emit(out, constant.scalar, Op::Constant(constant)),
            None => id,
        }
    }
}
