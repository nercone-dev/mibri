//! Divisions by numbers that stay the same in a loop, as multiplications.

use crate::ir::loops::Values;
use crate::ir::*;
use std::collections::HashMap;

/// Computes the inverse of a divisor where it is known, if that is outside of the loop that divides
/// by it. Processors take several times as long for a division as for the operations that replace it,
/// and have none for vectors. (Many kernels find out in this way in which row and column an invocation
/// is.)
pub struct DivisionRemover {
    values: Values,
    /// How many loops are around the definition of each value.
    depths: HashMap<ValueID, u32>,
    /// The inverses that are needed.
    inverses: HashMap<ValueID, Inverse>,
}

/// What a number of 32 bits is multiplied with and shifted by in place of a division
/// (Granlund and Montgomery, Division by Invariant Integers using Multiplication, 1994, figure 4.1).
#[derive(Clone, Copy)]
struct Inverse {
    multiplier: ValueID,
    first_shift: ValueID,
    second_shift: ValueID,
}

impl DivisionRemover {
    pub fn run(kernel: &mut Kernel) {
        let is_division = |op: &Op| matches!(op, Op::Binary(BinaryOp::Div | BinaryOp::Rem, ..));
        if !kernel.uses(&is_division) {
            return;
        }
        let values = Values::of(kernel, vec![false; kernel.values.len()]);
        let mut remover = Self { values, depths: HashMap::new(), inverses: HashMap::new() };
        remover.find(&kernel.body, 0);
        if remover.inverses.is_empty() {
            return;
        }
        kernel.body = remover.block(std::mem::take(&mut kernel.body), 0);
        kernel.values = remover.values.scalars;
        Optimizer::run(kernel);
        debug_assert_eq!(Validator::check(kernel), Ok(()));
    }

    /// Whether a division is by a number that is computed outside of the loop that it is in.
    fn is_replaced(&self, id: ValueID, divisor: ValueID, depth: u32) -> bool {
        // (Compilers know what to do with constants.)
        self.values.scalar(id) == Scalar::U32
            && self.values.constant_of(divisor).is_none()
            && self.depths.get(&divisor).is_some_and(|own| *own < depth)
    }

    /// Notes for which divisors an inverse is needed.
    fn find(&mut self, block: &Block, depth: u32) {
        for statement in block {
            if let Statement::Let(id, Op::Binary(BinaryOp::Div | BinaryOp::Rem, _, divisor)) = statement
                && self.is_replaced(*id, *divisor, depth)
            {
                // (The values are made where the divisor is defined.)
                let nothing = ValueID(u32::MAX);
                let inverse = Inverse { multiplier: nothing, first_shift: nothing, second_shift: nothing };
                self.inverses.insert(*divisor, inverse);
            }
            if let Statement::Let(id, _) = statement {
                self.depths.insert(*id, depth);
            }
            let is_loop = matches!(statement, Statement::For { .. } | Statement::While { .. });
            for block in statement.blocks().into_iter().flatten() {
                self.find(block, depth + u32::from(is_loop));
            }
        }
    }

    fn block(&mut self, block: Block, depth: u32) -> Block {
        let mut out = Block::new();
        for mut statement in block {
            let is_loop = matches!(statement, Statement::For { .. } | Statement::While { .. });
            for inner in statement.blocks_mut().into_iter().flatten() {
                *inner = self.block(std::mem::take(inner), depth + u32::from(is_loop));
            }
            if let Statement::Let(id, Op::Binary(op @ (BinaryOp::Div | BinaryOp::Rem), number, divisor)) = statement
                && self.is_replaced(id, divisor, depth)
                && let Some(inverse) = self.inverses.get(&divisor).copied()
            {
                let result = self.divide(op, number, divisor, inverse, &mut out);
                out.push(Statement::Let(id, result));
                continue;
            }
            let defined = if let Statement::Let(id, _) = &statement { Some(*id) } else { None };
            out.push(statement);
            if let Some(id) = defined.filter(|id| self.inverses.contains_key(id)) {
                let inverse = self.invert(id, &mut out);
                self.inverses.insert(id, inverse);
            }
        }
        out
    }

    /// Computes the inverse of a divisor, which is not zero.
    fn invert(&mut self, divisor: ValueID, out: &mut Block) -> Inverse {
        let v = &mut self.values;
        // The bits of the largest number below the divisor: 2^bits is not less than it.
        let below = v.with(out, BinaryOp::Sub, divisor, 1);
        let zeros = v.emit(out, Scalar::U32, Op::Unary(UnaryOp::LeadingZeros, below));
        let all = v.integer(out, Scalar::U32, 32);
        let bits = v.binary(out, BinaryOp::Sub, all, zeros);
        // floor(2^32 * (2^bits - divisor) / divisor) + 1, which fits into 32 bits.
        let [wide_bits, wide] = [bits, divisor].map(|id| v.cast(out, id, Scalar::U64));
        let one = v.integer(out, Scalar::U64, 1);
        let power = v.binary(out, BinaryOp::Shl, one, wide_bits);
        let more = v.binary(out, BinaryOp::Sub, power, wide);
        let scaled = v.with(out, BinaryOp::Shl, more, 32);
        let quotient = v.binary(out, BinaryOp::Div, scaled, wide);
        let multiplier = v.cast(out, quotient, Scalar::U32);
        let multiplier = v.with(out, BinaryOp::Add, multiplier, 1);
        let first_shift = v.with(out, BinaryOp::Min, bits, 1);
        let second_shift = v.binary(out, BinaryOp::Sub, bits, first_shift);
        Inverse { multiplier, first_shift, second_shift }
    }

    /// The quotient, or what is left.
    fn divide(&mut self, op: BinaryOp, number: ValueID, divisor: ValueID, inverse: Inverse, out: &mut Block) -> Op {
        let v = &mut self.values;
        let high = v.binary(out, BinaryOp::MulHigh, inverse.multiplier, number);
        let rest = v.binary(out, BinaryOp::Sub, number, high);
        let part = v.binary(out, BinaryOp::Shr, rest, inverse.first_shift);
        let sum = v.binary(out, BinaryOp::Add, high, part);
        let quotient = Op::Binary(BinaryOp::Shr, sum, inverse.second_shift);
        if op == BinaryOp::Div {
            return quotient;
        }
        let quotient = v.emit(out, Scalar::U32, quotient);
        let whole = v.binary(out, BinaryOp::Mul, quotient, divisor);
        Op::Binary(BinaryOp::Sub, number, whole)
    }
}
