//! Functions that compute rows from others.

use super::{ComputeRow, Interpreter, Registers, Slot};
use crate::compile::processor::scalar::{Convert, Float, Half, Integer, Number, Word};
use crate::ir::{BinaryOp, CompareOp, Constant, Scalar, SubgroupOp, UnaryOp};

/// Writes a function that computes a row from others, lane by lane. If `$same`
/// is true all lanes hold the same, which is computed once.
macro_rules! lanes {
    ($same:expr, |$($operand:ident: $type:ty),+| -> $result:ty $body:block) => {{
        /// # Safety
        ///
        /// The slots hold elements of these types, and the result has one of
        /// its own.
        unsafe fn each(registers: Registers, to: Slot, from: [Slot; 3]) {
            let [$($operand),+, ..] = from;
            // SAFETY: passed on to the caller.
            unsafe {
                let to = registers.row_mut::<$result>(to);
                $(let $operand = registers.row::<$type>($operand);)+
                for lane in 0..Interpreter::LANES {
                    $(let $operand = $operand[lane];)+
                    to[lane] = $body;
                }
            }
        }
        /// # Safety
        ///
        /// As above.
        unsafe fn once(registers: Registers, to: Slot, from: [Slot; 3]) {
            let [$($operand),+, ..] = from;
            // SAFETY: passed on to the caller.
            unsafe {
                $(let $operand = registers.row::<$type>($operand)[0];)+
                *registers.row_mut::<$result>(to) = [$body; Interpreter::LANES];
            }
        }
        if $same { once as ComputeRow } else { each as ComputeRow }
    }};
}

/// Expands `$then!($type)` for the type that a row holds `$scalar` as.
macro_rules! held {
    ($scalar:expr, $integer:ident, $float:ident) => {
        match $scalar {
            Scalar::Bool | Scalar::U8 => $integer!(u8),
            Scalar::I8 => $integer!(i8),
            Scalar::I16 => $integer!(i16),
            Scalar::U16 => $integer!(u16),
            Scalar::I32 => $integer!(i32),
            Scalar::U32 => $integer!(u32),
            Scalar::I64 => $integer!(i64),
            Scalar::U64 => $integer!(u64),
            Scalar::F16 | Scalar::F32 => $float!(f32),
            Scalar::F64 => $float!(f64),
        }
    };
}

/// Expands `$then!($type)` for an unsigned integer as large as what a row holds.
macro_rules! bits {
    ($scalar:expr, $then:ident) => {
        match Operations::held_size($scalar) {
            1 => $then!(u8),
            2 => $then!(u16),
            4 => $then!(u32),
            _ => $then!(u64),
        }
    };
}

/// The functions that compute rows. None of them ends the program, whatever
/// lanes hold that nobody looks at.
pub(super) struct Operations;

impl Operations {
    /// The type that a row holds elements as.
    pub const fn held(scalar: Scalar) -> Scalar {
        match scalar {
            Scalar::F16 => Scalar::F32,
            other => other,
        }
    }

    /// Bytes of an element of a row.
    pub const fn held_size(scalar: Scalar) -> u32 {
        Self::held(scalar).size()
    }

    /// The bits that a row holds a constant as.
    pub fn held_bits(constant: Constant) -> u64 {
        match constant.scalar {
            Scalar::F16 => Half(constant.bits as u16).single().to_bits() as u64,
            // (Smaller numbers are extended by their sign.)
            other => constant.bits & (u64::MAX >> (64 - other.bits())),
        }
    }

    pub fn copy(scalar: Scalar) -> ComputeRow {
        macro_rules! copy {
            ($type:ty) => {
                lanes!(false, |a: $type| -> $type { a })
            };
        }
        bits!(scalar, copy)
    }

    /// Writes to the lanes of a mask alone. Operands are the value and the mask.
    pub fn merge(scalar: Scalar) -> ComputeRow {
        macro_rules! merge {
            ($type:ty) => {{
                /// # Safety
                ///
                /// The slots hold elements of these types, and the result has
                /// one of its own.
                unsafe fn run(registers: Registers, to: Slot, [value, mask, _]: [Slot; 3]) {
                    // SAFETY: passed on to the caller.
                    unsafe {
                        let (value, mask) = (registers.row::<$type>(value), registers.row::<u8>(mask));
                        for (lane, to) in registers.row_mut::<$type>(to).iter_mut().enumerate() {
                            *to = if mask[lane] != 0 { value[lane] } else { *to };
                        }
                    }
                }
                run as ComputeRow
            }};
        }
        bits!(scalar, merge)
    }

    pub fn select(scalar: Scalar, same: bool) -> ComputeRow {
        macro_rules! select {
            ($type:ty) => {
                lanes!(same, |condition: u8, a: $type, b: $type| -> $type { if condition != 0 { a } else { b } })
            };
        }
        bits!(scalar, select)
    }

    /// Takes lanes out of a mask, in place: those that are in the other one if
    /// `is_there`, or else those that are not.
    pub fn take(is_there: bool) -> ComputeRow {
        /// # Safety
        ///
        /// The slots hold masks, and are not the same.
        unsafe fn run<const THERE: bool>(registers: Registers, to: Slot, [other, ..]: [Slot; 3]) {
            // SAFETY: passed on to the caller.
            unsafe {
                let other = registers.row::<u8>(other);
                for (to, other) in registers.row_mut::<u8>(to).iter_mut().zip(other) {
                    *to &= other ^ THERE as u8;
                }
            }
        }
        if is_there { run::<true> } else { run::<false> }
    }

    /// Adds one to all lanes, in place.
    pub fn increase(scalar: Scalar) -> ComputeRow {
        macro_rules! increase {
            ($type:ty) => {{
                /// # Safety
                ///
                /// The slot holds elements of this type.
                unsafe fn run(registers: Registers, to: Slot, _: [Slot; 3]) {
                    // SAFETY: passed on to the caller.
                    unsafe { registers.row_mut::<$type>(to) }.iter_mut().for_each(|to| *to = to.wrapping_add(1));
                }
                run as ComputeRow
            }};
        }
        bits!(scalar, increase)
    }

    /// Lanes of the first mask that are in the second one, too.
    pub fn both() -> ComputeRow {
        lanes!(false, |a: u8, b: u8| -> u8 { a & b })
    }

    /// Lanes of the first mask that are not in the second one.
    pub fn without() -> ComputeRow {
        lanes!(false, |a: u8, b: u8| -> u8 { a & (b ^ 1) })
    }

    pub fn unary(op: UnaryOp, scalar: Scalar, same: bool) -> ComputeRow {
        if scalar == Scalar::Bool {
            return lanes!(same, |a: u8| -> u8 { a ^ 1 });
        }
        macro_rules! compute {
            ($type:ty, $function:path) => {
                lanes!(same, |a: $type| -> $type { $function(a) })
            };
        }
        macro_rules! integer {
            ($type:ty) => {
                match op {
                    UnaryOp::Neg => compute!($type, Number::neg),
                    UnaryOp::Not => compute!($type, Integer::not),
                    UnaryOp::Abs => compute!($type, Number::abs),
                    UnaryOp::CountOnes => compute!($type, Integer::count_ones),
                    UnaryOp::LeadingZeros => compute!($type, Integer::leading_zeros),
                    UnaryOp::TrailingZeros => compute!($type, Integer::trailing_zeros),
                    UnaryOp::ReverseBits => compute!($type, Integer::reverse_bits),
                    _ => unreachable!("the validator checked that the operation is one of integers"),
                }
            };
        }
        macro_rules! float {
            ($type:ty) => {
                match op {
                    UnaryOp::Neg => compute!($type, Number::neg),
                    UnaryOp::Abs => compute!($type, Number::abs),
                    UnaryOp::Floor => compute!($type, Float::floor),
                    UnaryOp::Ceil => compute!($type, Float::ceil),
                    UnaryOp::Round => compute!($type, Float::round),
                    UnaryOp::Trunc => compute!($type, Float::trunc),
                    UnaryOp::Sqrt => compute!($type, Float::sqrt),
                    UnaryOp::Rsqrt => compute!($type, Float::rsqrt),
                    UnaryOp::Exp => compute!(f32, Word::exp),
                    UnaryOp::Exp2 => compute!(f32, Word::exp2),
                    UnaryOp::Ln => compute!(f32, Word::ln),
                    UnaryOp::Log2 => compute!(f32, Word::log2),
                    UnaryOp::Sin => compute!(f32, Word::sin),
                    UnaryOp::Cos => compute!(f32, Word::cos),
                    UnaryOp::Tanh => compute!(f32, Word::tanh),
                    _ => unreachable!("the validator checked the type, and kernels make derivatives of shuffles"),
                }
            };
        }
        held!(scalar, integer, float)
    }

    pub fn binary(op: BinaryOp, scalar: Scalar, same: bool) -> ComputeRow {
        macro_rules! compute {
            ($type:ty, $function:path) => {
                lanes!(same, |a: $type, b: $type| -> $type { $function(a, b) })
            };
        }
        match (op, scalar) {
            (BinaryOp::MulHigh, Scalar::I32) => return compute!(i32, Word::mul_high_signed),
            (BinaryOp::MulHigh, _) => return compute!(u32, Word::mul_high_unsigned),
            (BinaryOp::Atan2, _) => return compute!(f32, Word::atan2),
            _ => {}
        }
        macro_rules! integer {
            ($type:ty) => {
                match op {
                    BinaryOp::Add => compute!($type, Number::add),
                    BinaryOp::Sub => compute!($type, Number::sub),
                    BinaryOp::Mul => compute!($type, Number::mul),
                    BinaryOp::Div => compute!($type, Number::div),
                    BinaryOp::Rem => compute!($type, Number::rem),
                    BinaryOp::Min => compute!($type, Number::min),
                    BinaryOp::Max => compute!($type, Number::max),
                    BinaryOp::And => compute!($type, Integer::and),
                    BinaryOp::Or => compute!($type, Integer::or),
                    BinaryOp::Xor => compute!($type, Integer::xor),
                    BinaryOp::Shl => compute!($type, Integer::shl),
                    BinaryOp::Shr => compute!($type, Integer::shr),
                    BinaryOp::MulHigh | BinaryOp::Atan2 => unreachable!("handled above"),
                }
            };
        }
        macro_rules! float {
            ($type:ty) => {
                match op {
                    BinaryOp::Add => compute!($type, Number::add),
                    BinaryOp::Sub => compute!($type, Number::sub),
                    BinaryOp::Mul => compute!($type, Number::mul),
                    BinaryOp::Div => compute!($type, Number::div),
                    BinaryOp::Rem => compute!($type, Number::rem),
                    BinaryOp::Min => compute!($type, Number::min),
                    BinaryOp::Max => compute!($type, Number::max),
                    _ => unreachable!("the validator checked that the operation is one of floats"),
                }
            };
        }
        held!(scalar, integer, float)
    }

    /// `scalar` is the type of the operands.
    pub fn compare(op: CompareOp, scalar: Scalar, same: bool) -> ComputeRow {
        macro_rules! compare {
            ($type:ty) => {
                match op {
                    CompareOp::Eq => lanes!(same, |a: $type, b: $type| -> u8 { Number::eq(a, b) as u8 }),
                    CompareOp::Ne => lanes!(same, |a: $type, b: $type| -> u8 { Number::ne(a, b) as u8 }),
                    CompareOp::Lt => lanes!(same, |a: $type, b: $type| -> u8 { Number::lt(a, b) as u8 }),
                    CompareOp::Le => lanes!(same, |a: $type, b: $type| -> u8 { Number::le(a, b) as u8 }),
                    CompareOp::Gt => lanes!(same, |a: $type, b: $type| -> u8 { Number::gt(a, b) as u8 }),
                    CompareOp::Ge => lanes!(same, |a: $type, b: $type| -> u8 { Number::ge(a, b) as u8 }),
                }
            };
        }
        held!(scalar, compare, compare)
    }

    pub fn fma(scalar: Scalar, same: bool) -> ComputeRow {
        if scalar == Scalar::F64 {
            lanes!(same, |a: f64, b: f64, c: f64| -> f64 { Float::fma(a, b, c) })
        } else {
            lanes!(same, |a: f32, b: f32, c: f32| -> f32 { Float::fma(a, b, c) })
        }
    }

    pub fn dot4(signed: bool, same: bool) -> ComputeRow {
        if signed {
            lanes!(same, |a: u32, b: u32| -> i32 { Word::dot4_signed(a, b) })
        } else {
            lanes!(same, |a: u32, b: u32| -> u32 { Word::dot4_unsigned(a, b) })
        }
    }

    /// Converts as Rust's `as` does.
    pub fn cast(from: Scalar, to: Scalar, same: bool) -> ComputeRow {
        macro_rules! from {
            ($from:ty, |$a:ident| $value:expr) => {
                match to {
                    Scalar::I8 => lanes!(same, |$a: $from| -> i8 { $value.convert() }),
                    Scalar::U8 => lanes!(same, |$a: $from| -> u8 { $value.convert() }),
                    Scalar::I16 => lanes!(same, |$a: $from| -> i16 { $value.convert() }),
                    Scalar::U16 => lanes!(same, |$a: $from| -> u16 { $value.convert() }),
                    Scalar::I32 => lanes!(same, |$a: $from| -> i32 { $value.convert() }),
                    Scalar::U32 => lanes!(same, |$a: $from| -> u32 { $value.convert() }),
                    Scalar::I64 => lanes!(same, |$a: $from| -> i64 { $value.convert() }),
                    Scalar::U64 => lanes!(same, |$a: $from| -> u64 { $value.convert() }),
                    // (Integers that an `f32` has to round are all too large.)
                    Scalar::F16 => lanes!(same, |$a: $from| -> f32 { Half::round($value.convert()) }),
                    Scalar::F32 => lanes!(same, |$a: $from| -> f32 { $value.convert() }),
                    Scalar::F64 => lanes!(same, |$a: $from| -> f64 { $value.convert() }),
                    Scalar::Bool => unreachable!("numbers are compared with zero instead"),
                }
            };
        }
        match (from, to) {
            (Scalar::F64, Scalar::F16) => lanes!(same, |a: f64| -> f32 { Half::round_double(a) }),
            (Scalar::Bool | Scalar::U8, _) => from!(u8, |a| a),
            (Scalar::I8, _) => from!(i8, |a| a),
            (Scalar::I16, _) => from!(i16, |a| a),
            (Scalar::U16, _) => from!(u16, |a| a),
            (Scalar::I32, _) => from!(i32, |a| a),
            (Scalar::U32, _) => from!(u32, |a| a),
            (Scalar::I64, _) => from!(i64, |a| a),
            (Scalar::U64, _) => from!(u64, |a| a),
            (Scalar::F16, _) => from!(f32, |a| Half::round(a)),
            (Scalar::F32, _) => from!(f32, |a| a),
            (Scalar::F64, _) => from!(f64, |a| a),
        }
    }

    /// The same bits as another type of the same size.
    pub fn bitcast(from: Scalar, to: Scalar, same: bool) -> ComputeRow {
        match (from, to) {
            (Scalar::F16, Scalar::F16) => lanes!(same, |a: f32| -> f32 { Half::round(a) }),
            (Scalar::F16, _) => lanes!(same, |a: f32| -> u16 { Half::to_word(a) }),
            (_, Scalar::F16) => lanes!(same, |a: u16| -> f32 { Half::from_word(a) }),
            _ => Self::copy(from),
        }
    }

    /// The value of another lane. Operands are the value and the lane.
    pub fn shuffle(scalar: Scalar) -> ComputeRow {
        macro_rules! shuffle {
            ($type:ty) => {{
                /// # Safety
                ///
                /// The slots hold elements of these types, and the result has
                /// one of its own.
                unsafe fn run(registers: Registers, to: Slot, [value, lane, _]: [Slot; 3]) {
                    // SAFETY: passed on to the caller.
                    unsafe {
                        let (value, lane) = (registers.row::<$type>(value), registers.row::<u32>(lane));
                        *registers.row_mut::<$type>(to) = lane.map(|lane| value[lane as usize % Interpreter::LANES]);
                    }
                }
                run as ComputeRow
            }};
        }
        bits!(scalar, shuffle)
    }

    /// Whether any lane of a mask is true. Operands are the value and the mask.
    pub fn any() -> ComputeRow {
        /// # Safety
        ///
        /// Both slots hold masks, and the result has one of its own.
        unsafe fn run(registers: Registers, to: Slot, [value, mask, _]: [Slot; 3]) {
            // SAFETY: passed on to the caller.
            unsafe {
                let (value, mask) = (registers.row::<u8>(value), registers.row::<u8>(mask));
                let any = value.iter().zip(mask).fold(0, |any, (value, mask)| any | (value & mask));
                *registers.row_mut::<u8>(to) = [any; Interpreter::LANES];
            }
        }
        run
    }

    /// Whether all lanes of a mask are true.
    pub fn all() -> ComputeRow {
        /// # Safety
        ///
        /// As for `any`.
        unsafe fn run(registers: Registers, to: Slot, [value, mask, _]: [Slot; 3]) {
            // SAFETY: passed on to the caller.
            unsafe {
                let (value, mask) = (registers.row::<u8>(value), registers.row::<u8>(mask));
                let all = value.iter().zip(mask).fold(1, |all, (value, mask)| all & (value | (mask ^ 1)));
                *registers.row_mut::<u8>(to) = [all; Interpreter::LANES];
            }
        }
        run
    }

    /// Puts the values of the lanes of a mask together. Operands are the value
    /// and the mask.
    pub fn reduce(op: SubgroupOp, scalar: Scalar) -> ComputeRow {
        macro_rules! fold {
            ($type:ty, $nothing:expr, |$a:ident, $b:ident| $together:expr) => {{
                /// # Safety
                ///
                /// The slots hold elements of these types, and the result has
                /// one of its own.
                unsafe fn reduce(registers: Registers, to: Slot, [value, mask, _]: [Slot; 3]) {
                    // SAFETY: passed on to the caller.
                    unsafe {
                        let (value, mask) = (registers.row::<$type>(value), registers.row::<u8>(mask));
                        let mut row = [$nothing; Interpreter::LANES];
                        for lane in 0..Interpreter::LANES {
                            row[lane] = if mask[lane] != 0 { value[lane] } else { $nothing };
                        }
                        let mut left = Interpreter::LANES;
                        while left > 1 {
                            left /= 2;
                            for lane in 0..left {
                                let ($a, $b): ($type, $type) = (row[lane], row[lane + left]);
                                row[lane] = $together;
                            }
                        }
                        *registers.row_mut::<$type>(to) = [row[0]; Interpreter::LANES];
                    }
                }
                /// # Safety
                ///
                /// As above.
                unsafe fn scan<const INCLUSIVE: bool>(registers: Registers, to: Slot, [value, mask, _]: [Slot; 3]) {
                    // SAFETY: passed on to the caller.
                    unsafe {
                        let (value, mask) = (registers.row::<$type>(value), registers.row::<u8>(mask));
                        let mut total: $type = $nothing;
                        for (lane, to) in registers.row_mut::<$type>(to).iter_mut().enumerate() {
                            let before = total;
                            if mask[lane] != 0 {
                                let ($a, $b): ($type, $type) = (total, value[lane]);
                                total = $together;
                            }
                            *to = if INCLUSIVE { total } else { before };
                        }
                    }
                }
                match op {
                    SubgroupOp::ExclusiveAdd => scan::<false> as ComputeRow,
                    SubgroupOp::InclusiveAdd => scan::<true>,
                    _ => reduce,
                }
            }};
        }
        macro_rules! integer {
            ($type:ty) => {
                match op {
                    SubgroupOp::Add | SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd => {
                        fold!($type, 0, |a, b| a.wrapping_add(b))
                    }
                    SubgroupOp::Mul => fold!($type, 1, |a, b| a.wrapping_mul(b)),
                    SubgroupOp::Min => fold!($type, <$type>::MAX, |a, b| a.min(b)),
                    SubgroupOp::Max => fold!($type, <$type>::MIN, |a, b| a.max(b)),
                    SubgroupOp::And => fold!($type, !0, |a, b| a & b),
                    SubgroupOp::Or => fold!($type, 0, |a, b| a | b),
                    SubgroupOp::Xor => fold!($type, 0, |a, b| a ^ b),
                }
            };
        }
        macro_rules! float {
            ($type:ty) => {
                match op {
                    // (Sums of -0.0 keep their sign, but nothing at all is 0.0.)
                    SubgroupOp::ExclusiveAdd => fold!($type, 0.0, |a, b| a + b),
                    SubgroupOp::Add | SubgroupOp::InclusiveAdd => fold!($type, -0.0, |a, b| a + b),
                    SubgroupOp::Mul => fold!($type, 1.0, |a, b| a * b),
                    // A NaN loses against every number, but not against another.
                    SubgroupOp::Min => fold!($type, <$type>::NAN, |a, b| Number::min(a, b)),
                    SubgroupOp::Max => fold!($type, <$type>::NAN, |a, b| Number::max(a, b)),
                    _ => unreachable!("floats have no bits to combine"),
                }
            };
        }
        held!(scalar, integer, float)
    }
}
