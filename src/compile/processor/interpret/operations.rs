use super::memory::Half;
use super::{Compute, Interpreter, Registers, Slot};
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
        if $same { once as Compute } else { each as Compute }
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
    /// Bytes of an element of a row. A half is held as an `f32`.
    pub const fn held_size(scalar: Scalar) -> u32 {
        match scalar {
            Scalar::F16 => 4,
            other => other.size(),
        }
    }

    /// The bits that a row holds a constant as.
    pub fn held_bits(constant: Constant) -> u64 {
        match constant.scalar {
            Scalar::F16 => Half(constant.bits as u16).single().to_bits() as u64,
            // (Smaller numbers are extended by their sign.)
            other => constant.bits & (u64::MAX >> (64 - other.bits())),
        }
    }

    pub fn copy(scalar: Scalar) -> Compute {
        macro_rules! copy {
            ($type:ty) => {
                lanes!(false, |a: $type| -> $type { a })
            };
        }
        bits!(scalar, copy)
    }

    /// Writes to the lanes of a mask alone. Operands are the value and the mask.
    pub fn merge(scalar: Scalar) -> Compute {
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
                run as Compute
            }};
        }
        bits!(scalar, merge)
    }

    pub fn select(scalar: Scalar, same: bool) -> Compute {
        macro_rules! select {
            ($type:ty) => {
                lanes!(same, |condition: u8, a: $type, b: $type| -> $type { if condition != 0 { a } else { b } })
            };
        }
        bits!(scalar, select)
    }

    /// Lanes of the first mask that are in the second one, too.
    pub fn both() -> Compute {
        lanes!(false, |a: u8, b: u8| -> u8 { a & b })
    }

    /// Lanes of the first mask that are not in the second one.
    pub fn without() -> Compute {
        lanes!(false, |a: u8, b: u8| -> u8 { a & (b ^ 1) })
    }

    pub fn unary(op: UnaryOp, scalar: Scalar, same: bool) -> Compute {
        if scalar == Scalar::Bool {
            return lanes!(same, |a: u8| -> u8 { a ^ 1 });
        }
        macro_rules! integer {
            ($type:ty) => {
                match op {
                    UnaryOp::Neg => lanes!(same, |a: $type| -> $type { a.wrapping_neg() }),
                    UnaryOp::Not => lanes!(same, |a: $type| -> $type { !a }),
                    #[allow(unused_comparisons)]
                    UnaryOp::Abs => lanes!(same, |a: $type| -> $type { if a < 0 { a.wrapping_neg() } else { a } }),
                    UnaryOp::CountOnes => lanes!(same, |a: $type| -> $type { a.count_ones() as $type }),
                    UnaryOp::LeadingZeros => lanes!(same, |a: $type| -> $type { a.leading_zeros() as $type }),
                    UnaryOp::TrailingZeros => lanes!(same, |a: $type| -> $type { a.trailing_zeros() as $type }),
                    UnaryOp::ReverseBits => lanes!(same, |a: $type| -> $type { a.reverse_bits() }),
                    _ => unreachable!("the validator checked that the operation is one of integers"),
                }
            };
        }
        macro_rules! float {
            ($type:ty) => {
                match op {
                    UnaryOp::Neg => lanes!(same, |a: $type| -> $type { -a }),
                    UnaryOp::Abs => lanes!(same, |a: $type| -> $type { a.abs() }),
                    UnaryOp::Floor => lanes!(same, |a: $type| -> $type { a.floor() }),
                    UnaryOp::Ceil => lanes!(same, |a: $type| -> $type { a.ceil() }),
                    UnaryOp::Round => lanes!(same, |a: $type| -> $type { a.round_ties_even() }),
                    UnaryOp::Trunc => lanes!(same, |a: $type| -> $type { a.trunc() }),
                    UnaryOp::Sqrt => lanes!(same, |a: $type| -> $type { a.sqrt() }),
                    UnaryOp::Rsqrt => lanes!(same, |a: $type| -> $type { 1.0 / a.sqrt() }),
                    UnaryOp::Exp => lanes!(same, |a: $type| -> $type { a.exp() }),
                    UnaryOp::Exp2 => lanes!(same, |a: $type| -> $type { a.exp2() }),
                    UnaryOp::Ln => lanes!(same, |a: $type| -> $type { a.ln() }),
                    UnaryOp::Log2 => lanes!(same, |a: $type| -> $type { a.log2() }),
                    UnaryOp::Sin => lanes!(same, |a: $type| -> $type { a.sin() }),
                    UnaryOp::Cos => lanes!(same, |a: $type| -> $type { a.cos() }),
                    UnaryOp::Tanh => lanes!(same, |a: $type| -> $type { a.tanh() }),
                    _ => unreachable!("the validator checked the type, and kernels make derivatives of shuffles"),
                }
            };
        }
        held!(scalar, integer, float)
    }

    pub fn binary(op: BinaryOp, scalar: Scalar, same: bool) -> Compute {
        match (op, scalar) {
            (BinaryOp::MulHigh, Scalar::I32) => {
                return lanes!(same, |a: i32, b: i32| -> i32 { ((a as i64 * b as i64) >> 32) as i32 });
            }
            (BinaryOp::MulHigh, _) => {
                return lanes!(same, |a: u32, b: u32| -> u32 { ((a as u64 * b as u64) >> 32) as u32 });
            }
            (BinaryOp::Pow, _) => return lanes!(same, |a: f32, b: f32| -> f32 { a.powf(b) }),
            (BinaryOp::Atan2, _) => return lanes!(same, |a: f32, b: f32| -> f32 { a.atan2(b) }),
            _ => {}
        }
        macro_rules! integer {
            ($type:ty) => {
                match op {
                    BinaryOp::Add => lanes!(same, |a: $type, b: $type| -> $type { a.wrapping_add(b) }),
                    BinaryOp::Sub => lanes!(same, |a: $type, b: $type| -> $type { a.wrapping_sub(b) }),
                    BinaryOp::Mul => lanes!(same, |a: $type, b: $type| -> $type { a.wrapping_mul(b) }),
                    BinaryOp::Div => {
                        lanes!(same, |a: $type, b: $type| -> $type { if b == 0 { 0 } else { a.wrapping_div(b) } })
                    }
                    BinaryOp::Rem => {
                        lanes!(same, |a: $type, b: $type| -> $type { if b == 0 { 0 } else { a.wrapping_rem(b) } })
                    }
                    BinaryOp::Min => lanes!(same, |a: $type, b: $type| -> $type { a.min(b) }),
                    BinaryOp::Max => lanes!(same, |a: $type, b: $type| -> $type { a.max(b) }),
                    BinaryOp::And => lanes!(same, |a: $type, b: $type| -> $type { a & b }),
                    BinaryOp::Or => lanes!(same, |a: $type, b: $type| -> $type { a | b }),
                    BinaryOp::Xor => lanes!(same, |a: $type, b: $type| -> $type { a ^ b }),
                    BinaryOp::Shl => lanes!(same, |a: $type, b: $type| -> $type { a.wrapping_shl(b as u32) }),
                    BinaryOp::Shr => lanes!(same, |a: $type, b: $type| -> $type { a.wrapping_shr(b as u32) }),
                    BinaryOp::MulHigh | BinaryOp::Pow | BinaryOp::Atan2 => unreachable!("handled above"),
                }
            };
        }
        macro_rules! float {
            ($type:ty) => {
                match op {
                    BinaryOp::Add => lanes!(same, |a: $type, b: $type| -> $type { a + b }),
                    BinaryOp::Sub => lanes!(same, |a: $type, b: $type| -> $type { a - b }),
                    BinaryOp::Mul => lanes!(same, |a: $type, b: $type| -> $type { a * b }),
                    BinaryOp::Div => lanes!(same, |a: $type, b: $type| -> $type { a / b }),
                    BinaryOp::Rem => lanes!(same, |a: $type, b: $type| -> $type { a % b }),
                    BinaryOp::Min => {
                        lanes!(same, |a: $type, b: $type| -> $type { if a < b || b.is_nan() { a } else { b } })
                    }
                    BinaryOp::Max => {
                        lanes!(same, |a: $type, b: $type| -> $type { if a > b || b.is_nan() { a } else { b } })
                    }
                    _ => unreachable!("the validator checked that the operation is one of floats"),
                }
            };
        }
        held!(scalar, integer, float)
    }

    /// `scalar` is the type of the operands.
    pub fn compare(op: CompareOp, scalar: Scalar, same: bool) -> Compute {
        macro_rules! compare {
            ($type:ty) => {
                match op {
                    CompareOp::Eq => lanes!(same, |a: $type, b: $type| -> u8 { (a == b) as u8 }),
                    CompareOp::Ne => lanes!(same, |a: $type, b: $type| -> u8 { (a != b) as u8 }),
                    CompareOp::Lt => lanes!(same, |a: $type, b: $type| -> u8 { (a < b) as u8 }),
                    CompareOp::Le => lanes!(same, |a: $type, b: $type| -> u8 { (a <= b) as u8 }),
                    CompareOp::Gt => lanes!(same, |a: $type, b: $type| -> u8 { (a > b) as u8 }),
                    CompareOp::Ge => lanes!(same, |a: $type, b: $type| -> u8 { (a >= b) as u8 }),
                }
            };
        }
        held!(scalar, compare, compare)
    }

    pub fn fma(scalar: Scalar, same: bool) -> Compute {
        if scalar == Scalar::F64 {
            lanes!(same, |a: f64, b: f64, c: f64| -> f64 { a.mul_add(b, c) })
        } else {
            lanes!(same, |a: f32, b: f32, c: f32| -> f32 { a.mul_add(b, c) })
        }
    }

    pub fn dot4(signed: bool, same: bool) -> Compute {
        macro_rules! dot {
            ($type:ty, $sum:ty) => {
                lanes!(same, |a: u32, b: u32| -> $sum {
                    let product = |shift: u32| (a >> shift) as $type as $sum * (b >> shift) as $type as $sum;
                    product(0) + product(8) + product(16) + product(24)
                })
            };
        }
        if signed { dot!(i8, i32) } else { dot!(u8, u32) }
    }

    /// Converts as Rust's `as` does.
    pub fn cast(from: Scalar, to: Scalar, same: bool) -> Compute {
        macro_rules! from {
            ($from:ty, |$a:ident| $value:expr) => {
                match to {
                    Scalar::I8 => lanes!(same, |$a: $from| -> i8 { $value as i8 }),
                    Scalar::U8 => lanes!(same, |$a: $from| -> u8 { $value as u8 }),
                    Scalar::I16 => lanes!(same, |$a: $from| -> i16 { $value as i16 }),
                    Scalar::U16 => lanes!(same, |$a: $from| -> u16 { $value as u16 }),
                    Scalar::I32 => lanes!(same, |$a: $from| -> i32 { $value as i32 }),
                    Scalar::U32 => lanes!(same, |$a: $from| -> u32 { $value as u32 }),
                    Scalar::I64 => lanes!(same, |$a: $from| -> i64 { $value as i64 }),
                    Scalar::U64 => lanes!(same, |$a: $from| -> u64 { $value as u64 }),
                    // (Integers that an `f32` has to round are all too large.)
                    Scalar::F16 => lanes!(same, |$a: $from| -> f32 { Half::round($value as f32) }),
                    Scalar::F32 => lanes!(same, |$a: $from| -> f32 { $value as f32 }),
                    Scalar::F64 => lanes!(same, |$a: $from| -> f64 { $value as f64 }),
                    Scalar::Bool => unreachable!("numbers are compared with zero instead"),
                }
            };
        }
        match (from, to) {
            (Scalar::F64, Scalar::F16) => lanes!(same, |a: f64| -> f32 {
                // The last bit keeps that something was lost, so that the
                // number is not rounded twice.
                let near = a as f32;
                let (size, whole) = ((near as f64).abs(), a.abs());
                let bits = near.to_bits();
                let bits = if size > whole { (bits - 1) | 1 } else { bits | (size < whole) as u32 };
                Half::round(f32::from_bits(bits))
            }),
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
    pub fn bitcast(from: Scalar, to: Scalar, same: bool) -> Compute {
        match (from, to) {
            (Scalar::F16, Scalar::F16) => lanes!(same, |a: f32| -> f32 { Half::round(a) }),
            (Scalar::F16, _) => lanes!(same, |a: f32| -> u16 { Half::nearest(a).0 }),
            (_, Scalar::F16) => lanes!(same, |a: u16| -> f32 { Half(a).single() }),
            _ => Self::copy(from),
        }
    }

    /// The value of another lane. Operands are the value and the lane.
    pub fn shuffle(scalar: Scalar) -> Compute {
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
                run as Compute
            }};
        }
        bits!(scalar, shuffle)
    }

    /// Whether any lane of a mask is true. Operands are the value and the mask.
    pub fn any() -> Compute {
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
    pub fn all() -> Compute {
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
    pub fn reduce(op: SubgroupOp, scalar: Scalar) -> Compute {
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
                    SubgroupOp::ExclusiveAdd => scan::<false> as Compute,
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
                    SubgroupOp::Add | SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd => {
                        fold!($type, 0.0, |a, b| a + b)
                    }
                    SubgroupOp::Mul => fold!($type, 1.0, |a, b| a * b),
                    SubgroupOp::Min => {
                        fold!($type, <$type>::INFINITY, |a, b| if a < b || b.is_nan() { a } else { b })
                    }
                    SubgroupOp::Max => {
                        fold!($type, <$type>::NEG_INFINITY, |a, b| if a > b || b.is_nan() { a } else { b })
                    }
                    _ => unreachable!("floats have no bits to combine"),
                }
            };
        }
        held!(scalar, integer, float)
    }
}
