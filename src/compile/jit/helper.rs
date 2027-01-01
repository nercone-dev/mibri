use crate::ir::{Arithmetic, BinaryOp, Scalar, UnaryOp};

/// A function of Rust that machine code calls for an operation that takes many
/// instructions on a processor, as a division of 64 bits does where registers
/// have 32.
///
/// It takes its operands from the two numbers at an address, as [`Arithmetic`] has
/// them, and leaves the result in the place of the first one. So calling it is the
/// same under every calling convention.
#[derive(Clone, Copy, Debug)]
pub(super) struct Helper(extern "C" fn(operands: *mut [u64; 2]));

impl Helper {
    /// The address of the function.
    pub fn address(self) -> usize {
        self.0 as usize
    }

    /// Counts bits of a `u32` or `u64`.
    // (Every processor for x86 that the machine takes does it itself.)
    #[cfg_attr(target_arch = "x86", allow(dead_code))]
    pub fn unary(op: UnaryOp, scalar: Scalar) -> Self {
        macro_rules! helper {
            ($op:expr, $scalar:expr) => {{
                extern "C" fn helper(operands: *mut [u64; 2]) {
                    // SAFETY: machine code passes the address of two numbers in
                    // its frame, which nothing else knows.
                    let operands = unsafe { &mut *operands };
                    operands[0] = Arithmetic::unary($op, $scalar, operands[0]).unwrap_or(0);
                }
                Self(helper)
            }};
        }
        match (op, scalar) {
            (UnaryOp::CountOnes, Scalar::U32) => helper!(UnaryOp::CountOnes, Scalar::U32),
            (UnaryOp::CountOnes, Scalar::U64) => helper!(UnaryOp::CountOnes, Scalar::U64),
            (UnaryOp::LeadingZeros, Scalar::U32) => helper!(UnaryOp::LeadingZeros, Scalar::U32),
            (UnaryOp::LeadingZeros, Scalar::U64) => helper!(UnaryOp::LeadingZeros, Scalar::U64),
            (UnaryOp::TrailingZeros, Scalar::U32) => helper!(UnaryOp::TrailingZeros, Scalar::U32),
            (UnaryOp::TrailingZeros, Scalar::U64) => helper!(UnaryOp::TrailingZeros, Scalar::U64),
            _ => unreachable!("machines compute {op:?} of {} themselves", scalar.name()),
        }
    }

    /// Divides integers of 32 or 64 bits.
    pub fn binary(op: BinaryOp, scalar: Scalar) -> Self {
        macro_rules! helper {
            ($op:expr, $scalar:expr) => {{
                extern "C" fn helper(operands: *mut [u64; 2]) {
                    // SAFETY: as in `unary`.
                    let operands = unsafe { &mut *operands };
                    operands[0] = Arithmetic::binary($op, $scalar, operands[0], operands[1]).unwrap_or(0);
                }
                Self(helper)
            }};
        }
        match (op, scalar) {
            (BinaryOp::Div, Scalar::U32) => helper!(BinaryOp::Div, Scalar::U32),
            (BinaryOp::Div, Scalar::I32) => helper!(BinaryOp::Div, Scalar::I32),
            (BinaryOp::Div, Scalar::U64) => helper!(BinaryOp::Div, Scalar::U64),
            (BinaryOp::Div, Scalar::I64) => helper!(BinaryOp::Div, Scalar::I64),
            (BinaryOp::Rem, Scalar::U32) => helper!(BinaryOp::Rem, Scalar::U32),
            (BinaryOp::Rem, Scalar::I32) => helper!(BinaryOp::Rem, Scalar::I32),
            (BinaryOp::Rem, Scalar::U64) => helper!(BinaryOp::Rem, Scalar::U64),
            (BinaryOp::Rem, Scalar::I64) => helper!(BinaryOp::Rem, Scalar::I64),
            _ => unreachable!("machines compute {op:?} of {} themselves", scalar.name()),
        }
    }

    /// Converts between floats and integers of 64 bits.
    pub fn cast(from: Scalar, to: Scalar) -> Self {
        macro_rules! helper {
            ($from:expr, $to:expr) => {{
                extern "C" fn helper(operands: *mut [u64; 2]) {
                    // SAFETY: as in `unary`.
                    let operands = unsafe { &mut *operands };
                    operands[0] = Arithmetic::cast($from, $to, operands[0]).unwrap_or(0);
                }
                Self(helper)
            }};
        }
        match (from, to) {
            (Scalar::U64, Scalar::F32) => helper!(Scalar::U64, Scalar::F32),
            (Scalar::U64, Scalar::F64) => helper!(Scalar::U64, Scalar::F64),
            (Scalar::I64, Scalar::F32) => helper!(Scalar::I64, Scalar::F32),
            (Scalar::I64, Scalar::F64) => helper!(Scalar::I64, Scalar::F64),
            (Scalar::F32, Scalar::U64) => helper!(Scalar::F32, Scalar::U64),
            (Scalar::F32, Scalar::I64) => helper!(Scalar::F32, Scalar::I64),
            (Scalar::F64, Scalar::U64) => helper!(Scalar::F64, Scalar::U64),
            (Scalar::F64, Scalar::I64) => helper!(Scalar::F64, Scalar::I64),
            _ => unreachable!("machines convert {} to {} themselves", from.name(), to.name()),
        }
    }
}
