//! Functions of this library that compiled kernels call.

use crate::compile::processor::precompiled::lanes::Memory;
use crate::compile::processor::scalar::Half;
use crate::ir::UnaryOp;

/// Functions of this library that compiled kernels call.
pub(super) struct Host;

impl Host {
    /// # Safety
    ///
    /// For a nonempty range, the exposed address and bound come from a
    /// checked byte buffer parameter. The other arguments are widened lanes.
    pub(super) unsafe extern "C" fn fill(base: u64, start: u64, end: u64, bound: u64, byte: u64) -> u64 {
        // SAFETY: the emitter only uses this for checked buffer stores.
        unsafe { Memory::fill_range(Memory::start(base), start as u32, end as u32, bound as u32, byte as u8) };
        0
    }

    pub(super) extern "C" fn rem32(a: f32, b: f32) -> f32 {
        a % b
    }

    pub(super) extern "C" fn rem64(a: f64, b: f64) -> f64 {
        a % b
    }

    pub(super) extern "C" fn fma32(a: f32, b: f32, c: f32) -> f32 {
        a.mul_add(b, c)
    }

    pub(super) extern "C" fn fma64(a: f64, b: f64, c: f64) -> f64 {
        a.mul_add(b, c)
    }

    pub(super) extern "C" fn atan2(a: f32, b: f32) -> f32 {
        a.atan2(b)
    }

    /// The half next to a number, as `f32`. By way of the nearest `f32` it would be
    /// rounded twice.
    pub(super) extern "C" fn round_double(a: f64) -> f32 {
        Half::round_double(a)
    }

    pub(super) fn unary(op: UnaryOp) -> Option<extern "C" fn(f32) -> f32> {
        extern "C" fn exp(x: f32) -> f32 {
            x.exp()
        }
        extern "C" fn exp2(x: f32) -> f32 {
            x.exp2()
        }
        extern "C" fn ln(x: f32) -> f32 {
            x.ln()
        }
        extern "C" fn log2(x: f32) -> f32 {
            x.log2()
        }
        extern "C" fn sin(x: f32) -> f32 {
            x.sin()
        }
        extern "C" fn cos(x: f32) -> f32 {
            x.cos()
        }
        extern "C" fn tanh(x: f32) -> f32 {
            x.tanh()
        }
        Some(match op {
            UnaryOp::Exp => exp,
            UnaryOp::Exp2 => exp2,
            UnaryOp::Ln => ln,
            UnaryOp::Log2 => log2,
            UnaryOp::Sin => sin,
            UnaryOp::Cos => cos,
            UnaryOp::Tanh => tanh,
            _ => return None,
        })
    }
}
