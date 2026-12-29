//! Functions of this library that compiled kernels call, where Cranelift has no instruction.

use super::{CraneliftWriter, Width};
use crate::compile::processor::precompiled::lanes::Memory;
use crate::compile::processor::scalar::Half;
use crate::ir::{Scalar, UnaryOp};
use cranelift_codegen::ir::{AbiParam, InstBuilder, Signature, Type, Value, types};

/// Functions of this library that compiled kernels call.
pub(super) struct Library;

impl Library {
    /// # Safety
    ///
    /// For a nonempty range, the exposed address and bound come from a
    /// checked byte buffer parameter. The other arguments are widened lanes.
    pub unsafe extern "C" fn fill(base: u64, start: u64, end: u64, bound: u64, byte: u64) -> u64 {
        // SAFETY: the writer only uses this for checked buffer stores.
        unsafe { Memory::fill_range(Memory::start(base), start as u32, end as u32, bound as u32, byte as u8) };
        0
    }

    /// Adds to a float, unless the first try did: that found `old` where it expected `seen`.
    ///
    /// # Safety
    ///
    /// The place is one for an atomic `f32`. (All have 64 bits, as the arguments of a call have
    /// the same type.)
    pub unsafe extern "C" fn add_float(place: u64, value: u64, seen: u64, old: u64) -> u32 {
        if old == seen {
            return old as u32;
        }
        // SAFETY: the writer only uses this for atomic operations, whose places are checked.
        unsafe { Memory::add_float(std::ptr::with_exposed_provenance_mut(place as usize), value as u32, old as u32) }
    }

    pub extern "C" fn rem32(a: f32, b: f32) -> f32 {
        a % b
    }

    pub extern "C" fn rem64(a: f64, b: f64) -> f64 {
        a % b
    }

    pub extern "C" fn fma32(a: f32, b: f32, c: f32) -> f32 {
        a.mul_add(b, c)
    }

    pub extern "C" fn fma64(a: f64, b: f64, c: f64) -> f64 {
        a.mul_add(b, c)
    }

    pub extern "C" fn atan2(a: f32, b: f32) -> f32 {
        a.atan2(b)
    }

    /// The half next to a number, as `f32`. By way of the nearest `f32` it would be
    /// rounded twice.
    pub extern "C" fn round_double(a: f64) -> f32 {
        Half::round_double(a)
    }

    pub fn unary(op: UnaryOp) -> Option<extern "C" fn(f32) -> f32> {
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

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    /// Calls a function whose arguments have one type, and which gives a `result`.
    pub(super) fn call(&mut self, function: *const (), arguments: &[Value], result: Type) -> Value {
        let ty = self.b.func.dfg.value_type(arguments[0]);
        let mut signature = Signature::new(self.call);
        signature.params.extend(arguments.iter().map(|_| AbiParam::new(ty)));
        signature.returns.push(AbiParam::new(result));
        let signature = self.b.import_signature(signature);
        let function = self.b.ins().iconst(types::I64, function as i64);
        let call = self.b.ins().call_indirect(signature, function, arguments);
        self.b.inst_results(call)[0]
    }

    /// Calls a function once, or for each lane of rows. Operands and results are of type `scalar`.
    pub(super) fn call_lanes(
        &mut self,
        width: Width,
        scalar: Scalar,
        function: *const (),
        operands: &[&[Value]],
    ) -> Vec<Value> {
        let result = Self::scalar_type(scalar);
        if width == Width::Scalar {
            let operands: Vec<_> = operands.iter().map(|operand| operand[0]).collect();
            return vec![self.call(function, &operands, result)];
        }
        let operands: Vec<_> = operands.iter().map(|operand| (scalar, *operand)).collect();
        self.lane_by_lane(scalar, &operands, |this, lane| this.call(function, lane, result))
    }
}
