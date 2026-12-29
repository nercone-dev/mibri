//! Atomic operations.

use super::memory::Pattern;
use super::{CraneliftWriter, Data};
use crate::compile::processor::machine::MachineKernel;
use crate::ir::*;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AtomicRmwOp, InstBuilder, Value, types};

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    /// The place for each lane, or the sink for lanes that change nothing.
    fn atomic_places(&mut self, place: &MemoryPlace, scalar: Scalar) -> Vec<Value> {
        match place {
            MemoryPlace::Buffer(address) => self.lane_places(address, self.frame.context),
            MemoryPlace::Shared { id, index } => {
                let (_, start) = self.shared_array(*id);
                self.shared_places(start, scalar, *index)
            }
        }
    }

    /// The instruction that changes a number in memory.
    fn change(op: AtomicOp, is_signed: bool) -> Option<AtomicRmwOp> {
        Some(match op {
            AtomicOp::Load | AtomicOp::Store => return None,
            AtomicOp::Add => AtomicRmwOp::Add,
            AtomicOp::Sub => AtomicRmwOp::Sub,
            AtomicOp::Min if is_signed => AtomicRmwOp::Smin,
            AtomicOp::Min => AtomicRmwOp::Umin,
            AtomicOp::Max if is_signed => AtomicRmwOp::Smax,
            AtomicOp::Max => AtomicRmwOp::Umax,
            AtomicOp::And => AtomicRmwOp::And,
            AtomicOp::Or => AtomicRmwOp::Or,
            AtomicOp::Xor => AtomicRmwOp::Xor,
            AtomicOp::Exchange => AtomicRmwOp::Xchg,
        })
    }

    pub(super) fn atomic(&mut self, id: ValueID, op: AtomicOp, place: &MemoryPlace, value: ValueID) -> Data {
        let scalar = self.kernel.scalar(id);
        let change = Self::change(op, scalar.is_signed());
        // An exchange may move the bits of a float.
        let held = Self::scalar_type(scalar);
        let ty = if Self::is_wide(scalar) { types::I64 } else { types::I32 };
        let flags = Self::flags().with_aligned(true);
        let row = self.row(value);
        // Lanes that only add to one place do it together.
        if let (Some(change), Some(reduction)) = (change, MachineKernel::reduction(op))
            && !self.uses.is_used(id)
            && let MemoryPlace::Buffer(address) = place
            && let Pattern::Same { mut place, inside } = self.pattern(address, scalar.size())
        {
            let total = self.reduce(reduction, scalar, &row);
            if let Some(inside) = inside {
                place = self.b.ins().select(inside, place, self.frame.context);
            }
            let old = self.b.ins().atomic_rmw(ty, flags, change, place, total);
            return Data::Varying(self.splat(scalar, old));
        }
        let places = self.atomic_places(place, scalar);
        let lanes = (0..).zip(places).map(|(lane, place)| {
            let value = self.lane(scalar, &row, lane);
            let value = self.retype(value, ty);
            let old = match (op, change) {
                (AtomicOp::Store, _) => {
                    self.b.ins().atomic_store(flags, value, place);
                    value
                }
                (_, Some(change)) => self.b.ins().atomic_rmw(ty, flags, change, place, value),
                _ => self.b.ins().atomic_load(ty, flags, place),
            };
            let old = self.retype(old, held);
            self.found(id, place, old)
        });
        let lanes: Vec<_> = lanes.collect();
        Data::Varying(self.gather(scalar, &lanes))
    }

    pub(super) fn compare_exchange(
        &mut self,
        id: ValueID,
        place: &MemoryPlace,
        expected: ValueID,
        value: ValueID,
    ) -> Data {
        let scalar = self.kernel.scalar(id);
        let flags = Self::flags().with_aligned(true);
        let places = self.atomic_places(place, scalar);
        let (expected, row) = (self.row(expected), self.row(value));
        let lanes = (0..).zip(places).map(|(lane, place)| {
            let (expected, value) = (self.lane(scalar, &expected, lane), self.lane(scalar, &row, lane));
            let old = self.b.ins().atomic_cas(flags, place, expected, value);
            self.found(id, place, old)
        });
        let lanes: Vec<_> = lanes.collect();
        Data::Varying(self.gather(scalar, &lanes))
    }

    /// What an atomic operation gives for a lane: zero if it went to the sink.
    fn found(&mut self, id: ValueID, place: Value, old: Value) -> Value {
        if !self.uses.is_used(id) {
            return old;
        }
        let missed = self.b.ins().icmp(IntCC::Equal, place, self.frame.context);
        let ty = self.b.func.dfg.value_type(old);
        let zero = self.zero(ty);
        self.b.ins().select(missed, zero, old)
    }
}
