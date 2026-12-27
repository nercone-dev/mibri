//! Atomic operations.

use super::{Data, Emitter, Reach};
use crate::ir::*;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AtomicRmwOp, InstBuilder, Value, types};

impl<'a, 'b> Emitter<'a, 'b> {
    /// The address for each lane, or the sink for lanes that change nothing.
    fn atomic_places(&mut self, place: &MemoryPlace, scalar: Scalar) -> Vec<Value> {
        match place {
            MemoryPlace::Buffer(address) => self.lane_addresses(address, self.context),
            MemoryPlace::Shared { id, index } => {
                let (_, base) = self.shared_array(*id);
                self.shared_places(base, scalar, *index)
            }
        }
    }

    pub(super) fn atomic(&mut self, id: ValueID, op: AtomicOp, place: &MemoryPlace, value: ValueID) -> Data {
        let scalar = self.kernel.scalar(id);
        let signed = scalar.is_signed();
        let rmw = match op {
            AtomicOp::Load | AtomicOp::Store => None,
            AtomicOp::Add => Some((AtomicRmwOp::Add, SubgroupOp::Add)),
            AtomicOp::Sub => Some((AtomicRmwOp::Sub, SubgroupOp::Add)),
            AtomicOp::Min if signed => Some((AtomicRmwOp::Smin, SubgroupOp::Min)),
            AtomicOp::Min => Some((AtomicRmwOp::Umin, SubgroupOp::Min)),
            AtomicOp::Max if signed => Some((AtomicRmwOp::Smax, SubgroupOp::Max)),
            AtomicOp::Max => Some((AtomicRmwOp::Umax, SubgroupOp::Max)),
            AtomicOp::And => Some((AtomicRmwOp::And, SubgroupOp::And)),
            AtomicOp::Or => Some((AtomicRmwOp::Or, SubgroupOp::Or)),
            AtomicOp::Xor => Some((AtomicRmwOp::Xor, SubgroupOp::Xor)),
            AtomicOp::Exchange => Some((AtomicRmwOp::Xchg, SubgroupOp::Add)),
        };
        // An exchange may move the bits of a float.
        let held = Self::scalar_type(scalar);
        let ty = if Self::is_wide(scalar) { types::I64 } else { types::I32 };
        let flags = Self::flags().with_aligned(true);
        let values = self.varying(value);
        // Lanes that only add to one place do it together.
        if let (Some((rmw, reduction)), false) = (rmw, op == AtomicOp::Exchange || self.used.contains(&id))
            && let MemoryPlace::Buffer(address) = place
            && let Reach::Same(place, inside) = self.reach(address, scalar.size())
        {
            let total = self.reduce(reduction, scalar, &values);
            let place = match inside {
                Some(inside) => self.b.ins().select(inside, place, self.context),
                None => place,
            };
            let old = self.b.ins().atomic_rmw(ty, flags, rmw, place, total);
            return Data::Varying(self.splat(scalar, old));
        }
        let places = self.atomic_places(place, scalar);
        let lanes: Vec<_> = (0..)
            .zip(places)
            .map(|(lane, place)| {
                let value = self.lane(scalar, &values, lane);
                let value = self.retype(value, ty);
                let old = match (op, rmw) {
                    (AtomicOp::Store, _) => {
                        self.b.ins().atomic_store(flags, value, place);
                        value
                    }
                    (_, Some((rmw, _))) => self.b.ins().atomic_rmw(ty, flags, rmw, place, value),
                    _ => self.b.ins().atomic_load(ty, flags, place),
                };
                let old = self.retype(old, held);
                self.found(id, place, old)
            })
            .collect();
        Data::Varying(self.gather(scalar, &lanes))
    }

    /// What an atomic operation gives for a lane: zero if it went to the sink.
    fn found(&mut self, id: ValueID, place: Value, old: Value) -> Value {
        if !self.used.contains(&id) {
            return old;
        }
        let missed = self.b.ins().icmp(IntCC::Equal, place, self.context);
        let ty = self.b.func.dfg.value_type(old);
        let zero = self.zero(ty);
        self.b.ins().select(missed, zero, old)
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
        let (expected, values) = (self.varying(expected), self.varying(value));
        let lanes: Vec<_> = (0..)
            .zip(places)
            .map(|(lane, place)| {
                let (expected, value) = (self.lane(scalar, &expected, lane), self.lane(scalar, &values, lane));
                let old = self.b.ins().atomic_cas(flags, place, expected, value);
                self.found(id, place, old)
            })
            .collect();
        Data::Varying(self.gather(scalar, &lanes))
    }
}
