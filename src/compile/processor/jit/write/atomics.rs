//! Atomic operations.

use super::library::Library;
use super::memory::Pattern;
use super::{CraneliftWriter, Data};
use crate::compile::processor::machine::MachineKernel;
use crate::ir::*;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AtomicRmwOp, BlockArg, InstBuilder, Value, types};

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
        // Lanes that only add to one place do it together. (Not floats, whose sum would be another.)
        if !scalar.is_float()
            && let (Some(change), Some(reduction)) = (change, MachineKernel::reduction(op))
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
        if op == AtomicOp::Add && scalar.is_float() {
            return self.add_floats(id, &places, &row);
        }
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

    /// Adds an `f32` to the place of each lane. All are read first, see `Memory::add_floats`.
    fn add_floats(&mut self, id: ValueID, places: &[Value], row: &[Value]) -> Data {
        const SCALAR: Scalar = Scalar::F32;
        let flags = Self::flags().with_aligned(true);
        let seen: Vec<_> = places.iter().map(|place| self.b.ins().load(types::F32, flags, *place, 0)).collect();
        let before = self.gather(SCALAR, &seen);
        let sums: Vec<_> = before.iter().zip(row).map(|(a, b)| self.b.ins().fadd(*a, *b)).collect();
        // Mostly nobody else was there in between.
        let zero = self.b.ins().iconst(types::I32, 0);
        let mut missed = zero;
        let mut tries = Vec::new();
        for ((lane, place), seen) in (0..).zip(places).zip(seen) {
            let sum = self.lane(SCALAR, &sums, lane);
            let [seen, sum] = [seen, sum].map(|value| self.retype(value, types::I32));
            let old = self.b.ins().atomic_cas(flags, *place, seen, sum);
            let differs = self.b.ins().bxor(old, seen);
            missed = self.b.ins().bor(missed, differs);
            tries.push((*place, seen, old));
        }
        let [again, done] = [(); 2].map(|()| self.b.create_block());
        let found: Vec<_> = tries.iter().map(|_| self.b.append_block_param(done, types::I32)).collect();
        let olds: Vec<BlockArg> = tries.iter().map(|(.., old)| (*old).into()).collect();
        self.b.ins().brif(missed, again, &[], done, &olds);
        self.b.seal_block(again);
        self.b.switch_to_block(again);
        let mut olds: Vec<BlockArg> = Vec::new();
        for (lane, (place, seen, old)) in (0..).zip(tries) {
            let value = self.lane(SCALAR, row, lane);
            let value = self.retype(value, types::I32);
            let [value, seen, old] = [value, seen, old].map(|bits| self.b.ins().uextend(types::I64, bits));
            olds.push(self.call(Library::add_float as *const (), &[place, value, seen, old], types::I32).into());
        }
        self.b.ins().jump(done, &olds);
        self.b.seal_block(done);
        self.b.switch_to_block(done);
        let lanes: Vec<_> = places
            .iter()
            .zip(found)
            .map(|(place, old)| {
                let old = self.retype(old, types::F32);
                self.found(id, *place, old)
            })
            .collect();
        Data::Varying(self.gather(SCALAR, &lanes))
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
