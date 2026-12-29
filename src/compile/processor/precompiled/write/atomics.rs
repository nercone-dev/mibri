//! Atomic operations.

use super::memory::{LanePlaces, Pattern};
use super::{Data, RustWriter};
use crate::compile::processor::machine::MachineKernel;
use crate::ir::*;

impl<'a> RustWriter<'a> {
    /// The integer that has the bits of a type.
    fn word(scalar: Scalar) -> Scalar {
        match scalar {
            Scalar::F32 => Scalar::U32,
            Scalar::F64 => Scalar::U64,
            other => other,
        }
    }

    /// The place for each lane, and those that may change something.
    fn atomic_places(&self, place: &MemoryPlace) -> LanePlaces {
        match place {
            MemoryPlace::Buffer(address) => self.lane_places(address),
            MemoryPlace::Shared { id, index } => self.shared_places(*id, *index),
        }
    }

    /// The function that changes a number in memory.
    fn change(op: AtomicOp) -> &'static str {
        match op {
            AtomicOp::Load => "load",
            AtomicOp::Store => "store",
            AtomicOp::Add => "add",
            AtomicOp::Sub => "sub",
            AtomicOp::Min => "min",
            AtomicOp::Max => "max",
            AtomicOp::And => "and",
            AtomicOp::Or => "or",
            AtomicOp::Xor => "xor",
            AtomicOp::Exchange => "exchange",
        }
    }

    pub(super) fn atomic(&self, id: ValueID, op: AtomicOp, place: &MemoryPlace, value: ValueID) -> Data {
        let scalar = self.kernel.scalar(id);
        let word = Self::word(scalar);
        let (ty, lanes) = (Self::lane_type(word), self.lanes);
        let change = format!("<{ty} as Atomic>::{}", Self::change(op));
        let row = self.row(value);
        // Lanes that only add to one place do it together. (Not floats, whose sum would be another.)
        if !scalar.is_float()
            && let Some(reduction) = MachineKernel::reduction(op)
            && !self.uses.is_used(id)
            && let MemoryPlace::Buffer(address) = place
            && let Pattern::Same { place, inside } = self.pattern(address, scalar.size())
        {
            let total = self.reduce(reduction, scalar, &row);
            let inside = inside.unwrap_or_else(|| "true".to_owned());
            let old = format!("Memory::atomic_if::<{ty}>({inside}, {place}, {total}, {change})");
            return Data::Varying(self.splat(scalar, &old));
        }
        let LanePlaces { places, mask } = self.atomic_places(place);
        let row = self.bitcast(true, scalar, word, &row);
        let old = match (scalar, op) {
            (Scalar::F32, AtomicOp::Add) => format!("Memory::add_floats::<{lanes}>({mask}, {places}, {row})"),
            _ => format!("Memory::atomic_each::<{ty}, {lanes}>({mask}, {places}, {row}, {change})"),
        };
        Data::Varying(self.bitcast(true, word, scalar, &old))
    }

    pub(super) fn compare_exchange(&self, id: ValueID, place: &MemoryPlace, expected: ValueID, value: ValueID) -> Data {
        let scalar = self.kernel.scalar(id);
        let word = Self::word(scalar);
        let (ty, lanes) = (Self::lane_type(word), self.lanes);
        let [expected, row] = [expected, value].map(|id| self.bitcast(true, scalar, word, &self.row(id)));
        let LanePlaces { places, mask } = self.atomic_places(place);
        let old = format!("Memory::exchange_each::<{ty}, {lanes}>({mask}, {places}, {expected}, {row})");
        Data::Varying(self.bitcast(true, word, scalar, &old))
    }
}
