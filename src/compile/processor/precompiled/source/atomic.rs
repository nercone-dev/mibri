//! Atomic operations.

use super::{Data, Reach, RustWriter};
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

    pub(super) fn bits(&self, from: Scalar, to: Scalar, row: &str) -> String {
        self.reinterpret(true, from, to, row)
    }

    fn atomic_places(&self, place: &MemoryPlace) -> (String, String) {
        match place {
            MemoryPlace::Buffer(address) => self.lane_places(address),
            MemoryPlace::Shared { id, index } => self.shared_places(*id, *index),
        }
    }

    pub(super) fn atomic(&mut self, id: ValueID, op: AtomicOp, place: &MemoryPlace, value: ValueID) -> Data {
        let scalar = self.kernel.scalar(id);
        let word = Self::word(scalar);
        let ty = Self::lane_type(word);
        let (function, reduction) = match op {
            AtomicOp::Load => ("load", None),
            AtomicOp::Store => ("store", None),
            AtomicOp::Add => ("add", Some(SubgroupOp::Add)),
            AtomicOp::Sub => ("sub", Some(SubgroupOp::Add)),
            AtomicOp::Min => ("min", Some(SubgroupOp::Min)),
            AtomicOp::Max => ("max", Some(SubgroupOp::Max)),
            AtomicOp::And => ("and", Some(SubgroupOp::And)),
            AtomicOp::Or => ("or", Some(SubgroupOp::Or)),
            AtomicOp::Xor => ("xor", Some(SubgroupOp::Xor)),
            AtomicOp::Exchange => ("exchange", None),
        };
        let function = format!("<{ty} as Atomic>::{function}");
        let row = self.row(value);
        // Lanes that only add to one place do it together.
        if let (Some(reduction), false, MemoryPlace::Buffer(address)) = (reduction, self.used.contains(&id), place)
            && let Reach::Same(place, inside) = self.reach(address, scalar.size())
        {
            let total = self.reduce(reduction, scalar, &row);
            let inside = inside.unwrap_or_else(|| "true".to_owned());
            let old = format!("Memory::atomic_if::<{ty}>({inside}, {place}, {total}, {function})");
            return Data::Varying(self.splat(scalar, &old));
        }
        let (places, mask) = self.atomic_places(place);
        let row = self.bits(scalar, word, &row);
        let old = format!("Memory::atomic_each::<{ty}, {}>({mask}, {places}, {row}, {function})", self.lanes);
        Data::Varying(self.bits(word, scalar, &old))
    }

    pub(super) fn compare_exchange(&self, id: ValueID, place: &MemoryPlace, expected: ValueID, value: ValueID) -> Data {
        let scalar = self.kernel.scalar(id);
        let word = Self::word(scalar);
        let [expected, value] = [expected, value].map(|row| self.bits(scalar, word, &self.row(row)));
        let (places, mask) = self.atomic_places(place);
        let (ty, lanes) = (Self::lane_type(word), self.lanes);
        let old = format!("Memory::exchange_each::<{ty}, {lanes}>({mask}, {places}, {expected}, {value})");
        Data::Varying(self.bits(word, scalar, &old))
    }
}
