//! What the lanes of a subgroup do together.

use super::{CraneliftWriter, Data, Width};
use crate::compile::processor::machine::MachineKernel;
use crate::ir::*;
use cranelift_codegen::ir::immediates::V128Imm;
use cranelift_codegen::ir::{InstBuilder, StackSlotData, StackSlotKind, Value, types};

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    /// The values of active lanes, and what changes nothing for the others.
    fn contributions(&mut self, op: SubgroupOp, scalar: Scalar, row: &[Value]) -> Vec<Value> {
        if self.active.is_none() {
            return row.to_vec();
        }
        let identity = self.constant(op.identity(scalar));
        let identity = self.splat(scalar, identity);
        let active = self.active_mask();
        self.select(scalar, &active, row, &identity)
    }

    pub(super) fn reduce(&mut self, op: SubgroupOp, scalar: Scalar, row: &[Value]) -> Value {
        let mut vectors = self.contributions(op, scalar, row);
        // The upper half goes to the lower one until one lane is left. Sums of floats depend
        // on the order, and the other engines have the same (`Lanes::reduce`).
        while vectors.len() > 1 {
            vectors = self.halve(Width::Vector, op, scalar, vectors);
        }
        let lanes = 0..Self::lanes_in_vector(scalar) as u8;
        let mut lanes: Vec<_> = lanes.map(|lane| self.b.ins().extractlane(vectors[0], lane)).collect();
        while lanes.len() > 1 {
            lanes = self.halve(Width::Scalar, op, scalar, lanes);
        }
        lanes[0]
    }

    /// Puts the upper half of some values together with the lower one.
    fn halve(&mut self, width: Width, op: SubgroupOp, scalar: Scalar, mut values: Vec<Value>) -> Vec<Value> {
        let upper = values.split_off(values.len() / 2);
        let combination = MachineKernel::combination(op);
        let pairs = values.into_iter().zip(upper);
        pairs.map(|(a, b)| self.binary_value(width, scalar, combination, a, b)).collect()
    }

    /// The sum of all lanes up to each one, with or without its own.
    pub(super) fn scan(&mut self, op: SubgroupOp, scalar: Scalar, row: &[Value]) -> Vec<Value> {
        let row = self.contributions(op, scalar, row);
        let mut total = self.constant(op.identity(scalar));
        let lanes = (0..self.lanes).map(|lane| {
            let before = total;
            let value = self.lane(scalar, &row, lane);
            total = self.binary_value(Width::Scalar, scalar, MachineKernel::combination(op), total, value);
            if op == SubgroupOp::ExclusiveAdd { before } else { total }
        });
        let lanes: Vec<_> = lanes.collect();
        self.gather(scalar, &lanes)
    }

    /// Whether any or all of the active lanes have true.
    pub(super) fn vote(&mut self, is_any: bool, a: ValueID) -> Data {
        let mask = self.row(a);
        let active = self.active_mask();
        let voters = if is_any { self.both(&active, &mask) } else { self.without(&active, &mask) };
        let any = self.any(&voters);
        Data::Uniform(if is_any { any } else { self.b.ins().bxor_imm_s(any, 1) })
    }

    /// For each lane the value of another one.
    pub(super) fn shuffle(&mut self, value: ValueID, lane: ValueID) -> Data {
        if let Some(value) = self.uniform(value) {
            return Data::Uniform(value);
        }
        let scalar = self.kernel.scalar(value);
        let row = self.row(value);
        if let Some(sources) = self.uses.constant_lanes(lane, self.lanes) {
            if sources.iter().all(|source| *source == sources[0]) {
                return Data::Uniform(self.lane(scalar, &row, sources[0]));
            }
            return Data::Varying(sources.chunks(4).map(|sources| self.permute(scalar, &row, sources)).collect());
        }
        // Only a look into memory finds a lane by a number.
        let start = self.spill(&row);
        let ty = Self::vector_type(scalar).lane_type();
        if let Some(lane) = self.uniform(lane) {
            let lane = self.b.ins().band_imm_s(lane, self.lanes as i64 - 1);
            let place = self.place(start, lane, 4);
            return Data::Uniform(self.b.ins().load(ty, Self::flags(), place, 0));
        }
        let lane = self.row(lane);
        let mask = self.splat_number(self.lanes as i64 - 1);
        let lane: Vec<_> = lane.iter().map(|vector| self.b.ins().band(*vector, mask)).collect();
        let places = self.places(start, &lane, 4);
        let lanes: Vec<_> = places.iter().map(|place| self.b.ins().load(ty, Self::flags(), *place, 0)).collect();
        Data::Varying(self.gather(scalar, &lanes))
    }

    /// Writes a row to the stack, and gives its place. (All shuffles share it, as nobody looks
    /// twice.)
    fn spill(&mut self, row: &[Value]) -> Value {
        let slot = match self.lookup {
            Some(slot) => slot,
            None => {
                let data = StackSlotData::new(StackSlotKind::ExplicitSlot, self.lanes * 4, 4);
                *self.lookup.insert(self.b.create_sized_stack_slot(data))
            }
        };
        for (index, vector) in (0..).zip(row) {
            self.b.ins().stack_store(types::I64, *vector, slot, index * 16);
        }
        self.b.ins().stack_addr(types::I64, slot, 0)
    }

    /// A vector of the given lanes.
    fn permute(&mut self, scalar: Scalar, row: &[Value], sources: &[u32]) -> Value {
        let mut vectors: Vec<u32> = sources.iter().map(|lane| lane / 4).collect();
        vectors.sort_unstable();
        vectors.dedup();
        if vectors.len() > 2 {
            let lanes: Vec<_> = sources.iter().map(|lane| self.lane(scalar, row, *lane)).collect();
            return self.gather(scalar, &lanes)[0];
        }
        let (a, b) = (vectors[0], vectors[vectors.len() - 1]);
        let bytes = sources.iter().flat_map(|lane| {
            let start = if lane / 4 == a { lane % 4 * 4 } else { 16 + lane % 4 * 4 };
            (0..4).map(move |byte| (start + byte) as u8)
        });
        self.shuffle_bytes(row[a as usize], row[b as usize], &bytes.collect::<Vec<_>>())
    }

    /// Bytes of `a` (0 to 15) and `b` (16 to 31), as a vector like `a`.
    pub(super) fn shuffle_bytes(&mut self, a: Value, b: Value, bytes: &[u8]) -> Value {
        let ty = self.b.func.dfg.value_type(a);
        let (a, b) = (self.retype(a, types::I8X16), self.retype(b, types::I8X16));
        let mask = self.b.func.dfg.immediates.push(V128Imm::from(bytes).into());
        let shuffled = self.b.ins().shuffle(a, b, mask);
        self.retype(shuffled, ty)
    }
}
