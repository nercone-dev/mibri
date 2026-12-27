//! What the lanes of a subgroup do together.

use super::{Data, Emitter, Width};
use crate::ir::*;
use cranelift_codegen::ir::{InstBuilder, StackSlotData, StackSlotKind, Value, types};

impl<'a, 'b> Emitter<'a, 'b> {
    const fn combination(op: SubgroupOp) -> BinaryOp {
        match op {
            SubgroupOp::Add | SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd => BinaryOp::Add,
            SubgroupOp::Mul => BinaryOp::Mul,
            SubgroupOp::Min => BinaryOp::Min,
            SubgroupOp::Max => BinaryOp::Max,
            SubgroupOp::And => BinaryOp::And,
            SubgroupOp::Or => BinaryOp::Or,
            SubgroupOp::Xor => BinaryOp::Xor,
        }
    }

    /// The values of active lanes, and what changes nothing for the others.
    fn contributions(&mut self, op: SubgroupOp, scalar: Scalar, parts: &[Value]) -> Vec<Value> {
        if self.active.is_none() {
            return parts.to_vec();
        }
        let identity = self.constant(op.identity(scalar));
        let identity = self.splat(scalar, identity);
        let active = self.active_mask();
        self.blend(scalar, &active, parts, &identity)
    }

    pub(super) fn reduce(&mut self, op: SubgroupOp, scalar: Scalar, parts: &[Value]) -> Value {
        let combination = Self::combination(op);
        let mut parts = self.contributions(op, scalar, parts);
        // The upper half goes to the lower one until one lane is left. Sums of floats depend
        // on the order, and the other engines have the same (`Lanes::reduce`).
        while parts.len() > 1 {
            let upper = parts.split_off(parts.len() / 2);
            let pairs = parts.into_iter().zip(upper);
            parts = pairs.map(|(a, b)| self.binary_part(Width::Vector, scalar, combination, a, b)).collect();
        }
        let mut lanes: Vec<_> =
            (0..Self::per_part(scalar)).map(|lane| self.b.ins().extractlane(parts[0], lane as u8)).collect();
        while lanes.len() > 1 {
            let upper = lanes.split_off(lanes.len() / 2);
            let pairs = lanes.into_iter().zip(upper);
            lanes = pairs.map(|(a, b)| self.binary_part(Width::Scalar, scalar, combination, a, b)).collect();
        }
        lanes[0]
    }

    pub(super) fn scan(&mut self, op: SubgroupOp, scalar: Scalar, parts: &[Value]) -> Vec<Value> {
        let parts = self.contributions(op, scalar, parts);
        let mut total = self.constant(op.identity(scalar));
        let lanes: Vec<_> = (0..self.lanes)
            .map(|lane| {
                let before = total;
                let value = self.lane(scalar, &parts, lane);
                total = self.binary_part(Width::Scalar, scalar, BinaryOp::Add, total, value);
                if op == SubgroupOp::ExclusiveAdd { before } else { total }
            })
            .collect();
        self.gather(scalar, &lanes)
    }

    pub(super) fn shuffle(&mut self, scalar: Scalar, value: ValueID, lane: ValueID) -> Data {
        if let Some(value) = self.uniform(value) {
            return Data::Uniform(value);
        }
        let parts = self.varying(value);
        let known: Option<Vec<u32>> =
            (0..self.lanes).map(|l| self.uses.known(lane, l, 4).map(|c| c.bits as u32 % self.lanes)).collect();
        if let Some(sources) = known {
            if sources.iter().all(|source| *source == sources[0]) {
                return Data::Uniform(self.lane(scalar, &parts, sources[0]));
            }
            let shuffled = sources.chunks(4).map(|sources| self.permute(scalar, &parts, sources));
            return Data::Varying(shuffled.collect());
        }
        // Only a look into memory finds a lane by a number. (All shuffles share it, as
        // nobody looks twice.)
        let slot = match self.lookup {
            Some(slot) => slot,
            None => {
                let data = StackSlotData::new(StackSlotKind::ExplicitSlot, self.lanes * 4, 4);
                *self.lookup.insert(self.b.create_sized_stack_slot(data))
            }
        };
        for (index, part) in (0..).zip(&parts) {
            self.b.ins().stack_store(types::I64, *part, slot, index * 16);
        }
        let start = self.b.ins().stack_addr(types::I64, slot, 0);
        let ty = Self::vector_type(scalar).lane_type();
        if let Some(lane) = self.uniform(lane) {
            let lane = self.b.ins().band_imm_s(lane, self.lanes as i64 - 1);
            let place = self.array_element(start, lane, 4);
            return Data::Uniform(self.b.ins().load(ty, Self::flags(), place, 0));
        }
        let lane = self.varying(lane);
        let mask = self.b.ins().iconst(types::I32, self.lanes as i64 - 1);
        let mask = self.b.ins().splat(types::I32X4, mask);
        let lane: Vec<_> = lane.iter().map(|l| self.b.ins().band(*l, mask)).collect();
        let places = self.array_addresses(start, &lane, 4);
        let lanes: Vec<_> = places.iter().map(|place| self.b.ins().load(ty, Self::flags(), *place, 0)).collect();
        Data::Varying(self.gather(scalar, &lanes))
    }

    /// A vector of the given lanes.
    fn permute(&mut self, scalar: Scalar, parts: &[Value], sources: &[u32]) -> Value {
        let mut from: Vec<u32> = sources.iter().map(|lane| lane / 4).collect();
        from.sort_unstable();
        from.dedup();
        if from.len() > 2 {
            let lanes: Vec<_> = sources.iter().map(|lane| self.lane(scalar, parts, *lane)).collect();
            return self.gather(scalar, &lanes)[0];
        }
        let (a, b) = (from[0], from[from.len() - 1]);
        let bytes = sources.iter().flat_map(|lane| {
            let start = if lane / 4 == a { lane % 4 * 4 } else { 16 + lane % 4 * 4 };
            (0..4).map(move |byte| (start + byte) as u8)
        });
        self.shuffle_bytes(parts[a as usize], parts[b as usize], &bytes.collect::<Vec<_>>())
    }
}
