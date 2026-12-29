//! What the lanes of a subgroup do together.

use super::PTXWriter;
use crate::ir::*;

impl<'a> PTXWriter<'a> {
    pub(super) fn shuffle(&mut self, to: &str, a: ValueID, lane: ValueID) {
        let is_neighbour = self.neighbours.contains(&lane);
        let (a, lane, mut mask) = (self.value(a), self.operand(lane), self.members());
        if is_neighbour {
            mask = self.square(&mask);
        }
        self.line(format!("shfl.sync.idx.b32 {to}, {a}, {lane}, {}, {mask};", Self::LANES - 1));
    }

    /// Whether any or all lanes have true.
    pub(super) fn vote(&mut self, to: &str, is_any: bool, a: ValueID) {
        let name = if is_any { "any" } else { "all" };
        let (a, mask) = (self.value(a), self.members());
        self.line(format!("vote.sync.{name}.pred {to}, {a}, {mask};"));
    }

    /// Whether the operation gives the number of a lane in the same square of
    /// four: the own number with the last two bits changed.
    pub(super) fn is_neighbour(&self, op: BinaryOp, a: ValueID, b: ValueID) -> bool {
        op == BinaryOp::Xor
            && self.lanes.contains(&a)
            && self.constants[b.0 as usize].is_some_and(|constant| constant.bits < 4)
    }

    /// The mask of the lanes of the subgroup, all of which take part in what it
    /// does together. The last subgroup of a workgroup may be incomplete.
    fn members(&mut self) -> String {
        let invocations = self.kernel.workgroup.iter().product::<u32>();
        if invocations.is_multiple_of(Self::LANES) {
            return "-1".to_owned();
        }
        let whole = invocations / Self::LANES * Self::LANES;
        let (index, last, mask) = (self.invocation_index(), self.register("p"), self.register("r"));
        self.line(format!("setp.ge.u32 {last}, {index}, {whole};"));
        self.line(format!("selp.b32 {mask}, {}, -1, {last};", (1u32 << (invocations - whole)) - 1));
        mask
    }

    /// Those of the members in the same square of four lanes. Every lane that a `shfl.sync`
    /// names has to get to it. Derivatives only need their square, and others may go
    /// another way: a shader may ask for them under a condition.
    fn square(&mut self, members: &str) -> String {
        let (index, first, mask) = (self.invocation_index(), self.register("r"), self.register("r"));
        self.line(format!("and.b32 {first}, {index}, 28;"));
        self.line(format!("shl.b32 {mask}, 15, {first};"));
        self.line(format!("and.b32 {mask}, {mask}, {members};"));
        mask
    }
}
