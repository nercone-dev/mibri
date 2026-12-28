//! Who a lane is, and what lanes do together.

use super::PTXWriter;
use crate::ir::*;

impl<'a> PTXWriter<'a> {
    pub(super) fn builtin(&mut self, to: &str, builtin: Builtin) {
        let axis = |axis: u8| ["x", "y", "z"][axis as usize];
        let subgroups = self.kernel.workgroup.iter().product::<u32>().div_ceil(Self::LANES);
        match builtin {
            Builtin::LocalID(a) => self.line(format!("mov.u32 {to}, %tid.{};", axis(a))),
            Builtin::GroupID(a) => self.line(format!("mov.u32 {to}, %ctaid.{};", axis(a))),
            Builtin::GroupCount(a) => self.line(format!("mov.u32 {to}, %nctaid.{};", axis(a))),
            Builtin::Lane => {
                let index = self.index();
                self.line(format!("and.b32 {to}, {index}, {};", Self::LANES - 1));
            }
            Builtin::SubgroupSize => self.line(format!("mov.u32 {to}, {};", Self::LANES)),
            Builtin::SubgroupID => {
                let index = self.index();
                self.line(format!("shr.u32 {to}, {index}, {};", Self::LANES.trailing_zeros()));
            }
            Builtin::SubgroupCount => self.line(format!("mov.u32 {to}, {subgroups};")),
            Builtin::GroupsInRow => self.line(format!("mov.u32 {to}, 1;")),
            Builtin::VertexIndex | Builtin::InstanceIndex => {
                unreachable!("vertex shaders are parts of kernels for this target")
            }
        }
    }

    /// The index of the invocation in its workgroup.
    pub(super) fn index(&mut self) -> String {
        let [width, height, depth] = self.kernel.workgroup;
        let index = self.register("r");
        self.line(format!("mov.u32 {index}, %tid.x;"));
        for (axis, size, below) in [("y", height, width), ("z", depth, width * height)] {
            if size > 1 {
                let at = self.register("r");
                self.line(format!("mov.u32 {at}, %tid.{axis};"));
                self.line(format!("mad.lo.u32 {index}, {at}, {below}, {index};"));
            }
        }
        index
    }

    /// The lanes of the subgroup, all of which take part in what it does
    /// together. The last subgroup of a workgroup may be incomplete.
    pub(super) fn members(&mut self) -> String {
        let invocations = self.kernel.workgroup.iter().product::<u32>();
        if invocations.is_multiple_of(Self::LANES) {
            return "-1".to_owned();
        }
        let whole = invocations / Self::LANES * Self::LANES;
        let (index, last, mask) = (self.index(), self.register("p"), self.register("r"));
        self.line(format!("setp.ge.u32 {last}, {index}, {whole};"));
        self.line(format!("selp.b32 {mask}, {}, -1, {last};", (1u32 << (invocations - whole)) - 1));
        mask
    }

    /// Those of the members in the same square of four lanes. Every lane that a `shfl.sync`
    /// names has to get to it. Derivatives only need their square, and others may go
    /// another way: a shader may ask for them under a condition.
    pub(super) fn square(&mut self, members: &str) -> String {
        let (index, first, mask) = (self.index(), self.register("r"), self.register("r"));
        self.line(format!("and.b32 {first}, {index}, 28;"));
        self.line(format!("shl.b32 {mask}, 15, {first};"));
        self.line(format!("and.b32 {mask}, {mask}, {members};"));
        mask
    }
}
