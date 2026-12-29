//! Which lanes a statement is for.

use super::CraneliftWriter;
use crate::ir::*;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{InstBuilder, Value, types};
use cranelift_frontend::Variable;

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    pub(super) fn start_masks(&mut self) {
        // The last subgroup of a workgroup may be incomplete.
        let invocations = self.kernel.workgroup.iter().product::<u32>();
        if !invocations.is_multiple_of(self.lanes) {
            let numbers = self.count_lanes(self.frame.first, 1);
            let limit = self.splat_number(invocations as i64);
            let mask = numbers.iter().map(|vector| self.b.ins().icmp(IntCC::UnsignedLessThan, *vector, limit));
            let mask: Vec<_> = mask.collect();
            self.active = Some(self.new_variables(&mask));
        }
        if self.divergence.returns_diverge() {
            let mask = self.active_mask();
            self.alive = Some(self.new_variables(&mask));
        }
    }

    pub(super) fn active_mask(&mut self) -> Vec<Value> {
        match self.active.clone() {
            Some(active) => self.read(&active),
            None => {
                let ones = self.b.func.dfg.constants.insert(vec![0xffu8; 16].into());
                let ones = self.b.ins().vconst(types::I32X4, ones);
                vec![ones; self.vectors_in_row(Scalar::Bool) as usize]
            }
        }
    }

    /// The active ones among some lanes.
    pub(super) fn active_of(&mut self, mask: &[Value]) -> Vec<Value> {
        if self.active.is_none() {
            return mask.to_vec();
        }
        let active = self.active_mask();
        self.both(&active, mask)
    }

    /// Whether all lanes are active, if it takes a look to know.
    pub(super) fn all_active(&mut self) -> Option<Value> {
        self.active.is_some().then(|| {
            let active = self.active_mask();
            self.all(&active)
        })
    }

    /// Takes the active lanes out of a mask.
    pub(super) fn retire(&mut self, mask: &[Variable]) {
        let (old, active) = (self.read(mask), self.active_mask());
        let new = self.without(&old, &active);
        self.assign(mask, &new);
    }

    pub(super) fn both(&mut self, a: &[Value], b: &[Value]) -> Vec<Value> {
        a.iter().zip(b).map(|(a, b)| self.b.ins().band(*a, *b)).collect()
    }

    /// `a` without `b`.
    pub(super) fn without(&mut self, a: &[Value], b: &[Value]) -> Vec<Value> {
        a.iter().zip(b).map(|(a, b)| self.b.ins().band_not(*a, *b)).collect()
    }

    pub(super) fn any(&mut self, mask: &[Value]) -> Value {
        let mut any = mask[0];
        for vector in &mask[1..] {
            any = self.b.ins().bor(any, *vector);
        }
        self.b.ins().vany_true(any)
    }

    pub(super) fn all(&mut self, mask: &[Value]) -> Value {
        let mut all = mask[0];
        for vector in &mask[1..] {
            all = self.b.ins().band(all, *vector);
        }
        self.b.ins().vall_true(all)
    }

    /// Lane by lane `yes` or `no`, as `mask` says.
    pub(super) fn select(&mut self, scalar: Scalar, mask: &[Value], yes: &[Value], no: &[Value]) -> Vec<Value> {
        // Masks have 32 bits for each lane.
        let mask = if Self::is_wide(scalar) {
            mask.iter().flat_map(|vector| self.widen(true, *vector)).collect()
        } else {
            mask.to_vec()
        };
        let ty = Self::vector_type(scalar);
        let row = mask.iter().zip(yes.iter().zip(no)).map(|(mask, (yes, no))| {
            let mask = self.retype(*mask, ty);
            self.b.ins().bitselect(mask, *yes, *no)
        });
        row.collect()
    }
}
