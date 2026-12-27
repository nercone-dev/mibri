//! Which lanes a statement is for.

use super::Emitter;
use crate::ir::*;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{InstBuilder, Value, types};
use cranelift_frontend::Variable;

impl<'a, 'b> Emitter<'a, 'b> {
    /// The last subgroup of a workgroup may be incomplete.
    pub(super) fn start_masks(&mut self) {
        let invocations = self.kernel.workgroup.iter().product::<u32>();
        if !invocations.is_multiple_of(self.lanes) {
            let indices = self.lane_numbers(self.first, 1);
            let limit = self.b.ins().iconst(types::I32, invocations as i64);
            let limit = self.b.ins().splat(types::I32X4, limit);
            let mask: Vec<_> = indices.iter().map(|i| self.b.ins().icmp(IntCC::UnsignedLessThan, *i, limit)).collect();
            self.active = Some(self.variables(&mask));
        }
        if self.analysis.returns_diverge() {
            let mask = self.active_mask();
            self.alive = Some(self.variables(&mask));
        }
    }

    pub(super) fn active_mask(&mut self) -> Vec<Value> {
        match self.active.clone() {
            Some(active) => self.read(&active),
            None => {
                let ones = self.ones();
                vec![ones; self.parts(Scalar::Bool) as usize]
            }
        }
    }

    fn ones(&mut self) -> Value {
        let constant = self.b.func.dfg.constants.insert(vec![0xffu8; 16].into());
        self.b.ins().vconst(types::I32X4, constant)
    }

    pub(super) fn both(&mut self, a: &[Value], b: &[Value]) -> Vec<Value> {
        a.iter().zip(b).map(|(a, b)| self.b.ins().band(*a, *b)).collect()
    }

    /// `a` without `b`.
    pub(super) fn without(&mut self, a: &[Value], b: &[Value]) -> Vec<Value> {
        a.iter().zip(b).map(|(a, b)| self.b.ins().band_not(*a, *b)).collect()
    }

    pub(super) fn any(&mut self, mask: &[Value]) -> Value {
        let mut all = mask[0];
        for part in &mask[1..] {
            all = self.b.ins().bor(all, *part);
        }
        self.b.ins().vany_true(all)
    }

    pub(super) fn all(&mut self, mask: &[Value]) -> Value {
        let mut all = mask[0];
        for part in &mask[1..] {
            all = self.b.ins().band(all, *part);
        }
        self.b.ins().vall_true(all)
    }

    /// A mask of 32 bits per lane for lanes of 64.
    fn widen_mask(&mut self, mask: &[Value]) -> Vec<Value> {
        mask.iter().flat_map(|m| [self.b.ins().swiden_low(*m), self.b.ins().swiden_high(*m)]).collect()
    }

    fn mask_for(&mut self, scalar: Scalar, mask: &[Value]) -> Vec<Value> {
        if Self::is_wide(scalar) { self.widen_mask(mask) } else { mask.to_vec() }
    }

    /// Lane by lane `yes` or `no`, as `mask` says.
    pub(super) fn blend(&mut self, scalar: Scalar, mask: &[Value], yes: &[Value], no: &[Value]) -> Vec<Value> {
        let mask = self.mask_for(scalar, mask);
        let ty = Self::vector_type(scalar);
        let out = mask.iter().zip(yes.iter().zip(no)).map(|(mask, (yes, no))| {
            let mask = self.retype(*mask, ty);
            self.b.ins().bitselect(mask, *yes, *no)
        });
        out.collect()
    }

    /// Takes the active lanes out of a mask.
    pub(super) fn retire(&mut self, mask: &[Variable]) {
        let (old, active) = (self.read(mask), self.active_mask());
        let new = self.without(&old, &active);
        self.assign(mask, &new);
    }

    pub(super) fn choose(&mut self, mask: Option<&[Value]>, lane: u32, yes: Value, no: Value) -> Value {
        let Some(mask) = mask else { return yes };
        let taken = self.lane(Scalar::Bool, mask, lane);
        self.b.ins().select(taken, yes, no)
    }

    /// Whether all lanes are active, if it takes a look to know.
    pub(super) fn all_active(&mut self) -> Option<Value> {
        self.active.is_some().then(|| {
            let active = self.active_mask();
            self.all(&active)
        })
    }

    pub(super) fn condition(&mut self, a: Option<Value>, b: Option<Value>) -> Option<Value> {
        match (a, b) {
            (Some(a), Some(b)) => Some(self.b.ins().band(a, b)),
            (a, b) => a.or(b),
        }
    }
}
