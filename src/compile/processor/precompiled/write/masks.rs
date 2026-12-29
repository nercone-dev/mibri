//! Which lanes a statement is for.

use super::RustWriter;
use super::variables::Variable;
use crate::ir::*;

impl<'a> RustWriter<'a> {
    pub(super) fn start_masks(&mut self) {
        // The last subgroup of a workgroup may be incomplete.
        let invocations = self.kernel.workgroup.iter().product::<u32>();
        if !invocations.is_multiple_of(self.lanes) {
            let limit = self.splat(Scalar::U32, &format!("{invocations}u32"));
            let mask = format!("<u32 as NumberRows<V>>::lt_row(Lanes::count(first, 1), {limit})");
            self.active = Some(self.new_mask(&mask));
        }
        if self.divergence.returns_diverge() {
            let mask = self.active_mask();
            self.alive = Some(self.new_mask(&mask));
        }
    }

    /// The active lanes as an expression.
    pub(super) fn active_mask(&self) -> String {
        match &self.active {
            Some(active) => active.name.clone(),
            None => format!("Mask::<{}>::splat(!0)", self.lanes),
        }
    }

    /// The active ones among some lanes.
    pub(super) fn active_of(&self, mask: &str) -> String {
        match &self.active {
            Some(active) => format!("V::and({}, {mask})", active.name),
            None => mask.to_owned(),
        }
    }

    /// Whether all lanes are active, if it takes a look to know.
    pub(super) fn all_active(&self) -> Option<String> {
        self.active.as_ref().map(|active| format!("V::all({})", active.name))
    }

    /// Takes the active lanes out of a mask.
    pub(super) fn retire(&mut self, mask: &Variable) {
        let rest = format!("V::without({}, {})", mask.name, self.active_mask());
        self.assign(mask, &rest);
    }
}
