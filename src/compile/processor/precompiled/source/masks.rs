//! Which lanes a statement is for.

use super::{RustWriter, Variable};
use crate::ir::*;

impl<'a> RustWriter<'a> {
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

    pub(super) fn splat(&self, scalar: Scalar, value: &str) -> String {
        if scalar == Scalar::Bool {
            format!("Mask::<{}>::all_or_none({value})", self.lanes)
        } else {
            format!("<{}>::splat({value})", self.row_type(scalar))
        }
    }

    /// Takes the active lanes out of a mask.
    pub(super) fn retire(&mut self, mask: &Variable) {
        let rest = format!("V::without({}, {})", mask.name, self.active_mask());
        self.assign(mask, &rest);
    }

    /// Writes a block that is left out if no lane of the mask is set.
    pub(super) fn masked(&mut self, block: &Block, mask: Variable) {
        let any = format!("V::any({})", mask.name);
        if self.is_machine {
            let (first, merge) = (self.new_part(), self.new_part());
            self.jump_if(&any, first);
            self.jump(merge);
            self.place(first);
            self.nested(block, Some(mask), merge);
            self.place(merge);
        } else {
            let end = self.new_target();
            self.braces(&format!("if {any} {{ "), end, "", |this| {
                this.nested(block, Some(mask), end);
            });
            self.line("}");
        }
    }

    /// Whether all lanes are active, if it takes a look to know.
    pub(super) fn all_active(&self) -> Option<String> {
        self.active.as_ref().map(|active| format!("V::all({})", active.name))
    }
}
