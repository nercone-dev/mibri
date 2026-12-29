//! Conversions between types.

use super::{CWriter, Dialect};
use crate::ir::*;

impl<'a> CWriter<'a> {
    pub(super) fn cast(&self, to: Scalar, a: ValueID) -> String {
        let (from, name, a) = (self.kernel.scalar(a), self.type_name(to), self.value(a));
        match (self.dialect, from, to) {
            _ if from.is_float() && to.is_integer() => format!("mibri_saturate<{name}>({a})"),
            (Dialect::Metal, Scalar::F32, Scalar::F16) => format!("mibri_narrow({a})"),
            _ => format!("({name}){a}"),
        }
    }

    pub(super) fn bitcast(&self, to: Scalar, a: ValueID) -> String {
        self.dialect.bitcast(to, &self.value(a))
    }
}
