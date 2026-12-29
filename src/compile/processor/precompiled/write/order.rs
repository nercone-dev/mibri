//! The sums that may be added up in any order.

use crate::ir::*;
use std::collections::{HashMap, HashSet};

/// Finds the operations that add something to a variable whose sums have no order
/// ([`Local::any_order`]). The compiler may rearrange these, and so makes vectors of loops that
/// add up floats.
#[derive(Default)]
pub(super) struct Order {
    /// What each value adds up: a variable with something added to it, or multiplied with it.
    sums: HashMap<ValueID, Sum>,
}

#[derive(Clone, Copy)]
struct Sum {
    variable: LocalID,
    /// The sum before the last operation, if there is one before.
    before: Option<ValueID>,
    /// Whether it is multiplied. `None` for what was just read from the variable.
    is_product: Option<bool>,
}

impl Order {
    pub fn free(kernel: &Kernel) -> HashSet<ValueID> {
        let mut free = HashSet::new();
        if !kernel.locals.iter().any(|local| local.any_order) {
            return free;
        }
        let mut order = Self::default();
        Statement::walk(&kernel.body, &mut |statement| match statement {
            Statement::Let(id, Op::LoadLocal { id: variable, index: None }) => {
                if kernel.locals[variable.0 as usize].any_order {
                    order.sums.insert(*id, Sum { variable: *variable, before: None, is_product: None });
                }
            }
            Statement::Let(id, op) => order.add(*id, op),
            Statement::StoreLocal { id, index: None, value } => {
                // All operations between what the variable held and what it will hold. (A round may add
                // several numbers, one after the other.)
                let mut next = order.sums.get(value).filter(|sum| sum.variable == *id).map(|_| *value);
                while let Some(value) = next {
                    let before = order.sums.get(&value).and_then(|sum| sum.before);
                    if before.is_none() || !free.insert(value) {
                        break;
                    }
                    next = before;
                }
            }
            _ => {}
        });
        free
    }

    /// Notes an operation that continues a sum. (A sum that is multiplied later is neither one nor the
    /// other.)
    fn add(&mut self, id: ValueID, op: &Op) {
        let (candidates, is_product) = match op {
            Op::Binary(BinaryOp::Add, a, b) => ([Some(*a), Some(*b)], false),
            Op::Binary(BinaryOp::Mul, a, b) => ([Some(*a), Some(*b)], true),
            Op::Binary(BinaryOp::Sub, a, _) => ([Some(*a), None], false),
            Op::Fma(_, _, c) => ([Some(*c), None], false),
            _ => return,
        };
        let before = candidates.into_iter().flatten().find_map(|id| Some((id, *self.sums.get(&id)?)));
        if let Some((before, sum)) = before
            && sum.is_product.is_none_or(|known| known == is_product)
        {
            let sum = Sum { variable: sum.variable, before: Some(before), is_product: Some(is_product) };
            self.sums.insert(id, sum);
        }
    }
}
