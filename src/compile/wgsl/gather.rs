use crate::ir::{Block, Kernel, Operation, Statement, Value};
use std::collections::HashMap;

/// Brings the stores to the parts of one element together.
///
/// Each part of an element, as the four bytes of a pixel, is stored behind a
/// comparison of its own ([`crate::ir::Checks`]). Here equal comparisons become one,
/// and what stands behind it one block, where the writer finds stores that fill
/// a whole word.
pub struct Gather {
    /// The value that stands for each one that is computed a second time.
    alias: HashMap<Value, Value>,
}

impl Gather {
    pub fn run(kernel: &mut Kernel) {
        let body = std::mem::take(&mut kernel.body);
        kernel.body = Self { alias: HashMap::new() }.block(body);
    }

    fn block(&mut self, block: Block) -> Block {
        let mut known: HashMap<Operation, Value> = HashMap::new();
        let mut out = Block::with_capacity(block.len());
        // Where the last statement that is not pure stands, if it is an `If` that
        // another one can be joined to. What is computed after it has no effects, and
        // does not depend on it: it can as well happen before.
        let mut open: Option<usize> = None;
        for mut statement in block {
            statement.operands_mut(|value| *value = self.alias.get(value).copied().unwrap_or(*value));
            match statement {
                Statement::Compute(value, operation) if operation.is_pure() => match known.get(&operation) {
                    Some(first) => {
                        self.alias.insert(value, *first);
                    }
                    None => {
                        known.insert(operation, value);
                        match &mut open {
                            Some(at) => {
                                out.insert(*at, Statement::Compute(value, operation));
                                *at += 1;
                            }
                            None => out.push(Statement::Compute(value, operation)),
                        }
                    }
                },
                Statement::If(condition, then, otherwise) => {
                    let joined = open.filter(|_| otherwise.is_empty()).and_then(|at| match &mut out[at] {
                        Statement::If(other, block, _) if *other == condition => Some(block),
                        _ => None,
                    });
                    match joined {
                        Some(block) => block.extend(then),
                        None => {
                            open = otherwise.is_empty().then_some(out.len());
                            out.push(Statement::If(condition, then, otherwise));
                        }
                    }
                }
                other => {
                    open = None;
                    out.push(other);
                }
            }
        }
        // (After joining, so that what was joined is looked at as one block.)
        for statement in &mut out {
            for inner in statement.blocks_mut() {
                *inner = self.block(std::mem::take(inner));
            }
        }
        out
    }
}
