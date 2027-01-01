use super::{Axis, Block, Blocks, Bound, Kernel, Local, Operation, Scalar, Shape, Statement, Tidy, Value};
use std::collections::HashSet;

/// Turns a kernel for one invocation into one for a row of them: processors go
/// through the invocations along x in a loop of the kernel itself.
pub struct Rows;

impl Rows {
    pub fn lower(kernel: &mut Kernel) {
        assert!(kernel.shape == Shape::Invocation, "a kernel is turned into rows once");
        // A variable starts as zero in each invocation, and not only in the first one.
        for (number, _) in (0..).zip(Tidy::early(kernel)).filter(|(_, early)| *early) {
            let scalar = kernel.locals[number as usize];
            let zero = kernel.value(scalar);
            let constant = Statement::Compute(zero, Operation::Constant(scalar, 0));
            kernel.body.splice(0..0, [constant, Statement::StoreLocal(Local(number), zero)]);
        }
        let mut start = Block::new();
        let mut value = |scalar, operation| {
            let value = kernel.value(scalar);
            if let Some(operation) = operation {
                start.push(Statement::Compute(value, operation));
            }
            value
        };
        let first = value(Scalar::U32, Some(Operation::Bound(Bound::Start)));
        let end = value(Scalar::U32, Some(Operation::Bound(Bound::End)));
        let counter = value(Scalar::U32, None);

        // What is the same for the whole row is computed once, before it.
        let mut same: HashSet<Value> = HashSet::new();
        let mut positions = HashSet::new();
        let mut body = Block::new();
        for statement in std::mem::take(&mut kernel.body) {
            match &statement {
                Statement::Compute(result, Operation::Id(Axis::X)) => {
                    positions.insert(*result);
                }
                Statement::Compute(result, operation) if operation.is_pure() => {
                    let mut stays = true;
                    operation.operands(|operand| stays &= same.contains(&operand));
                    if stays {
                        same.insert(*result);
                        start.push(statement);
                    } else {
                        body.push(statement);
                    }
                }
                _ => body.push(statement),
            }
        }
        Blocks::edit(&mut body, &mut |statement| match statement {
            Statement::Compute(result, Operation::Id(Axis::X)) => {
                positions.insert(result);
                None
            }
            other => Some(other),
        });
        Blocks::substitute(&mut body, &|value| positions.contains(&value).then_some(counter));

        start.push(Statement::For { counter, start: first, end, body });
        kernel.body = start;
        kernel.shape = Shape::Row;
    }
}
