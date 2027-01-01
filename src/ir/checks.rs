use super::{Access, BinaryOp, Block, Blocks, Kernel, Local, Operation, Scalar, Statement, Value};
use std::collections::HashMap;

/// Turns checked accesses into plain ones behind comparisons, so that engines only
/// have to load and store.
///
/// A checked load reads element 0 instead of one outside (every buffer has one),
/// and gives zero. That needs no branch, which devices would wait for. Stores and
/// atomic operations stand in an `If`.
pub struct Checks {
    /// Values that are computed before everything else: lengths and constants.
    start: Block,
    lengths: HashMap<u32, Value>,
    constants: HashMap<(Scalar, u64), Value>,
    /// The bits of the values that are constants.
    known: HashMap<Value, u64>,
}

impl Checks {
    pub fn lower(kernel: &mut Kernel) {
        let mut checks =
            Self { start: Block::new(), lengths: HashMap::new(), constants: HashMap::new(), known: HashMap::new() };
        Blocks::each(&kernel.body, &mut |statement| {
            if let Statement::Compute(value, Operation::Constant(_, bits)) = statement {
                checks.known.insert(*value, *bits);
            }
        });
        let body = std::mem::take(&mut kernel.body);
        let body = checks.block(kernel, body);
        kernel.body = checks.start;
        kernel.body.extend(body);
        // What is not checked any more stands behind a comparison.
        kernel.trusted = true;
        Self::pin(kernel);
    }

    fn compute(kernel: &mut Kernel, out: &mut Block, operation: Operation) -> Value {
        let value = kernel.value(kernel.result(&operation));
        out.push(Statement::Compute(value, operation));
        value
    }

    fn constant(&mut self, kernel: &mut Kernel, scalar: Scalar, bits: u64) -> Value {
        if let Some(value) = self.constants.get(&(scalar, bits)) {
            return *value;
        }
        let value = Self::compute(kernel, &mut self.start, Operation::Constant(scalar, bits));
        self.constants.insert((scalar, bits), value);
        value
    }

    fn length(&mut self, kernel: &mut Kernel, buffer: u32) -> Value {
        if let Some(value) = self.lengths.get(&buffer) {
            return *value;
        }
        let value = Self::compute(kernel, &mut self.start, Operation::Length(buffer));
        self.lengths.insert(buffer, value);
        value
    }

    /// Whether `index` is inside, as a value of the kernel.
    fn inside(kernel: &mut Kernel, out: &mut Block, index: Value, length: Value) -> Value {
        Self::compute(kernel, out, Operation::Binary(BinaryOp::Lt, index, length))
    }

    /// A load that reads element 0 where `inside` is false, and gives zero then.
    fn guarded_load(
        &mut self,
        kernel: &mut Kernel,
        out: &mut Block,
        result: Value,
        (index, inside): (Value, Value),
        load: impl FnOnce(Value) -> Operation,
    ) {
        let zero = self.constant(kernel, Scalar::U32, 0);
        let index = Self::compute(kernel, out, Operation::Select(inside, index, zero));
        let loaded = Self::compute(kernel, out, load(index));
        let scalar = kernel.scalar(result);
        let zero = self.constant(kernel, scalar, 0);
        out.push(Statement::Compute(result, Operation::Select(inside, loaded, zero)));
    }

    /// An atomic operation that only happens where `inside` is true, and gives zero
    /// elsewhere.
    fn guarded_atomic(
        &mut self,
        kernel: &mut Kernel,
        out: &mut Block,
        result: Value,
        inside: Value,
        operation: Operation,
    ) {
        let scalar = kernel.scalar(result);
        kernel.locals.push(scalar);
        let local = Local(kernel.locals.len() as u32 - 1);
        let mut then = Block::new();
        let old = Self::compute(kernel, &mut then, operation);
        then.push(Statement::StoreLocal(local, old));
        let zero = self.constant(kernel, scalar, 0);
        out.push(Statement::If(inside, then, vec![Statement::StoreLocal(local, zero)]));
        out.push(Statement::Compute(result, Operation::LoadLocal(local)));
    }

    fn block(&mut self, kernel: &mut Kernel, block: Block) -> Block {
        let mut out = Block::with_capacity(block.len());
        let plain = |access: Access| Access { checked: false, ..access };
        for statement in block {
            match statement {
                Statement::Compute(result, Operation::Load { access, scalar, volatile }) if access.checked => {
                    let length = self.length(kernel, access.buffer);
                    let inside = Self::inside(kernel, &mut out, access.index, length);
                    self.guarded_load(kernel, &mut out, result, (access.index, inside), |index| Operation::Load {
                        access: Access { index, ..plain(access) },
                        scalar,
                        volatile,
                    });
                }
                Statement::Compute(result, Operation::LoadElement { array, index, checked: true }) => {
                    let length = kernel.arrays[array.0 as usize].1;
                    if self.known.get(&index).is_some_and(|index| *index < length as u64) {
                        out.push(Statement::Compute(result, Operation::LoadElement { array, index, checked: false }));
                        continue;
                    }
                    let length = self.constant(kernel, Scalar::U32, length as u64);
                    let inside = Self::inside(kernel, &mut out, index, length);
                    self.guarded_load(kernel, &mut out, result, (index, inside), |index| Operation::LoadElement {
                        array,
                        index,
                        checked: false,
                    });
                }
                Statement::Compute(result, Operation::Atomic { op, access, value }) if access.checked => {
                    let length = self.length(kernel, access.buffer);
                    let inside = Self::inside(kernel, &mut out, access.index, length);
                    let operation = Operation::Atomic { op, access: plain(access), value };
                    self.guarded_atomic(kernel, &mut out, result, inside, operation);
                }
                Statement::Compute(result, Operation::CompareExchange { access, expected, new }) if access.checked => {
                    let length = self.length(kernel, access.buffer);
                    let inside = Self::inside(kernel, &mut out, access.index, length);
                    let operation = Operation::CompareExchange { access: plain(access), expected, new };
                    self.guarded_atomic(kernel, &mut out, result, inside, operation);
                }
                Statement::Store { access, value } if access.checked => {
                    let length = self.length(kernel, access.buffer);
                    let inside = Self::inside(kernel, &mut out, access.index, length);
                    let store = Statement::Store { access: plain(access), value };
                    out.push(Statement::If(inside, vec![store], Block::new()));
                }
                Statement::StoreElement { array, index, value, checked: true } => {
                    let length = kernel.arrays[array.0 as usize].1;
                    let store = Statement::StoreElement { array, index, value, checked: false };
                    if self.known.get(&index).is_some_and(|index| *index < length as u64) {
                        out.push(store);
                        continue;
                    }
                    let length = self.constant(kernel, Scalar::U32, length as u64);
                    let inside = Self::inside(kernel, &mut out, index, length);
                    out.push(Statement::If(inside, vec![store], Block::new()));
                }
                mut other => {
                    for inner in other.blocks_mut() {
                        *inner = self.block(kernel, std::mem::take(inner));
                    }
                    out.push(other);
                }
            }
        }
        out
    }

    /// Marks the loads that indices and the ends of loops are computed from as
    /// volatile.
    ///
    /// Another invocation may write to the memory at any time. An engine that read
    /// such a number twice could compare one and use the other.
    fn pin(kernel: &mut Kernel) {
        let mut definitions: Vec<Option<Operation>> = vec![None; kernel.types.len()];
        let mut locals = vec![Vec::new(); kernel.locals.len()];
        let mut arrays = vec![Vec::new(); kernel.arrays.len()];
        let mut pending = Vec::new();
        Blocks::each(&kernel.body, &mut |statement| match statement {
            Statement::Compute(value, operation) => {
                definitions[value.index()] = Some(*operation);
                match operation {
                    Operation::Load { access, .. }
                    | Operation::Atomic { access, .. }
                    | Operation::CompareExchange { access, .. } => pending.push(access.index),
                    Operation::LoadElement { index, .. } => pending.push(*index),
                    _ => {}
                }
            }
            Statement::StoreLocal(local, value) => locals[local.0 as usize].push(*value),
            Statement::StoreElement { array, index, value, .. } => {
                arrays[array.0 as usize].push(*value);
                pending.push(*index);
            }
            Statement::Store { access, .. } => pending.push(access.index),
            Statement::For { start, end, .. } => pending.extend([*start, *end]),
            _ => {}
        });
        let mut pinned = vec![false; kernel.types.len()];
        while let Some(value) = pending.pop() {
            if std::mem::replace(&mut pinned[value.index()], true) {
                continue;
            }
            match definitions[value.index()] {
                Some(Operation::LoadLocal(local)) => pending.extend(&locals[local.0 as usize]),
                Some(Operation::LoadElement { array, .. }) => pending.extend(&arrays[array.0 as usize]),
                Some(operation) => operation.operands(|operand| pending.push(operand)),
                None => {}
            }
        }
        Blocks::edit(&mut kernel.body, &mut |mut statement| {
            if let Statement::Compute(value, Operation::Load { volatile, .. }) = &mut statement {
                *volatile |= pinned[value.index()];
            }
            Some(statement)
        });
    }
}
