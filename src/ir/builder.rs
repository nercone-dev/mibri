use super::{
    Access, Arithmetic, Array, AtomicOp, BinaryOp, Block, Kernel, Local, Operation, Parameter, Scalar, Shape,
    Statement, Tidy, UnaryOp, Value,
};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

/// A block that is being recorded.
#[derive(Default)]
struct Frame {
    statements: Block,
    /// Whether what follows can never run: the block was left.
    dead: bool,
    /// The values of pure operations of this block, so that each is computed once.
    known: HashMap<Operation, Value>,
    /// Loads whose place has not been stored to since: (buffer, index, offset) and
    /// the value.
    fresh: Vec<((u32, Value, u32), Value)>,
}

/// Records a kernel, and simplifies it on the way.
///
/// The kernel language works on the builder of the current thread
/// ([`Builder::with`]), which exists while [`Builder::record`] runs.
pub struct Builder {
    kernel: Kernel,
    /// The operation of each value; `None` for the counters of loops.
    definitions: Vec<Option<Operation>>,
    frames: Vec<Frame>,
    /// How many scopes are open in which accesses are not checked.
    unchecked: u32,
    /// Whether the kernel is recorded as it is written ([`Builder::plainly`]).
    plain: bool,
}

thread_local! {
    static CURRENT: RefCell<Option<Builder>> = const { RefCell::new(None) };
    /// Whether the kernels that this thread records are recorded plainly.
    static PLAIN: Cell<bool> = const { Cell::new(false) };
}

/// Puts the builder of the kernel around this one back, also after a panic.
struct Recording(Option<Builder>);

impl Drop for Recording {
    fn drop(&mut self) {
        CURRENT.with(|current| *current.borrow_mut() = self.0.take());
    }
}

impl Builder {
    fn new() -> Self {
        let kernel = Kernel {
            shape: Shape::Invocation,
            parameters: Vec::new(),
            types: Vec::new(),
            locals: Vec::new(),
            arrays: Vec::new(),
            body: Block::new(),
            trusted: false,
        };
        Self { kernel, definitions: Vec::new(), frames: vec![Frame::default()], unchecked: 0, plain: PLAIN.get() }
    }

    /// Runs `record`, and gives the kernel that it described with the kernel
    /// language.
    pub fn record(record: impl FnOnce()) -> Kernel {
        let recording = Recording(CURRENT.with(|current| current.borrow_mut().replace(Self::new())));
        record();
        let builder = CURRENT.with(|current| current.borrow_mut().take());
        drop(recording);
        builder.expect("a recording ends once").finish()
    }

    /// Runs `work`, and records the kernels that this thread meets in it as they
    /// are written: nothing is folded, shared or left out. Such a kernel computes
    /// the same as the simplified one, which is what tests compare.
    pub fn plainly<R>(work: impl FnOnce() -> R) -> R {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                PLAIN.set(self.0);
            }
        }
        let _restore = Restore(PLAIN.replace(true));
        work()
    }

    /// Runs `work` with the builder of the kernel that this thread records.
    ///
    /// # Panics
    ///
    /// If no kernel is being recorded: values of kernels exist only then.
    pub fn with<R>(work: impl FnOnce(&mut Self) -> R) -> R {
        CURRENT.with(|current| {
            let mut current = current.borrow_mut();
            work(current.as_mut().expect("values of a kernel exist only while a kernel is recorded"))
        })
    }

    fn frame(&mut self) -> &mut Frame {
        self.frames.last_mut().expect("the body of a kernel stays open")
    }

    /// Whether what is recorded now can never run.
    pub fn is_dead(&self) -> bool {
        self.frames.last().is_some_and(|frame| frame.dead)
    }

    pub fn scalar(&self, value: Value) -> Scalar {
        self.kernel.scalar(value)
    }

    /// The bits of a value that is a constant.
    pub fn constant_of(&self, value: Value) -> Option<u64> {
        match self.definitions.get(value.index()) {
            Some(Some(Operation::Constant(_, bits))) => Some(*bits),
            _ => None,
        }
    }

    /// Adds a parameter, and gives its number.
    pub fn parameter(&mut self, parameter: Parameter) -> u32 {
        self.kernel.parameters.push(parameter);
        self.kernel.parameters.len() as u32 - 1
    }

    /// The value of an operation, which is added unless the block has it already.
    pub fn compute(&mut self, operation: Operation) -> Value {
        if self.is_dead() {
            return Value::NONE;
        }
        let pure = operation.is_pure() && !self.plain;
        if pure && let Some(value) = self.frames.iter().rev().find_map(|frame| frame.known.get(&operation)) {
            return *value;
        }
        let scalar = self.kernel.result(&operation);
        let value = self.kernel.value(scalar);
        self.definitions.push(Some(operation));
        let frame = self.frame();
        frame.statements.push(Statement::Compute(value, operation));
        if pure {
            frame.known.insert(operation, value);
        }
        value
    }

    pub fn constant(&mut self, scalar: Scalar, bits: u64) -> Value {
        self.compute(Operation::Constant(scalar, bits & scalar.mask()))
    }

    /// Whether a result that was computed on this machine is the same on every
    /// other one. Which NaN an operation gives depends on the processor, and a
    /// kernel has to be the same wherever it is recorded: a build script may run
    /// on another machine than the program.
    fn is_portable(scalar: Scalar, bits: u64) -> bool {
        match scalar {
            Scalar::F32 => !f32::from_bits(bits as u32).is_nan(),
            Scalar::F64 => !f64::from_bits(bits).is_nan(),
            _ => true,
        }
    }

    pub fn unary(&mut self, op: UnaryOp, a: Value) -> Value {
        if self.plain {
            return self.compute(Operation::Unary(op, a));
        }
        let scalar = self.scalar(a);
        // The sign is a bit, whatever the number is.
        let bitwise = matches!(op, UnaryOp::Neg | UnaryOp::Abs);
        if let Some(bits) = self.constant_of(a)
            && let Some(result) = Arithmetic::unary(op, scalar, bits)
            && (bitwise || Self::is_portable(scalar, result))
        {
            return self.constant(scalar, result);
        }
        self.compute(Operation::Unary(op, a))
    }

    pub fn binary(&mut self, op: BinaryOp, mut a: Value, mut b: Value) -> Value {
        if self.plain {
            return self.compute(Operation::Binary(op, a, b));
        }
        let scalar = self.scalar(a);
        let (x, mut y) = (self.constant_of(a), self.constant_of(b));
        if let (Some(x), Some(y)) = (x, y)
            && let Some(result) = Arithmetic::binary(op, scalar, x, y)
            && (op.is_comparison() || Self::is_portable(scalar, result))
        {
            let scalar = if op.is_comparison() { Scalar::Bool } else { scalar };
            return self.constant(scalar, result);
        }
        // One order for both ways to write the same, with a constant last.
        let commutes = matches!(
            op,
            BinaryOp::Add | BinaryOp::Mul | BinaryOp::And | BinaryOp::Or | BinaryOp::Xor | BinaryOp::Eq | BinaryOp::Ne
        );
        if commutes && (x.is_some() || (y.is_none() && a.0 > b.0)) {
            (a, b, y) = (b, a, x);
        }
        if let Some(y) = y {
            let one = match scalar {
                Scalar::F32 => 1f32.to_bits() as u64,
                Scalar::F64 => 1f64.to_bits(),
                _ => 1,
            };
            let exact = !scalar.is_float();
            match op {
                BinaryOp::Mul | BinaryOp::Div if y == one => return a,
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Or | BinaryOp::Xor | BinaryOp::Shl | BinaryOp::Shr
                    if exact && y == 0 =>
                {
                    return a;
                }
                BinaryOp::Mul | BinaryOp::And if exact && y == 0 => return b,
                BinaryOp::And if y == scalar.mask() => return a,
                _ => {}
            }
        }
        self.compute(Operation::Binary(op, a, b))
    }

    pub fn select(&mut self, condition: Value, a: Value, b: Value) -> Value {
        if self.plain {
            return self.compute(Operation::Select(condition, a, b));
        }
        match self.constant_of(condition) {
            Some(0) => b,
            Some(_) => a,
            None if a == b => a,
            None => self.compute(Operation::Select(condition, a, b)),
        }
    }

    pub fn cast(&mut self, a: Value, to: Scalar) -> Value {
        let from = self.scalar(a);
        if from == to {
            return a;
        }
        if self.plain {
            return self.compute(Operation::Cast(a, to));
        }
        if let Some(bits) = self.constant_of(a)
            && let Some(result) = Arithmetic::cast(from, to, bits)
            && Self::is_portable(to, result)
        {
            return self.constant(to, result);
        }
        self.compute(Operation::Cast(a, to))
    }

    pub fn bitcast(&mut self, a: Value, to: Scalar) -> Value {
        if self.scalar(a) == to {
            return a;
        }
        match self.constant_of(a).filter(|_| !self.plain) {
            Some(bits) => self.constant(to, bits),
            None => self.compute(Operation::Bitcast(a, to)),
        }
    }

    /// Opens or closes a scope in which accesses are not checked.
    ///
    /// # Safety
    ///
    /// As [`crate::kernel::Bounds::unchecked`], for what is recorded in the scope.
    pub unsafe fn set_unchecked(&mut self, on: bool) {
        self.kernel.trusted |= on;
        self.unchecked = if on { self.unchecked + 1 } else { self.unchecked.saturating_sub(1) };
    }

    fn access(&self, buffer: u32, index: Value, offset: u32) -> Access {
        Access { buffer, index, displacement: 0, offset, checked: self.unchecked == 0 }
    }

    pub fn load(&mut self, buffer: u32, index: Value, offset: u32, scalar: Scalar) -> Value {
        let access = self.access(buffer, index, offset);
        let value = self.compute(Operation::Load { access, scalar, volatile: false });
        if !self.is_dead() {
            self.frame().fresh.push(((buffer, index, offset), value));
        }
        value
    }

    /// Stores a value, unless it is the one that was just loaded from the place:
    /// assigning to one field of an element writes the others back.
    pub fn store(&mut self, buffer: u32, index: Value, offset: u32, value: Value) {
        let access = self.access(buffer, index, offset);
        let place = (buffer, index, offset);
        let plain = self.plain;
        let frame = self.frame();
        if frame.dead || (frame.fresh.contains(&(place, value)) && !plain) {
            return;
        }
        // Other fields of the same element lie elsewhere; everything else may be
        // the same memory.
        frame.fresh.retain(|(other, _)| other.0 == buffer && other.1 == index && other.2 != offset);
        frame.statements.push(Statement::Store { access, value });
    }

    pub fn atomic(&mut self, op: AtomicOp, buffer: u32, index: Value, offset: u32, value: Value) -> Value {
        let access = self.access(buffer, index, offset);
        self.frame().fresh.clear();
        self.compute(Operation::Atomic { op, access, value })
    }

    pub fn compare_exchange(&mut self, buffer: u32, index: Value, offset: u32, expected: Value, new: Value) -> Value {
        let access = self.access(buffer, index, offset);
        self.frame().fresh.clear();
        self.compute(Operation::CompareExchange { access, expected, new })
    }

    pub fn local(&mut self, scalar: Scalar) -> Local {
        self.kernel.locals.push(scalar);
        Local(self.kernel.locals.len() as u32 - 1)
    }

    pub fn array(&mut self, scalar: Scalar, length: u32) -> Array {
        self.kernel.arrays.push((scalar, length));
        Array(self.kernel.arrays.len() as u32 - 1)
    }

    pub fn load_element(&mut self, array: Array, index: Value) -> Value {
        self.compute(Operation::LoadElement { array, index, checked: self.unchecked == 0 })
    }

    pub fn store_element(&mut self, array: Array, index: Value, value: Value) {
        self.push(Statement::StoreElement { array, index, value, checked: self.unchecked == 0 });
    }

    /// Adds a statement, unless it can never run.
    pub fn push(&mut self, statement: Statement) {
        let frame = self.frame();
        if !frame.dead {
            frame.fresh.clear();
            frame.statements.push(statement);
        }
    }

    /// Adds a `Break`, `Continue` or `Return`: what follows in this block never runs.
    pub fn exit(&mut self, statement: Statement) {
        self.push(statement);
        self.frame().dead = true;
    }

    /// Starts a block.
    pub fn open(&mut self) {
        let dead = self.is_dead();
        self.frames.push(Frame { dead, ..Frame::default() });
    }

    /// Ends a block, and gives its statements and whether its end can be reached.
    pub fn close(&mut self) -> (Block, bool) {
        assert!(self.frames.len() > 1, "a block is closed as often as opened");
        let frame = self.frames.pop().expect("checked above");
        (frame.statements, !frame.dead)
    }

    fn finish(mut self) -> Kernel {
        assert!(self.frames.len() == 1, "every block of a kernel is closed");
        self.kernel.body = self.frames.pop().expect("checked above").statements;
        if !self.plain {
            Tidy::run(&mut self.kernel);
        }
        self.kernel
    }
}

/// An `if` whose two blocks are recorded one after the other.
///
/// What the blocks leave in variables, and what they give, are lists of values
/// that [`Branch::finish`] merges.
pub struct Branch {
    condition: Value,
    then: Option<(Block, bool, Vec<Value>)>,
}

impl Branch {
    /// Pure statements up to this number are computed on both ways, and chosen from.
    const SPECULATED: usize = 6;

    /// Starts the block for a true condition.
    pub fn new(builder: &mut Builder, condition: Value) -> Self {
        builder.open();
        Self { condition, then: None }
    }

    /// Ends the first block, at whose end `values` hold, and starts the second.
    pub fn otherwise(&mut self, builder: &mut Builder, values: Vec<Value>) {
        let (block, live) = builder.close();
        self.then = Some((block, live, values));
        builder.open();
    }

    /// Ends the second block, at whose end `values` hold, and gives what holds
    /// after the `if`.
    pub fn finish(self, builder: &mut Builder, values: Vec<Value>) -> Vec<Value> {
        let (mut otherwise, other_live) = builder.close();
        let (mut then, then_live, then_values) = self.then.expect("an `if` has two blocks");
        if builder.is_dead() {
            return values;
        }
        match (then_live, other_live) {
            (false, false) => {
                builder.exit(Statement::If(self.condition, then, otherwise));
                values
            }
            // What follows the `if` is only reached through the block that is not left,
            // and uses its values: that block goes on after the `if`.
            (true, false) => {
                builder.push(Statement::If(self.condition, Block::new(), otherwise));
                builder.frame().statements.extend(then);
                then_values
            }
            (false, true) => {
                builder.push(Statement::If(self.condition, then, Block::new()));
                builder.frame().statements.extend(otherwise);
                values
            }
            (true, true) if !builder.plain && Self::is_speculated(&then) && Self::is_speculated(&otherwise) => {
                builder.frame().statements.extend(then.into_iter().chain(otherwise));
                let merged = then_values.iter().zip(&values);
                merged.map(|(a, b)| builder.select(self.condition, *a, *b)).collect()
            }
            (true, true) => {
                let mut merged = Vec::with_capacity(values.len());
                let mut loads = Vec::new();
                for (a, b) in then_values.into_iter().zip(values) {
                    if a == b {
                        merged.push(a);
                        continue;
                    }
                    let local = builder.local(builder.scalar(a));
                    then.push(Statement::StoreLocal(local, a));
                    otherwise.push(Statement::StoreLocal(local, b));
                    loads.push((merged.len(), local));
                    merged.push(Value::NONE);
                }
                builder.push(Statement::If(self.condition, then, otherwise));
                for (at, local) in loads {
                    merged[at] = builder.compute(Operation::LoadLocal(local));
                }
                merged
            }
        }
    }

    fn is_speculated(block: &Block) -> bool {
        let pure = |statement: &Statement| matches!(statement, Statement::Compute(_, operation) if operation.is_pure());
        block.len() <= Self::SPECULATED && block.iter().all(pure)
    }
}

/// A loop that is being recorded.
///
/// Variables that the body may change live in locals while it runs: they are loaded
/// at its start and stored wherever it is left or repeated.
pub struct Repeat {
    locals: Vec<Local>,
    /// What the variables hold at the start of the body.
    tops: Vec<Value>,
    /// The counter and the two ends of a `For`.
    counted: Option<(Value, Value, Value)>,
}

impl Repeat {
    /// Starts the body of a `Loop`. `variables` are changed to what they hold in it.
    pub fn new(builder: &mut Builder, variables: &mut [Value]) -> Self {
        let mut repeat = Self { locals: Vec::new(), tops: Vec::new(), counted: None };
        repeat.start(builder, variables);
        repeat
    }

    /// Starts the body of a `For` from `start` to below `end`.
    pub fn counted(builder: &mut Builder, start: Value, end: Value, variables: &mut [Value]) -> Self {
        let counter = if builder.is_dead() {
            Value::NONE
        } else {
            builder.definitions.push(None);
            builder.kernel.value(builder.scalar(start))
        };
        let mut repeat = Self { locals: Vec::new(), tops: Vec::new(), counted: Some((counter, start, end)) };
        repeat.start(builder, variables);
        repeat
    }

    fn start(&mut self, builder: &mut Builder, variables: &mut [Value]) {
        if !builder.is_dead() {
            for variable in variables.iter() {
                let local = builder.local(builder.scalar(*variable));
                builder.push(Statement::StoreLocal(local, *variable));
                self.locals.push(local);
            }
        }
        builder.open();
        for (variable, local) in variables.iter_mut().zip(&self.locals) {
            *variable = builder.compute(Operation::LoadLocal(*local));
            self.tops.push(*variable);
        }
    }

    /// The counter of a `For`.
    pub fn counter(&self) -> Value {
        self.counted.map_or(Value::NONE, |counted| counted.0)
    }

    fn keep(&self, builder: &mut Builder, variables: &[Value]) {
        for ((variable, top), local) in variables.iter().zip(&self.tops).zip(&self.locals) {
            if variable != top {
                builder.push(Statement::StoreLocal(*local, *variable));
            }
        }
    }

    /// Leaves the body with a `Break` or `Continue`, with what `variables` hold now.
    pub fn leave(&self, builder: &mut Builder, variables: &[Value], statement: Statement) {
        self.keep(builder, variables);
        builder.exit(statement);
    }

    /// Ends the body. `variables` are changed to what they hold after the loop.
    pub fn finish(self, builder: &mut Builder, variables: &mut [Value]) {
        self.keep(builder, variables);
        let (body, _) = builder.close();
        if builder.is_dead() {
            return;
        }
        builder.push(match self.counted {
            Some((counter, start, end)) => Statement::For { counter, start, end, body },
            None => Statement::Loop(body),
        });
        for (variable, local) in variables.iter_mut().zip(&self.locals) {
            *variable = builder.compute(Operation::LoadLocal(*local));
        }
    }
}
