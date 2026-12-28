//! Writes a program in the kernel language.

use super::*;

/// Describes a program to the builder of the current thread.
pub(super) struct Writer<'a> {
    program: &'a Program,
    positions: [ValueID; 8],
    values: Vec<ValueID>,
    locals: Vec<LocalID>,
    input: Root,
    output: Root,
}

impl<'a> Writer<'a> {
    pub(super) fn write(program: &'a Program) {
        let ([x, y, z], index) = (kernel::Local::id().0, kernel::Local::index());
        let ([u, v, w], [columns, rows, _]) = (Group::id().0, Group::count().0);
        let number = ((w * rows + v) * columns + u) * program.invocations() + index;
        let mut own = Self::with(|b| Self {
            program,
            positions: [number, index, x, y, z, u, v, w].map(Expr::id),
            values: vec![ValueID(u32::MAX); program.values.len()],
            locals: program.locals.iter().map(|local| b.local(local.scalar, local.length)).collect(),
            input: b.buffer_parameter(8, 8, Access::Read).0,
            output: b.buffer_parameter(8, 8, Access::ReadWrite).0,
        });
        for (id, local) in own.locals.iter().zip(&program.locals) {
            // (Variables are zero, but not arrays.)
            for index in 0..local.length.unwrap_or(0) {
                let value = Self::constant(local.scalar, Value::from_bits(local.scalar, 0));
                Self::push(Statement::StoreLocal { id: *id, index: Some(Self::number(index)), value });
            }
        }
        program.steps.iter().for_each(|step| own.step(step));
    }

    fn with<R>(f: impl FnOnce(&mut Builder) -> R) -> R {
        // SAFETY: every address has its bound, and indices of arrays are held to the last element.
        unsafe { Builder::access(f) }
    }

    fn push(statement: Statement) {
        Self::with(|b| b.push(statement));
    }

    fn constant(scalar: Scalar, value: Value) -> ValueID {
        Self::with(|b| b.constant(Constant { scalar, bits: value.bits(scalar) }))
    }

    fn number(value: u32) -> ValueID {
        Self::constant(Scalar::U32, Value::Integer(value as i128))
    }

    fn binary(op: BinaryOp, x: ValueID, y: ValueID) -> ValueID {
        Self::with(|b| b.binary(op, x, y))
    }

    /// What [`Value::settled`] is on the host.
    fn settled(scalar: Scalar, value: ValueID) -> ValueID {
        if !scalar.is_float() {
            return value;
        }
        let [smallest, zero] = [Value::smallest(scalar), Value::Float(0.0)].map(|v| Self::constant(scalar, v));
        Self::with(|b| {
            // Where halves are computed as `f32`, this is what rounds them.
            let bits = b.bitcast(value, if scalar == Scalar::F16 { Scalar::U16 } else { Scalar::U32 });
            let value = b.bitcast(bits, scalar);
            let size = b.unary(UnaryOp::Abs, value);
            let is_kept = b.compare(CompareOp::Ge, size, smallest);
            b.select(is_kept, value, zero)
        })
    }

    fn block(&mut self, steps: &[Step]) -> Vec<Statement> {
        Self::with(Builder::open);
        steps.iter().for_each(|step| self.step(step));
        Self::with(Builder::close)
    }

    fn step(&mut self, step: &Step) {
        match step {
            Step::Let(value, function, parts) => {
                let scalar = self.program.values[*value];
                let result = self.apply(scalar, *function, parts);
                let is_new = !matches!(function, Function::Constant(_) | Function::Read(..));
                self.values[*value] = if is_new { Self::settled(scalar, result) } else { result };
            }
            Step::Write(place, end, index, value) => {
                let scalar = self.program.values[*value];
                let value = Self::settled(scalar, self.values[*value]);
                Self::push(match place {
                    Place::Local(local) => {
                        let index = self.index(*local, *end, *index);
                        Statement::StoreLocal { id: self.locals[*local], index, value }
                    }
                    _ => Statement::Store { address: self.address(*place, *end, *index, scalar), value },
                });
            }
            Step::If(condition, then, otherwise) | Step::Choose(condition, then, otherwise) => {
                let (then, otherwise) = (self.block(then), self.block(otherwise));
                Self::push(Statement::If { condition: self.values[*condition], then, otherwise });
            }
            Step::For(counter, limit, end, body) => {
                let scalar = self.program.values[*counter];
                let [start, limit] = [limit - 4, *limit].map(|bound| Self::constant(scalar, Value::Integer(bound)));
                let end = end.map_or(limit, |end| Self::binary(BinaryOp::Min, self.values[end], limit));
                let index = Self::with(|b| b.new_value(scalar));
                self.values[*counter] = index;
                Self::push(Statement::For { index, start, end, body: self.block(body) });
            }
            Step::While(head, condition, body) => {
                let (head, body) = (self.block(head), self.block(body));
                Self::push(Statement::While { head, condition: self.values[*condition], body });
            }
            Step::Leave(Exit::Break) => Self::push(Statement::Break),
            Step::Leave(Exit::Continue) => Self::push(Statement::Continue),
            Step::Leave(Exit::Return) => Self::push(Statement::Return),
        }
    }

    fn apply(&self, scalar: Scalar, function: Function, parts: &[usize]) -> ValueID {
        let value = |part: usize| self.values[parts[part]];
        let emit = |op| Self::with(|b| b.emit(scalar, op));
        match function {
            Function::Constant(value) => Self::constant(scalar, value),
            Function::Position(number) => self.positions[number],
            Function::Read(Place::Local(local), end) => {
                emit(Op::LoadLocal { id: self.locals[local], index: self.index(local, end, parts[0]) })
            }
            Function::Read(place, end) => emit(Op::Load(self.address(place, end, parts[0], scalar))),
            Function::Unary(op) => Self::with(|b| b.unary(op, value(0))),
            // Not every target has the remainder of floats: the kernel language makes it of other operations.
            Function::Binary(BinaryOp::Rem) if scalar == Scalar::F16 => Self::remainder::<f16>(value(0), value(1)),
            Function::Binary(BinaryOp::Rem) if scalar == Scalar::F32 => Self::remainder::<f32>(value(0), value(1)),
            Function::Binary(op) => Self::binary(op, value(0), value(1)),
            Function::Compare(op) => Self::with(|b| b.compare(op, value(0), value(1))),
            Function::Select => Self::with(|b| b.select(value(0), value(1), value(2))),
            Function::Cast => Self::with(|b| b.cast(value(0), scalar)),
            Function::Bitcast => {
                let from = Self::settled(self.program.values[parts[0]], value(0));
                Self::with(|b| b.bitcast(from, scalar))
            }
            Function::Exchange => {
                let length = self.program.invocations();
                let id = Self::with(|b| b.shared(scalar, length));
                Self::push(Statement::StoreShared { id, index: self.positions[1], value: value(0) });
                Self::push(Statement::Barrier);
                let index = Self::binary(BinaryOp::Min, value(1), Self::number(length - 1));
                let result = emit(Op::LoadShared { id, index });
                // (In a loop everyone writes again.)
                Self::push(Statement::Barrier);
                result
            }
            Function::Reduce(op) if scalar == Scalar::I32 => Self::reduce::<i32>(op, value(0)),
            Function::Reduce(op) => Self::reduce::<u32>(op, value(0)),
            Function::Shuffle => {
                let existing = Self::number(self.program.existing(Subgroup::size()));
                let lane = Self::binary(BinaryOp::Rem, value(1), existing);
                Self::with(|b| b.shuffle(value(0), lane))
            }
        }
    }

    fn remainder<T: Number>(x: ValueID, y: ValueID) -> ValueID {
        (Expr::<T>::new(x) % Expr::<T>::new(y)).id()
    }

    fn reduce<T: Integer>(op: BinaryOp, value: ValueID) -> ValueID {
        let value = Expr::<T>::new(value);
        let result = match op {
            BinaryOp::Add => Subgroup::add(value),
            BinaryOp::Min => Subgroup::min(value),
            _ => Subgroup::max(value),
        };
        result.id()
    }

    /// The index of an element of an array. Variables have none.
    fn index(&self, local: usize, end: u32, index: usize) -> Option<ValueID> {
        let last = Self::number(self.program.locals[local].length? - 1);
        let index = Self::binary(BinaryOp::Rem, self.values[index], Self::number(end));
        Some(Self::binary(BinaryOp::Min, index, last))
    }

    fn address(&self, place: Place, end: u32, index: usize, scalar: Scalar) -> Address {
        let index = Self::binary(BinaryOp::Rem, self.values[index], Self::number(end));
        let (root, length, index) = if let Place::Output = place {
            let first = Self::binary(BinaryOp::Mul, self.positions[0], Self::number(Program::OWN));
            (self.output, self.program.output, Self::binary(BinaryOp::Add, first, index))
        } else {
            (self.input, self.program.inputs[0].len() as u32, index)
        };
        let (offset, bound) = (Memory::offset(length as usize, scalar) as u32, Some(Self::number(length)));
        Address { root, base: None, index, stride: scalar.size(), offset, bound }
    }
}
