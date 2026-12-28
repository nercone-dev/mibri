//! The simple interpreter.

use super::*;

/// An invocation of the reference.
pub(super) struct Lane {
    /// The number in the dispatch, that in the workgroup, and per axis the place in the workgroup
    /// and that of the workgroup.
    positions: [u32; 8],
    values: Vec<Value>,
    locals: Vec<Vec<Value>>,
}

pub(super) struct Reference<'a> {
    program: &'a Program,
    lanes: u32,
    outputs: Vec<Vec<Value>>,
}

impl<'a> Reference<'a> {
    pub(super) fn outputs(program: &'a Program, lanes: u32) -> Vec<Vec<Value>> {
        let mut own = Self { program, lanes, outputs: Memory::zeros(program.output) };
        for group in 0..program.groups.iter().product() {
            let lanes = (0..program.invocations()).filter_map(|index| Self::lane(program, group, index));
            let mut lanes: Vec<_> = lanes.collect();
            if program.is_collective {
                own.together(&program.steps, &mut lanes);
            } else {
                lanes.iter_mut().for_each(|lane| _ = own.block(&program.steps, lane));
            }
        }
        own.outputs
    }

    /// An invocation at its start, if it was asked for.
    fn lane(program: &Program, group: u32, index: u32) -> Option<Lane> {
        let along = |number: u32, [x, y, _]: [u32; 3]| [number % x, number / x % y, number / x / y];
        let ([x, y, z], [u, v, w]) = (along(index, program.workgroup), along(group, program.groups));
        let is_inside = |axis: usize| [u, v, w][axis] * program.workgroup[axis] + [x, y, z][axis] < program.size[axis];
        let zeros = |local: &Local| vec![Value::from_bits(local.scalar, 0); local.length.unwrap_or(1) as usize];
        (0..3).all(is_inside).then(|| Lane {
            positions: [group * program.invocations() + index, index, x, y, z, u, v, w],
            values: vec![Value::Integer(0); program.values.len()],
            locals: program.locals.iter().map(zeros).collect(),
        })
    }

    /// Does one step after the other with the whole workgroup.
    fn together(&mut self, steps: &[Step], lanes: &mut [Lane]) {
        for step in steps {
            match step {
                Step::Let(value, function @ (Function::Exchange | Function::Reduce(_) | Function::Shuffle), parts) => {
                    self.share(*value, *function, parts, lanes);
                }
                Step::For(counter, limit, None, body) => {
                    for count in limit - 4..*limit {
                        lanes.iter_mut().for_each(|lane| lane.values[*counter] = Value::Integer(count));
                        self.together(body, lanes);
                    }
                }
                Step::Choose(condition, then, otherwise) => {
                    let is_true = lanes[0].values[*condition].integer() == 1;
                    self.together(if is_true { then } else { otherwise }, lanes);
                }
                _ => lanes.iter_mut().for_each(|lane| _ = self.step(step, lane)),
            }
        }
    }

    fn share(&self, value: usize, function: Function, parts: &[usize], lanes: &mut [Lane]) {
        let (scalar, size) = (self.program.values[value], self.lanes as usize);
        let existing = self.program.existing(self.lanes) as usize;
        let all: Vec<_> = lanes.iter().map(|lane| lane.values[parts[0]]).collect();
        for (number, lane) in lanes.iter_mut().enumerate() {
            let subgroup = all.chunks(size).nth(number / size).unwrap();
            let index = lane.values[parts[1]].integer() as usize;
            let result = match function {
                Function::Reduce(op) => subgroup.iter().copied().reduce(|a, b| a.binary(op, b, scalar)).unwrap(),
                Function::Shuffle => subgroup[index % existing],
                _ => all[index.min(all.len() - 1)],
            };
            lane.values[value] = result.settled(scalar);
        }
    }

    /// Does steps until one of them leaves the block.
    fn block(&mut self, steps: &[Step], lane: &mut Lane) -> Option<Exit> {
        steps.iter().find_map(|step| self.step(step, lane))
    }

    fn step(&mut self, step: &Step, lane: &mut Lane) -> Option<Exit> {
        match step {
            Step::Let(value, function, parts) => {
                lane.values[*value] = self.apply(self.program.values[*value], *function, parts, lane);
            }
            Step::Write(place, end, index, value) => {
                let scalar = self.program.values[*value];
                let elements = match place {
                    Place::Local(local) => &mut lane.locals[*local],
                    _ => &mut self.outputs[Program::buffer(scalar)],
                };
                let index = Self::index(*place, *end, lane.values[*index], lane.positions[0], elements.len());
                if let Some(element) = elements.get_mut(index) {
                    *element = lane.values[*value].settled(scalar);
                }
            }
            Step::If(condition, then, otherwise) => {
                let is_true = lane.values[*condition].integer() == 1;
                return self.block(if is_true { then } else { otherwise }, lane);
            }
            Step::For(counter, limit, end, body) => {
                let end = end.map_or(*limit, |end| lane.values[end].integer().min(*limit));
                for count in limit - 4..end {
                    lane.values[*counter] = Value::Integer(count);
                    if let Some(exit @ (Exit::Break | Exit::Return)) = self.block(body, lane) {
                        return Some(exit).filter(|exit| *exit == Exit::Return);
                    }
                }
            }
            Step::While(head, condition, body) => {
                while self.block(head, lane).is_none() && lane.values[*condition].integer() == 1 {
                    if let Some(exit @ (Exit::Break | Exit::Return)) = self.block(body, lane) {
                        return Some(exit).filter(|exit| *exit == Exit::Return);
                    }
                }
            }
            Step::Choose(..) => unreachable!("workgroups do this together"),
            Step::Leave(exit) => return Some(*exit),
        }
        None
    }

    /// Which of so many elements an index means. Arrays hold it to the last one.
    fn index(place: Place, end: u32, index: Value, number: u32, length: usize) -> usize {
        let index = index.integer() as usize % end as usize;
        match place {
            Place::Input => index,
            Place::Output => (number * Program::OWN) as usize + index,
            Place::Local(_) => index.min(length - 1),
        }
    }

    fn apply(&self, scalar: Scalar, function: Function, parts: &[usize], lane: &Lane) -> Value {
        let value = |part: usize| lane.values[parts[part]];
        let result = match function {
            Function::Constant(value) => return value,
            Function::Position(number) => Value::Integer(lane.positions[number] as i128),
            Function::Read(place, end) => {
                let elements = match place {
                    Place::Input => &self.program.inputs[Program::buffer(scalar)],
                    Place::Output => &self.outputs[Program::buffer(scalar)],
                    Place::Local(local) => &lane.locals[local],
                };
                let index = Self::index(place, end, value(0), lane.positions[0], elements.len());
                return elements.get(index).copied().unwrap_or(Value::from_bits(scalar, 0));
            }
            Function::Unary(op) => value(0).unary(op, scalar),
            Function::Binary(op) => value(0).binary(op, value(1), scalar),
            Function::Compare(op) => value(0).compare(op, value(1)),
            Function::Select => value(if value(0).integer() == 1 { 1 } else { 2 }),
            Function::Cast => value(0).cast(scalar),
            Function::Bitcast => {
                let from = self.program.values[parts[0]];
                Value::from_bits(scalar, value(0).settled(from).bits(from))
            }
            _ => unreachable!("{function:?} is done together"),
        };
        result.settled(scalar)
    }
}
