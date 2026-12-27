mod arithmetic;
mod atomic;
mod control;
mod conversion;
mod host;
mod masks;
mod memory;
mod subgroup;
mod uses;
mod values;

use super::super::Frame;
use super::super::analysis::{Analysis, Shape};
use super::super::tile::ProcessorTile;
use super::JITCode;
use crate::ir::*;
use cranelift_codegen::ir::{Block as Label, Endianness, InstBuilder, MemFlagsData, StackSlot, Type, Value, types};
use cranelift_codegen::isa::{CallConv, TargetFrontendConfig};
use cranelift_frontend::{FunctionBuilder, Switch, Variable};
use std::collections::{HashMap, HashSet};
use std::mem::offset_of;
use uses::{Span, Uses};

/// How a value is held. Integers of up to 32 bits are extended to 32 bits as
/// their type says, `F16` is held as `F32`, and a `Bool` is a byte if uniform
/// and otherwise 32 equal bits in each lane.
#[derive(Clone, Debug)]
enum Data {
    Uniform(Value),
    /// The value of the first lane and the difference between lanes.
    Linear(Value, u32),
    /// Vectors of four lanes, or of two for types of 64 bits.
    Varying(Vec<Value>),
    /// Variables that hold a value of this shape.
    Kept(Shape, Vec<Variable>),
}

enum LocalSlot {
    Variable(Vec<Variable>),
    /// The offset in the context. Each element is stored for all lanes.
    Array(u32),
}

/// A loop around the statement being emitted.
struct Loop {
    next: Label,
    exit: Label,
    /// For loops that lanes leave at different times: the lanes that are still
    /// in the loop, and those that are still in this round.
    masks: Option<[Vec<Variable>; 2]>,
}

/// Writes one kernel as a function of Cranelift.
pub(super) struct Emitter<'a, 'b> {
    kernel: &'a Kernel,
    analysis: &'a Analysis<'a>,
    lanes: u32,
    b: FunctionBuilder<'b>,
    call: CallConv,
    definitions: Vec<Option<Op>>,
    used: HashSet<ValueID>,
    values: Vec<Option<Data>>,
    locals: Vec<LocalSlot>,
    shared: Vec<u32>,
    /// Offsets in the context.
    tiles: Vec<u32>,
    loops: Vec<Loop>,
    /// The ends of the blocks around the current statement.
    ends: Vec<Label>,
    /// Lanes that have not returned, if they return at different times.
    alive: Option<Vec<Variable>>,
    /// Lanes the current statement is for; `None` for all.
    active: Option<Vec<Variable>>,
    /// Variables that hold something the current statement can see.
    scope: Vec<Variable>,
    /// Variables that hold nothing any more. Cranelift keeps a table of all blocks for
    /// each variable, so that new ones each time took gigabytes.
    spare: HashMap<Type, Vec<Variable>>,
    types: HashMap<u32, Type>,
    uses: Uses,
    /// When variables are needed. Always if they are not here.
    spans: HashMap<u32, Span>,
    offsets: HashMap<u32, u32>,
    context_size: u32,
    resumes: Vec<Label>,
    end: Label,
    frame: Value,
    arguments: Value,
    shared_base: Value,
    context: Value,
    /// The first invocation of the subgroup.
    first: Value,
    parameters: Vec<Option<Value>>,
    /// Where shuffles look for the lanes of a value.
    lookup: Option<StackSlot>,
}

/// Where lanes that must not touch memory read instead.
#[repr(align(64))]
struct Nothing([u8; 64]);

static NOTHING: Nothing = Nothing([0; 64]);

/// Gets rid of the difference between a value of a uniform and of a varying
/// type while operations are emitted.
#[derive(Clone, Copy, PartialEq)]
enum Width {
    Scalar,
    Vector,
}

impl<'a, 'b> Emitter<'a, 'b> {
    /// Bytes at the start of the context that stray writes go to.
    const SINK: u32 = 64;

    /// Writes the function and gives the bytes of context it needs.
    pub fn emit(
        kernel: &'a Kernel,
        analysis: &'a Analysis<'a>,
        lanes: u32,
        mut b: FunctionBuilder<'b>,
        config: TargetFrontendConfig,
    ) -> u32 {
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let (frame, state) = (b.block_params(entry)[0], b.block_params(entry)[1]);
        let flags = MemFlagsData::trusted();
        let arguments = b.ins().load(types::I64, flags, frame, offset_of!(Frame, arguments) as i32);
        let shared_base = b.ins().load(types::I64, flags, frame, offset_of!(Frame, shared) as i32);
        let context = b.ins().load(types::I64, flags, frame, offset_of!(Frame, context) as i32);
        let subgroup = b.ins().load(types::I32, flags, frame, offset_of!(Frame, subgroup) as i32);
        let first = b.ins().imul_imm_s(subgroup, lanes as i64);
        let parameters = kernel.parameters.iter().map(|parameter| match parameter {
            Parameter::Buffer { offset, .. } => Some(b.ins().load(types::I64, flags, arguments, *offset as i32)),
            _ => None,
        });
        let parameters = parameters.collect();
        let end = b.create_block();
        let mut shared = Vec::new();
        let mut size = 0;
        for array in &kernel.shared {
            shared.push(size);
            size += (array.length * array.scalar.size()).next_multiple_of(16);
        }
        let mut emitter = Self {
            kernel,
            analysis,
            lanes,
            b,
            call: config.default_call_conv,
            definitions: vec![None; kernel.values.len()],
            used: HashSet::new(),
            values: vec![None; kernel.values.len()],
            locals: Vec::new(),
            shared,
            tiles: Vec::new(),
            loops: Vec::new(),
            ends: Vec::new(),
            alive: None,
            active: None,
            scope: Vec::new(),
            spare: HashMap::new(),
            types: HashMap::new(),
            uses: Uses::of(kernel),
            spans: HashMap::new(),
            offsets: HashMap::new(),
            context_size: Self::SINK,
            resumes: Vec::new(),
            end,
            frame,
            arguments,
            shared_base,
            context,
            first,
            parameters,
            lookup: None,
        };
        emitter.collect(&kernel.body);
        let start = emitter.b.create_block();
        let dispatch = emitter.b.create_block();
        emitter.b.ins().jump(dispatch, &[]);
        emitter.b.switch_to_block(start);
        emitter.declare_locals();
        emitter.start_masks();
        if emitter.block(&kernel.body) {
            emitter.b.ins().jump(end, &[]);
        }
        emitter.b.switch_to_block(end);
        let zero = emitter.b.ins().iconst(types::I32, 0);
        emitter.b.ins().return_(&[zero]);
        emitter.b.switch_to_block(dispatch);
        let mut switch = Switch::new();
        for (index, block) in (1..).zip(&emitter.resumes) {
            switch.set_entry(index, *block);
        }
        switch.emit(&mut emitter.b, state, start);
        emitter.b.seal_all_blocks();
        emitter.b.finalize(config);
        emitter.context_size
    }

    /// Notes what is computed how, and what is used.
    fn collect(&mut self, block: &Block) {
        for statement in block {
            let mut operands = Vec::new();
            statement.collect_operands(&mut operands);
            self.used.extend(operands);
            match statement {
                Statement::Let(id, op) => self.definitions[id.0 as usize] = Some(*op),
                Statement::While { condition, .. } => {
                    self.used.insert(*condition);
                }
                _ => {}
            }
            statement.blocks().into_iter().flatten().for_each(|b| self.collect(b));
        }
    }

    fn scalar_type(scalar: Scalar) -> Type {
        match scalar {
            Scalar::Bool => types::I8,
            Scalar::I64 | Scalar::U64 => types::I64,
            Scalar::F16 | Scalar::F32 => types::F32,
            Scalar::F64 => types::F64,
            _ => types::I32,
        }
    }

    fn vector_type(scalar: Scalar) -> Type {
        match scalar {
            Scalar::I64 | Scalar::U64 => types::I64X2,
            Scalar::F16 | Scalar::F32 => types::F32X4,
            Scalar::F64 => types::F64X2,
            _ => types::I32X4,
        }
    }

    const fn is_wide(scalar: Scalar) -> bool {
        scalar.size() == 8
    }

    /// Lanes in one vector.
    const fn per_part(scalar: Scalar) -> u32 {
        if Self::is_wide(scalar) { 2 } else { 4 }
    }

    const fn parts(&self, scalar: Scalar) -> u32 {
        self.lanes / Self::per_part(scalar)
    }

    fn flags() -> MemFlagsData {
        MemFlagsData::new().with_notrap()
    }

    fn cast_flags() -> MemFlagsData {
        MemFlagsData::new().with_endianness(Endianness::Little)
    }

    fn variable(&mut self, ty: Type) -> Variable {
        let spare = self.spare.get_mut(&ty).and_then(Vec::pop);
        let variable = spare.unwrap_or_else(|| self.b.declare_var(ty));
        self.types.insert(variable.as_u32(), ty);
        self.scope.push(variable);
        variable
    }

    /// Ends the scope of all variables but the first ones.
    fn leave_scope(&mut self, length: usize) {
        for variable in self.scope.split_off(length) {
            self.spans.remove(&variable.as_u32());
            self.spare.entry(self.types[&variable.as_u32()]).or_default().push(variable);
        }
    }

    /// Whether so much was emitted that nobody will compile it.
    fn is_too_large(&self) -> bool {
        self.b.func.dfg.num_insts() > JITCode::MOST_INSTRUCTIONS
    }

    fn variables(&mut self, values: &[Value]) -> Vec<Variable> {
        values
            .iter()
            .map(|value| {
                let ty = self.b.func.dfg.value_type(*value);
                let variable = self.variable(ty);
                self.b.def_var(variable, *value);
                variable
            })
            .collect()
    }

    fn read(&mut self, variables: &[Variable]) -> Vec<Value> {
        variables.iter().map(|v| self.b.use_var(*v)).collect()
    }

    fn assign(&mut self, variables: &[Variable], values: &[Value]) {
        variables.iter().zip(values).for_each(|(variable, value)| self.b.def_var(*variable, *value));
    }

    fn zero(&mut self, ty: Type) -> Value {
        match ty {
            types::F32 => self.b.ins().f32const(0.0),
            types::F64 => self.b.ins().f64const(0.0),
            ty if ty.is_vector() => {
                let constant = self.b.func.dfg.constants.insert(vec![0u8; 16].into());
                self.b.ins().vconst(ty, constant)
            }
            ty => self.b.ins().iconst(ty, 0),
        }
    }

    fn declare_locals(&mut self) {
        for (index, local) in (0..).zip(&self.kernel.locals) {
            let slot = match local.length {
                Some(length) => {
                    let size = length * self.lanes * Self::scalar_type(local.scalar).bytes().max(4);
                    let offset = self.context_size.next_multiple_of(16);
                    self.context_size = offset + size;
                    LocalSlot::Array(offset)
                }
                None => {
                    let varying = self.analysis.is_local_varying(LocalID(index));
                    let (ty, count) = if varying {
                        (Self::vector_type(local.scalar), self.parts(local.scalar))
                    } else {
                        (Self::scalar_type(local.scalar), 1)
                    };
                    let zero = self.zero(ty);
                    let variables = self.variables(&vec![zero; count as usize]);
                    let span = self.uses.locals[index as usize];
                    self.spans.extend(variables.iter().map(|variable| (variable.as_u32(), span)));
                    LocalSlot::Variable(variables)
                }
            };
            self.locals.push(slot);
        }
        for tile in &self.kernel.tiles {
            let offset = self.context_size.next_multiple_of(64);
            self.context_size = offset + ProcessorTile::size(tile);
            self.tiles.push(offset);
        }
    }

    fn retype(&mut self, value: Value, ty: Type) -> Value {
        if self.b.func.dfg.value_type(value) == ty {
            value
        } else {
            self.b.ins().bitcast(ty, Self::cast_flags(), value)
        }
    }
}

/// What is emitted after a statement.
enum Next {
    /// The statement after it.
    Statement,
    /// The end of its block: all lanes that were here have left it.
    End,
    /// Something else: the statement jumped away.
    Elsewhere,
}

/// How the lanes of a subgroup reach memory. The conditions say whether the
/// element, or all of the row, is inside of the bound.
enum Reach {
    /// All at the same address.
    Same(Value, Option<Value>),
    /// At neighbouring addresses, from this one on.
    Row(Value, Option<Value>),
    /// At addresses that grow by so many bytes.
    Strided(Value, i64, Option<Value>),
    /// Each for itself.
    Lanes,
}
