use super::Frame;
use super::analysis::{Analysis, Shape};
use super::tile::NativeTile;
use crate::ir::*;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::immediates::V128Imm;
use cranelift_codegen::ir::{
    AbiParam, AtomicRmwOp, Block as Label, Endianness, InstBuilder, MemFlagsData, Signature, StackSlotData,
    StackSlotKind, Type, Value, types,
};
use cranelift_codegen::isa::{CallConv, TargetFrontendConfig};
use cranelift_frontend::{FunctionBuilder, Switch, Variable};
use std::collections::{HashMap, HashSet};
use std::mem::offset_of;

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
    types: HashMap<u32, Type>,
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
}

/// Where lanes that must not touch memory read instead.
#[repr(align(64))]
struct Nothing([u8; 64]);

static NOTHING: Nothing = Nothing([0; 64]);

struct Host;

impl Host {
    extern "C" fn rem32(a: f32, b: f32) -> f32 {
        a % b
    }

    extern "C" fn rem64(a: f64, b: f64) -> f64 {
        a % b
    }

    extern "C" fn fma32(a: f32, b: f32, c: f32) -> f32 {
        a.mul_add(b, c)
    }

    extern "C" fn fma64(a: f64, b: f64, c: f64) -> f64 {
        a.mul_add(b, c)
    }

    extern "C" fn pow(a: f32, b: f32) -> f32 {
        a.powf(b)
    }

    extern "C" fn atan2(a: f32, b: f32) -> f32 {
        a.atan2(b)
    }

    fn unary(op: UnaryOp) -> Option<extern "C" fn(f32) -> f32> {
        extern "C" fn exp(x: f32) -> f32 {
            x.exp()
        }
        extern "C" fn exp2(x: f32) -> f32 {
            x.exp2()
        }
        extern "C" fn ln(x: f32) -> f32 {
            x.ln()
        }
        extern "C" fn log2(x: f32) -> f32 {
            x.log2()
        }
        extern "C" fn sin(x: f32) -> f32 {
            x.sin()
        }
        extern "C" fn cos(x: f32) -> f32 {
            x.cos()
        }
        extern "C" fn tanh(x: f32) -> f32 {
            x.tanh()
        }
        Some(match op {
            UnaryOp::Exp => exp,
            UnaryOp::Exp2 => exp2,
            UnaryOp::Ln => ln,
            UnaryOp::Log2 => log2,
            UnaryOp::Sin => sin,
            UnaryOp::Cos => cos,
            UnaryOp::Tanh => tanh,
            _ => return None,
        })
    }
}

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
            types: HashMap::new(),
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

    // Types and variables.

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
        let variable = self.b.declare_var(ty);
        self.types.insert(variable.as_u32(), ty);
        self.scope.push(variable);
        variable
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
                    LocalSlot::Variable(self.variables(&vec![zero; count as usize]))
                }
            };
            self.locals.push(slot);
        }
        for tile in &self.kernel.tiles {
            let offset = self.context_size.next_multiple_of(64);
            self.context_size = offset + NativeTile::size(tile);
            self.tiles.push(offset);
        }
    }

    // Masks.

    /// The last subgroup of a workgroup may be incomplete.
    fn start_masks(&mut self) {
        let invocations = self.kernel.workgroup.iter().product::<u32>();
        if !invocations.is_multiple_of(self.lanes) {
            let indices = self.lane_numbers(self.first, 1);
            let limit = self.b.ins().iconst(types::I32, invocations as i64);
            let limit = self.b.ins().splat(types::I32X4, limit);
            let mask: Vec<_> = indices.iter().map(|i| self.b.ins().icmp(IntCC::UnsignedLessThan, *i, limit)).collect();
            self.active = Some(self.variables(&mask));
        }
        if self.analysis.returns_diverge() {
            let mask = self.active_mask();
            self.alive = Some(self.variables(&mask));
        }
    }

    fn active_mask(&mut self) -> Vec<Value> {
        match self.active.clone() {
            Some(active) => self.read(&active),
            None => {
                let ones = self.ones();
                vec![ones; self.parts(Scalar::Bool) as usize]
            }
        }
    }

    fn ones(&mut self) -> Value {
        let constant = self.b.func.dfg.constants.insert(vec![0xffu8; 16].into());
        self.b.ins().vconst(types::I32X4, constant)
    }

    fn both(&mut self, a: &[Value], b: &[Value]) -> Vec<Value> {
        a.iter().zip(b).map(|(a, b)| self.b.ins().band(*a, *b)).collect()
    }

    /// `a` without `b`.
    fn without(&mut self, a: &[Value], b: &[Value]) -> Vec<Value> {
        a.iter().zip(b).map(|(a, b)| self.b.ins().band_not(*a, *b)).collect()
    }

    fn any(&mut self, mask: &[Value]) -> Value {
        let mut all = mask[0];
        for part in &mask[1..] {
            all = self.b.ins().bor(all, *part);
        }
        self.b.ins().vany_true(all)
    }

    fn all(&mut self, mask: &[Value]) -> Value {
        let mut all = mask[0];
        for part in &mask[1..] {
            all = self.b.ins().band(all, *part);
        }
        self.b.ins().vall_true(all)
    }

    /// A mask of 32 bits per lane for lanes of 64.
    fn widen_mask(&mut self, mask: &[Value]) -> Vec<Value> {
        mask.iter().flat_map(|m| [self.b.ins().swiden_low(*m), self.b.ins().swiden_high(*m)]).collect()
    }

    fn mask_for(&mut self, scalar: Scalar, mask: &[Value]) -> Vec<Value> {
        if Self::is_wide(scalar) { self.widen_mask(mask) } else { mask.to_vec() }
    }

    /// Lane by lane `yes` or `no`, as `mask` says.
    fn blend(&mut self, scalar: Scalar, mask: &[Value], yes: &[Value], no: &[Value]) -> Vec<Value> {
        let mask = self.mask_for(scalar, mask);
        let ty = Self::vector_type(scalar);
        let out = mask.iter().zip(yes.iter().zip(no)).map(|(mask, (yes, no))| {
            let mask = self.retype(*mask, ty);
            self.b.ins().bitselect(mask, *yes, *no)
        });
        out.collect()
    }

    fn retype(&mut self, value: Value, ty: Type) -> Value {
        if self.b.func.dfg.value_type(value) == ty {
            value
        } else {
            self.b.ins().bitcast(ty, Self::cast_flags(), value)
        }
    }

    // Values.

    fn constant(&mut self, constant: Constant) -> Value {
        match constant.scalar {
            Scalar::F16 | Scalar::F32 => {
                let bits = match constant.scalar {
                    Scalar::F16 => half::f16::from_bits(constant.bits as u16).to_f32().to_bits(),
                    _ => constant.bits as u32,
                };
                self.b.ins().f32const(cranelift_codegen::ir::immediates::Ieee32::with_bits(bits))
            }
            Scalar::F64 => self.b.ins().f64const(cranelift_codegen::ir::immediates::Ieee64::with_bits(constant.bits)),
            Scalar::I64 | Scalar::U64 => self.b.ins().iconst(types::I64, constant.bits as i64),
            Scalar::Bool => self.b.ins().iconst(types::I8, constant.bits as i64),
            // The bits are already extended as the type says.
            _ => self.b.ins().iconst(types::I32, constant.bits as u32 as i64),
        }
    }

    fn data(&mut self, id: ValueID) -> Data {
        if let Some(constant) = self.analysis.constant(id) {
            return Data::Uniform(self.constant(constant));
        }
        match self.values[id.0 as usize].clone() {
            Some(Data::Kept(shape, variables)) => {
                let values = self.read(&variables);
                match shape {
                    Shape::Uniform => Data::Uniform(values[0]),
                    Shape::Linear(step) => Data::Linear(values[0], step),
                    Shape::Varying => Data::Varying(values),
                }
            }
            Some(data) => data,
            None => unreachable!("the validator checked that values are computed before they are used"),
        }
    }

    fn uniform(&mut self, id: ValueID) -> Option<Value> {
        match self.data(id) {
            Data::Uniform(value) => Some(value),
            _ => None,
        }
    }

    /// The value of the first lane, which stands for all of them in uniform
    /// and linear operations.
    fn leading(&mut self, id: ValueID) -> Value {
        match self.data(id) {
            Data::Uniform(value) | Data::Linear(value, _) => value,
            Data::Varying(_) | Data::Kept(..) => unreachable!("the value varies between lanes"),
        }
    }

    fn splat(&mut self, scalar: Scalar, value: Value) -> Vec<Value> {
        let value = if scalar == Scalar::Bool {
            let wide = self.b.ins().uextend(types::I32, value);
            self.b.ins().ineg(wide)
        } else {
            value
        };
        let vector = self.b.ins().splat(Self::vector_type(scalar), value);
        vec![vector; self.parts(scalar) as usize]
    }

    /// `first + step * lane` as 32-bit lanes.
    fn lane_numbers(&mut self, first: Value, step: u32) -> Vec<Value> {
        let base = self.b.ins().splat(types::I32X4, first);
        (0..self.lanes / 4)
            .map(|part| {
                let bytes: Vec<u8> =
                    (0..4).flat_map(|lane| (part * 4 + lane).wrapping_mul(step).to_le_bytes()).collect();
                let constant = self.b.func.dfg.constants.insert(bytes.into());
                let numbers = self.b.ins().vconst(types::I32X4, constant);
                self.b.ins().iadd(base, numbers)
            })
            .collect()
    }

    fn varying(&mut self, id: ValueID) -> Vec<Value> {
        match self.data(id) {
            Data::Uniform(value) => self.splat(self.kernel.scalar(id), value),
            Data::Linear(first, step) => self.lane_numbers(first, step),
            Data::Varying(parts) => parts,
            Data::Kept(..) => unreachable!("kept values were read"),
        }
    }

    fn define(&mut self, id: ValueID, data: Data) {
        let data = if self.analysis.is_kept(id) {
            match data {
                Data::Uniform(value) => Data::Kept(Shape::Uniform, self.variables(&[value])),
                Data::Linear(value, step) => Data::Kept(Shape::Linear(step), self.variables(&[value])),
                Data::Varying(parts) => Data::Kept(Shape::Varying, self.variables(&parts)),
                kept => kept,
            }
        } else {
            data
        };
        self.values[id.0 as usize] = Some(data);
    }

    fn lane(&mut self, scalar: Scalar, parts: &[Value], lane: u32) -> Value {
        let per_part = Self::per_part(scalar);
        self.b.ins().extractlane(parts[(lane / per_part) as usize], (lane % per_part) as u8)
    }

    /// Vectors from one value per lane.
    fn gather(&mut self, scalar: Scalar, lanes: &[Value]) -> Vec<Value> {
        let ty = Self::vector_type(scalar);
        lanes
            .chunks(Self::per_part(scalar) as usize)
            .map(|chunk| {
                let mut vector = self.b.ins().scalar_to_vector(ty, chunk[0]);
                for (lane, value) in (1u8..).zip(&chunk[1..]) {
                    vector = self.b.ins().insertlane(vector, *value, lane);
                }
                vector
            })
            .collect()
    }

    /// Computes something lane after lane with scalars.
    fn lane_by_lane(
        &mut self,
        result: Scalar,
        operands: &[(Scalar, &[Value])],
        mut f: impl FnMut(&mut Self, &[Value]) -> Value,
    ) -> Vec<Value> {
        let lanes: Vec<_> = (0..self.lanes)
            .map(|lane| {
                let operands: Vec<_> = operands.iter().map(|(s, parts)| self.lane(*s, parts, lane)).collect();
                f(self, &operands)
            })
            .collect();
        self.gather(result, &lanes)
    }

    fn call_host(&mut self, address: usize, arguments: &[Value]) -> Value {
        let ty = self.b.func.dfg.value_type(arguments[0]);
        let mut signature = Signature::new(self.call);
        signature.params.extend(arguments.iter().map(|_| AbiParam::new(ty)));
        signature.returns.push(AbiParam::new(ty));
        let signature = self.b.import_signature(signature);
        let address = self.b.ins().iconst(types::I64, address as i64);
        let call = self.b.ins().call_indirect(signature, address, arguments);
        self.b.inst_results(call)[0]
    }

    // Statements.

    /// Emits a block, and tells whether its end is reached.
    fn block(&mut self, block: &Block) -> bool {
        let scope = self.scope.len();
        let mut reached = true;
        for statement in block {
            match self.statement(statement) {
                Next::Statement => {}
                Next::End => break,
                Next::Elsewhere => {
                    reached = false;
                    break;
                }
            }
        }
        self.scope.truncate(scope);
        reached
    }

    fn statement(&mut self, statement: &Statement) -> Next {
        match statement {
            Statement::Let(_, Op::Constant(_)) => {}
            Statement::Let(id, op) => {
                let data = self.operation(*id, op);
                self.define(*id, data);
            }
            Statement::Store { address, value } => self.store(address, *value),
            Statement::StoreLocal { id, index, value } => {
                self.store_local(*id, *index, *value, self.analysis.is_whole_store(statement));
            }
            Statement::StoreShared { id, index, value } => self.store_shared(*id, *index, *value),
            Statement::If { condition, then, otherwise } => {
                let reached = self.branch(*condition, then, otherwise);
                return self.after(statement, reached);
            }
            Statement::For { index, start, end, body } => {
                self.count(statement, *index, *start, *end, body);
                return self.after(statement, true);
            }
            Statement::While { head, condition, body } => {
                self.repeat(statement, head, *condition, body);
                return self.after(statement, true);
            }
            Statement::Break | Statement::Continue => return self.leave_loop(matches!(statement, Statement::Break)),
            Statement::Return => return self.leave_function(),
            Statement::Barrier => self.barrier(),
            Statement::Texture(..) | Statement::StoreTexture { .. } | Statement::Discard => {
                unreachable!("textures are memory for this backend, and shaders are parts of kernels")
            }
            Statement::TileZero(tile) => {
                let kind = &self.kernel.tiles[tile.0 as usize];
                let elements = self.b.ins().iconst(types::I64, (kind.rows() * kind.columns()) as i64);
                let tile = self.tile(*tile);
                self.call_host(NativeTile::clear(), &[tile, elements]);
            }
            Statement::TileLoad { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, true);
            }
            Statement::TileStore { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, false);
            }
            Statement::TileMultiply { accumulator, a, b } => {
                let tiles = [accumulator, a, b].map(|tile| self.tile(*tile));
                let shape = &self.kernel.tiles[accumulator.0 as usize].shape;
                self.call_host(NativeTile::multiply(shape), &tiles);
            }
        }
        Next::Statement
    }

    fn tile(&mut self, id: TileID) -> Value {
        self.b.ins().iadd_imm_s(self.context, self.tiles[id.0 as usize] as i64)
    }

    /// Loads or stores a tile, with what the first lane says: all have to say the
    /// same.
    fn move_tile(&mut self, id: TileID, place: &TilePlace, stride: ValueID, transposed: bool, is_load: bool) {
        let kind = &self.kernel.tiles[id.0 as usize];
        let memory = match place {
            TilePlace::Buffer(address) => {
                let root = match address.root {
                    Root::Pointer(pointer) => self.first_lane(pointer),
                    Root::Parameter(_) => match self.root(address) {
                        Data::Uniform(value) => value,
                        _ => unreachable!("a parameter is the same in all lanes"),
                    },
                };
                let base = address.base.map(|base| self.first_lane(base));
                let index = self.first_lane(address.index);
                self.element(address, root, base, index)
            }
            TilePlace::Shared { id, index } => {
                let (scalar, base) = self.shared_array(*id);
                let index = self.first_lane(*index);
                self.array_element(base, index, scalar.size())
            }
        };
        let stride = self.first_lane(stride);
        let stride = self.b.ins().uextend(types::I64, stride);
        let tile = self.tile(id);
        self.call_host(NativeTile::transfer(kind, is_load, transposed), &[tile, memory, stride]);
    }

    fn first_lane(&mut self, id: ValueID) -> Value {
        match self.uniform(id) {
            Some(value) => value,
            None => {
                let parts = self.varying(id);
                self.lane(self.kernel.scalar(id), &parts, 0)
            }
        }
    }

    fn leave_loop(&mut self, is_break: bool) -> Next {
        let Some(innermost) = self.loops.last() else { return Next::Statement };
        let Some([running, round]) = innermost.masks.clone() else {
            let target = if is_break { innermost.exit } else { innermost.next };
            self.b.ins().jump(target, &[]);
            return Next::Elsewhere;
        };
        self.retire(&round);
        if is_break {
            self.retire(&running);
        }
        Next::End
    }

    fn leave_function(&mut self) -> Next {
        let Some(alive) = self.alive.clone() else {
            self.b.ins().jump(self.end, &[]);
            return Next::Elsewhere;
        };
        self.retire(&alive);
        let masks: Vec<_> = self.loops.iter().filter_map(|l| l.masks.clone()).flatten().collect();
        masks.iter().for_each(|mask| self.retire(mask));
        Next::End
    }

    /// Takes the active lanes out of a mask.
    fn retire(&mut self, mask: &[Variable]) {
        let (old, active) = (self.read(mask), self.active_mask());
        let new = self.without(&old, &active);
        self.assign(mask, &new);
    }

    /// Whether lanes can leave the block around `statement` inside of it.
    fn leaves(statement: &Statement, in_loop: bool) -> bool {
        match statement {
            Statement::Return => true,
            Statement::Break | Statement::Continue => !in_loop,
            _ => {
                let in_loop = in_loop || matches!(statement, Statement::For { .. } | Statement::While { .. });
                statement.blocks().into_iter().flatten().flatten().any(|s| Self::leaves(s, in_loop))
            }
        }
    }

    /// Finds out which lanes are still there after a statement that some may
    /// have left the block in.
    fn after(&mut self, statement: &Statement, reached: bool) -> Next {
        if !reached {
            return Next::Elsewhere;
        }
        let staying = match self.loops.last() {
            Some(innermost) => innermost.masks.as_ref().map(|[_, round]| round.clone()),
            None => self.alive.clone(),
        };
        let Some(staying) = staying.filter(|_| Self::leaves(statement, false)) else { return Next::Statement };
        let mut mask = self.read(&staying);
        if self.active.is_some() {
            let active = self.active_mask();
            mask = self.both(&active, &mask);
        }
        self.active = Some(self.variables(&mask));
        let any = self.any(&mask);
        let rest = self.b.create_block();
        let end = self.ends.last().copied().unwrap_or(self.end);
        self.b.ins().brif(any, rest, &[], end, &[]);
        self.b.seal_block(rest);
        self.b.switch_to_block(rest);
        Next::Statement
    }

    /// Emits a block for the lanes in `active`, then goes to `end`.
    fn nested(&mut self, block: &Block, active: Option<Vec<Variable>>, end: Label) -> bool {
        let before = std::mem::replace(&mut self.active, active);
        self.ends.push(end);
        let reached = self.block(block);
        if reached {
            self.b.ins().jump(end, &[]);
        }
        self.ends.pop();
        self.active = before;
        reached
    }

    fn branch(&mut self, condition: ValueID, then: &Block, otherwise: &Block) -> bool {
        let scope = self.scope.len();
        let merge = self.b.create_block();
        let mut reached = true;
        if let Some(condition) = self.uniform(condition) {
            let (first, second) = (self.b.create_block(), self.b.create_block());
            self.b.ins().brif(condition, first, &[], second, &[]);
            self.b.seal_block(first);
            self.b.seal_block(second);
            self.b.switch_to_block(first);
            let active = self.active.clone();
            let then = self.nested(then, active.clone(), merge);
            self.b.switch_to_block(second);
            let otherwise = self.nested(otherwise, active, merge);
            reached = then || otherwise;
        } else {
            let condition = self.varying(condition);
            let mut yes = condition.clone();
            if self.active.is_some() {
                let active = self.active_mask();
                yes = self.both(&active, &yes);
            }
            let no = if otherwise.is_empty() {
                None
            } else {
                let active = self.active_mask();
                let no = self.without(&active, &condition);
                Some(self.variables(&no))
            };
            let yes_variables = self.variables(&yes);
            let any = self.any(&yes);
            let (first, second) = (self.b.create_block(), self.b.create_block());
            self.b.ins().brif(any, first, &[], second, &[]);
            self.b.seal_block(first);
            self.b.switch_to_block(first);
            self.nested(then, Some(yes_variables), second);
            self.b.seal_block(second);
            self.b.switch_to_block(second);
            if let Some(no) = no {
                let mask = self.read(&no);
                let any = self.any(&mask);
                let third = self.b.create_block();
                self.b.ins().brif(any, third, &[], merge, &[]);
                self.b.seal_block(third);
                self.b.switch_to_block(third);
                self.nested(otherwise, Some(no), merge);
            } else {
                self.b.ins().jump(merge, &[]);
            }
        }
        self.scope.truncate(scope);
        self.b.seal_block(merge);
        self.b.switch_to_block(merge);
        reached
    }

    /// Variables for the lanes of a loop that they leave one by one.
    fn loop_masks(&mut self, statement: &Statement) -> Option<[Vec<Variable>; 2]> {
        self.analysis.is_divergent(statement).then(|| {
            let mask = self.active_mask();
            [self.variables(&mask), self.variables(&mask)]
        })
    }

    fn count(&mut self, statement: &Statement, index: ValueID, start: ValueID, end: ValueID, body: &Block) {
        let scope = self.scope.len();
        let scalar = self.kernel.scalar(index);
        let shape = self.analysis.shape(index);
        let first = match shape {
            Shape::Varying => self.varying(start),
            Shape::Uniform | Shape::Linear(_) => vec![self.leading(start)],
        };
        let variables = self.variables(&first);
        self.values[index.0 as usize] = Some(Data::Kept(shape, variables.clone()));
        let masks = self.loop_masks(statement);
        let [head, round, next, exit] = std::array::from_fn(|_| self.b.create_block());
        self.b.ins().jump(head, &[]);
        self.b.switch_to_block(head);
        let mut active = self.active.clone();
        let go_on = match &masks {
            None => {
                let (i, end) = (self.leading(index), self.leading(end));
                self.compare_scalars(scalar, CompareOp::Lt, i, end)
            }
            Some([running, this_round]) => {
                let (i, end) = (self.varying(index), self.varying(end));
                let below = self.compare_vectors(scalar, CompareOp::Lt, &i, &end);
                let old = self.read(running);
                let mask = self.both(&old, &below);
                self.assign(running, &mask);
                self.assign(this_round, &mask);
                active = Some(self.variables(&mask));
                self.any(&mask)
            }
        };
        self.b.ins().brif(go_on, round, &[], exit, &[]);
        self.b.seal_block(round);
        self.b.switch_to_block(round);
        self.loops.push(Loop { next, exit, masks });
        self.nested(body, active, next);
        self.loops.pop();
        self.b.seal_block(next);
        self.b.switch_to_block(next);
        for variable in &variables {
            let value = self.b.use_var(*variable);
            let ty = self.types[&variable.as_u32()];
            let raised = if ty.is_vector() {
                let one = self.b.ins().iconst(ty.lane_type(), 1);
                let ones = self.b.ins().splat(ty, one);
                self.b.ins().iadd(value, ones)
            } else {
                self.b.ins().iadd_imm_s(value, 1)
            };
            self.b.def_var(*variable, raised);
        }
        self.b.ins().jump(head, &[]);
        self.b.seal_block(head);
        self.b.seal_block(exit);
        self.scope.truncate(scope);
        self.b.switch_to_block(exit);
    }

    fn repeat(&mut self, statement: &Statement, head: &Block, condition: ValueID, body: &Block) {
        let scope = self.scope.len();
        let masks = self.loop_masks(statement);
        let [start, round, next, exit] = std::array::from_fn(|_| self.b.create_block());
        self.b.ins().jump(start, &[]);
        self.b.switch_to_block(start);
        let mut active = self.active.clone();
        if let Some([running, this_round]) = &masks {
            let mask = self.read(running);
            self.assign(this_round, &mask);
            active = Some(self.variables(&mask));
            let any = self.any(&mask);
            let some = self.b.create_block();
            self.b.ins().brif(any, some, &[], exit, &[]);
            self.b.switch_to_block(some);
        }
        self.loops.push(Loop { next, exit, masks: masks.clone() });
        let before = std::mem::replace(&mut self.active, active);
        self.ends.push(next);
        // The body sees the values of the head, so both are one scope.
        let mut reached = true;
        for statement in head {
            match self.statement(statement) {
                Next::Statement => {}
                Next::End => {
                    self.b.ins().jump(next, &[]);
                    reached = false;
                    break;
                }
                Next::Elsewhere => {
                    reached = false;
                    break;
                }
            }
        }
        if reached {
            match self.data(condition) {
                Data::Uniform(condition) => {
                    self.b.ins().brif(condition, round, &[], exit, &[]);
                }
                _ => {
                    let condition = self.varying(condition);
                    let active = self.active_mask();
                    let leaving = self.without(&active, &condition);
                    let staying = self.both(&active, &condition);
                    for mask in masks.iter().flatten() {
                        let old = self.read(mask);
                        let new = self.without(&old, &leaving);
                        self.assign(mask, &new);
                    }
                    self.active = Some(self.variables(&staying));
                    let any = self.any(&staying);
                    self.b.ins().brif(any, round, &[], next, &[]);
                }
            }
            self.b.switch_to_block(round);
            let active = self.active.clone();
            self.nested(body, active, next);
        }
        self.ends.pop();
        self.active = before;
        self.loops.pop();
        self.b.switch_to_block(next);
        self.b.ins().jump(start, &[]);
        self.b.seal_block(start);
        self.b.seal_block(exit);
        self.b.seal_block(next);
        self.scope.truncate(scope);
        self.b.switch_to_block(exit);
    }

    /// Leaves the function and lets it be entered again here.
    fn barrier(&mut self) {
        let scope = self.scope.clone();
        let mut places = Vec::new();
        for variable in scope {
            let ty = self.types[&variable.as_u32()];
            let offset = *self.offsets.entry(variable.as_u32()).or_insert_with(|| {
                let offset = self.context_size.next_multiple_of(ty.bytes());
                self.context_size = offset + ty.bytes();
                offset
            });
            places.push((variable, ty, offset as i32));
        }
        for (variable, _, offset) in &places {
            let value = self.b.use_var(*variable);
            self.b.ins().store(Self::flags(), value, self.context, *offset);
        }
        let resume = self.b.create_block();
        self.resumes.push(resume);
        let state = self.b.ins().iconst(types::I32, self.resumes.len() as i64);
        self.b.ins().return_(&[state]);
        self.b.switch_to_block(resume);
        for (variable, ty, offset) in places {
            let value = self.b.ins().load(ty, Self::flags(), self.context, offset);
            self.b.def_var(variable, value);
        }
    }

    // Memory.

    /// The type of an element in memory, and the vector it becomes part of.
    fn memory_type(scalar: Scalar) -> Type {
        match scalar {
            Scalar::Bool | Scalar::I8 | Scalar::U8 => types::I8,
            Scalar::I16 | Scalar::U16 | Scalar::F16 => types::I16,
            Scalar::I32 | Scalar::U32 => types::I32,
            Scalar::F32 => types::F32,
            Scalar::I64 | Scalar::U64 => types::I64,
            Scalar::F64 => types::F64,
        }
    }

    /// Loads an element as [`Self::scalar_type`] says, but halves as their
    /// bits in 32. Of a `bool` one bit counts: shared memory that nobody wrote
    /// to can hold any byte, and all of the bits of a mask have to be equal.
    fn load_raw(&mut self, scalar: Scalar, address: Value) -> Value {
        let flags = Self::flags();
        match scalar {
            Scalar::Bool => {
                let byte = self.b.ins().load(types::I8, flags, address, 0);
                self.b.ins().band_imm_s(byte, 1)
            }
            Scalar::I8 => self.b.ins().sload8(types::I32, flags, address, 0),
            Scalar::U8 => self.b.ins().uload8(types::I32, flags, address, 0),
            Scalar::I16 => self.b.ins().sload16(types::I32, flags, address, 0),
            Scalar::U16 | Scalar::F16 => self.b.ins().uload16(types::I32, flags, address, 0),
            _ => self.b.ins().load(Self::memory_type(scalar), flags, address, 0),
        }
    }

    fn store_raw(&mut self, scalar: Scalar, value: Value, address: Value) {
        let flags = Self::flags();
        match scalar.size() {
            1 if scalar != Scalar::Bool => self.b.ins().istore8(flags, value, address, 0),
            2 => self.b.ins().istore16(flags, value, address, 0),
            _ => self.b.ins().store(flags, value, address, 0),
        };
    }

    fn load_scalar(&mut self, scalar: Scalar, address: Value) -> Value {
        let raw = self.load_raw(scalar, address);
        if scalar == Scalar::F16 { self.scalar_from_half(raw) } else { raw }
    }

    fn store_scalar(&mut self, scalar: Scalar, value: Value, address: Value) {
        let value = if scalar == Scalar::F16 { self.half_from_scalar(value) } else { value };
        self.store_raw(scalar, value, address);
    }

    /// One element per lane from the addresses.
    fn load_lanes(&mut self, scalar: Scalar, addresses: &[Value]) -> Vec<Value> {
        if scalar == Scalar::Bool {
            let lanes: Vec<_> = addresses
                .iter()
                .map(|address| {
                    let byte = self.b.ins().uload8(types::I32, Self::flags(), *address, 0);
                    let bit = self.b.ins().band_imm_s(byte, 1);
                    self.b.ins().ineg(bit)
                })
                .collect();
            return self.gather(scalar, &lanes);
        }
        let lanes: Vec<_> = addresses.iter().map(|address| self.load_raw(scalar, *address)).collect();
        if scalar == Scalar::F16 {
            let bits = self.gather(Scalar::U32, &lanes);
            return bits.into_iter().map(|part| self.halves_to_floats(part)).collect();
        }
        self.gather(scalar, &lanes)
    }

    fn store_lanes(&mut self, scalar: Scalar, parts: &[Value], addresses: &[Value]) {
        let parts = self.stored(scalar, parts);
        let held = if scalar == Scalar::F16 { Scalar::U16 } else { scalar };
        for (lane, address) in (0..).zip(addresses) {
            let value = self.lane(held, &parts, lane);
            if scalar == Scalar::Bool {
                let bit = self.b.ins().band_imm_s(value, 1);
                self.b.ins().istore8(Self::flags(), bit, *address, 0);
            } else {
                self.store_raw(held, value, *address);
            }
        }
    }

    /// Halves as their bits, everything else as it is.
    fn stored(&mut self, scalar: Scalar, parts: &[Value]) -> Vec<Value> {
        if scalar == Scalar::F16 {
            parts.iter().map(|part| self.halves_from_floats(*part)).collect()
        } else {
            parts.to_vec()
        }
    }

    /// Neighbouring elements, one per lane.
    fn load_row(&mut self, scalar: Scalar, address: Value) -> Vec<Value> {
        let flags = Self::flags();
        match scalar {
            Scalar::Bool => {
                let addresses: Vec<_> = (0..self.lanes).map(|i| self.b.ins().iadd_imm_s(address, i as i64)).collect();
                self.load_lanes(scalar, &addresses)
            }
            Scalar::I8 | Scalar::U8 => {
                let mut out = Vec::new();
                for start in (0..self.lanes).step_by(8) {
                    // Four lanes must not read eight bytes.
                    let bytes = if self.lanes >= 8 {
                        let bytes = self.b.ins().load(types::I64, flags, address, start as i32);
                        self.b.ins().scalar_to_vector(types::I64X2, bytes)
                    } else {
                        let bytes = self.b.ins().load(types::I32, flags, address, 0);
                        self.b.ins().scalar_to_vector(types::I32X4, bytes)
                    };
                    let bytes = self.retype(bytes, types::I8X16);
                    let signed = scalar == Scalar::I8;
                    let halves = if signed { self.b.ins().swiden_low(bytes) } else { self.b.ins().uwiden_low(bytes) };
                    out.push(if signed { self.b.ins().swiden_low(halves) } else { self.b.ins().uwiden_low(halves) });
                    if self.lanes >= 8 {
                        out.push(if signed {
                            self.b.ins().swiden_high(halves)
                        } else {
                            self.b.ins().uwiden_high(halves)
                        });
                    }
                }
                out
            }
            Scalar::I16 | Scalar::U16 | Scalar::F16 => (0..self.lanes / 4)
                .map(|part| {
                    let offset = part as i32 * 8;
                    if scalar == Scalar::I16 {
                        return self.b.ins().sload16x4(flags, address, offset);
                    }
                    let bits = self.b.ins().uload16x4(flags, address, offset);
                    if scalar == Scalar::F16 { self.halves_to_floats(bits) } else { bits }
                })
                .collect(),
            _ => (0..self.parts(scalar))
                .map(|part| self.b.ins().load(Self::vector_type(scalar), flags, address, part as i32 * 16))
                .collect(),
        }
    }

    fn store_row(&mut self, scalar: Scalar, parts: &[Value], address: Value) {
        let flags = Self::flags();
        if scalar == Scalar::Bool {
            let addresses: Vec<_> = (0..self.lanes).map(|i| self.b.ins().iadd_imm_s(address, i as i64)).collect();
            return self.store_lanes(scalar, parts, &addresses);
        }
        let parts = self.stored(scalar, parts);
        if scalar.size() >= 4 {
            for (part, value) in (0..).zip(&parts) {
                self.b.ins().store(flags, *value, address, part * 16);
            }
            return;
        }
        // The values fit, so saturating changes none of them.
        let signed = scalar.is_signed();
        let mut offset = 0;
        for pair in parts.chunks(2) {
            let (low, high) = (pair[0], pair[pair.len() - 1]);
            let mut row = if signed { self.b.ins().snarrow(low, high) } else { self.b.ins().unarrow(low, high) };
            let mut bytes = pair.len() as i32 * 8;
            if scalar.size() == 1 {
                row = if signed { self.b.ins().snarrow(row, row) } else { self.b.ins().unarrow(row, row) };
                bytes /= 2;
            }
            match bytes {
                16 => {
                    self.b.ins().store(flags, row, address, offset);
                }
                8 => {
                    let row = self.retype(row, types::I64X2);
                    let low = self.b.ins().extractlane(row, 0);
                    self.b.ins().store(flags, low, address, offset);
                }
                _ => {
                    let row = self.retype(row, types::I32X4);
                    let low = self.b.ins().extractlane(row, 0);
                    self.b.ins().store(flags, low, address, offset);
                }
            }
            offset += bytes;
        }
    }

    /// The address that the index counts from, given its parts in one lane.
    fn displaced(&mut self, address: &Address, root: Value, base: Option<Value>) -> Value {
        let mut start = root;
        if let Some(base) = base {
            let bytes = self.b.ins().imul_imm_s(base, address.stride as i64);
            start = self.b.ins().iadd(start, bytes);
        }
        if address.offset == 0 { start } else { self.b.ins().iadd_imm_s(start, address.offset as i64) }
    }

    /// The address of an element, given its parts in one lane.
    fn element(&mut self, address: &Address, root: Value, base: Option<Value>, index: Value) -> Value {
        let start = self.displaced(address, root, base);
        self.array_element(start, index, address.stride)
    }

    fn root(&mut self, address: &Address) -> Data {
        match address.root {
            Root::Pointer(pointer) => self.data(pointer),
            Root::Parameter(index) => match self.parameters[index as usize] {
                Some(pointer) => Data::Uniform(pointer),
                None => unreachable!("the parameter is a buffer"),
            },
        }
    }

    /// Finds out how the lanes reach memory.
    fn reach(&mut self, address: &Address, size: u32) -> Reach {
        let root = self.root(address);
        let base = address.base.map(|base| self.data(base));
        let index = self.data(address.index);
        let bound = address.bound.map(|bound| self.data(bound));
        let common = |data: &Option<Data>| match data {
            None => Some(None),
            Some(Data::Uniform(value)) => Some(Some(*value)),
            _ => None,
        };
        let (Data::Uniform(root), Some(base), Some(bound)) = (&root, common(&base), common(&bound)) else {
            return Reach::Lanes;
        };
        match index {
            Data::Uniform(index) => {
                let inside = bound.map(|bound| self.b.ins().icmp(IntCC::UnsignedLessThan, index, bound));
                Reach::Same(self.element(address, *root, base, index), inside)
            }
            Data::Linear(first, step) if step == 1 && address.stride == size => {
                let inside = bound.map(|bound| {
                    let last = self.b.ins().uextend(types::I64, first);
                    let last = self.b.ins().iadd_imm_s(last, self.lanes as i64 - 1);
                    let bound = self.b.ins().uextend(types::I64, bound);
                    self.b.ins().icmp(IntCC::UnsignedLessThan, last, bound)
                });
                Reach::Row(self.element(address, *root, base, first), inside)
            }
            _ => Reach::Lanes,
        }
    }

    /// The address for each lane, or `instead` for lanes that are not active
    /// or outside.
    fn lane_addresses(&mut self, address: &Address, instead: Value) -> Vec<Value> {
        // What is the same in all lanes is computed once.
        let start = match (self.root(address), address.base.map(|base| self.data(base))) {
            (Data::Uniform(root), None) => Ok(self.displaced(address, root, None)),
            (Data::Uniform(root), Some(Data::Uniform(base))) => Ok(self.displaced(address, root, Some(base))),
            _ => Err(match address.root {
                Root::Pointer(pointer) => self.varying(pointer),
                Root::Parameter(_) => match self.root(address) {
                    Data::Uniform(value) => self.splat(Scalar::U64, value),
                    _ => unreachable!("a parameter is the same in all lanes"),
                },
            }),
        };
        let base = match (&start, address.base) {
            (Err(_), Some(base)) => Some(self.varying(base)),
            _ => None,
        };
        let same = self.uniform(address.index);
        let index = self.varying(address.index);
        let mut mask = match &self.active {
            Some(_) => Some(self.active_mask()),
            None => None,
        };
        if let Some(bound) = address.bound {
            let bound = self.varying(bound);
            let inside = self.compare_vectors(Scalar::U32, CompareOp::Lt, &index, &bound);
            mask = Some(match mask {
                Some(mask) => self.both(&mask, &inside),
                None => inside,
            });
        }
        (0..self.lanes)
            .map(|lane| {
                let start = match &start {
                    Ok(start) => *start,
                    Err(root) => {
                        let root = self.lane(Scalar::U64, root, lane);
                        let base = base.as_ref().map(|base| self.lane(Scalar::U64, base, lane));
                        self.displaced(address, root, base)
                    }
                };
                let index = match same {
                    Some(index) => index,
                    None => self.lane(Scalar::U32, &index, lane),
                };
                let element = self.array_element(start, index, address.stride);
                self.choose(mask.as_deref(), lane, element, instead)
            })
            .collect()
    }

    fn choose(&mut self, mask: Option<&[Value]>, lane: u32, yes: Value, no: Value) -> Value {
        let Some(mask) = mask else { return yes };
        let taken = self.lane(Scalar::Bool, mask, lane);
        self.b.ins().select(taken, yes, no)
    }

    fn nothing(&mut self) -> Value {
        self.b.ins().iconst(types::I64, NOTHING.0.as_ptr() as i64)
    }

    /// Whether all lanes are active, if it takes a look to know.
    fn all_active(&mut self) -> Option<Value> {
        self.active.is_some().then(|| {
            let active = self.active_mask();
            self.all(&active)
        })
    }

    fn condition(&mut self, a: Option<Value>, b: Option<Value>) -> Option<Value> {
        match (a, b) {
            (Some(a), Some(b)) => Some(self.b.ins().band(a, b)),
            (a, b) => a.or(b),
        }
    }

    /// Does the usual thing if `condition` holds, and otherwise the slow one.
    fn fast_or_slow(
        &mut self,
        condition: Option<Value>,
        fast: impl FnOnce(&mut Self) -> Vec<Value>,
        slow: impl FnOnce(&mut Self) -> Vec<Value>,
    ) -> Vec<Value> {
        let Some(condition) = condition else { return fast(self) };
        let [quick, careful, merge] = std::array::from_fn(|_| self.b.create_block());
        self.b.set_cold_block(careful);
        self.b.ins().brif(condition, quick, &[], careful, &[]);
        self.b.seal_block(quick);
        self.b.seal_block(careful);
        self.b.switch_to_block(quick);
        let values = fast(self);
        let results: Vec<_> = values
            .iter()
            .map(|value| {
                let ty = self.b.func.dfg.value_type(*value);
                self.b.append_block_param(merge, ty)
            })
            .collect();
        let arguments: Vec<_> = values.iter().map(|v| (*v).into()).collect();
        self.b.ins().jump(merge, &arguments);
        self.b.switch_to_block(careful);
        let values = slow(self);
        let arguments: Vec<_> = values.iter().map(|v| (*v).into()).collect();
        self.b.ins().jump(merge, &arguments);
        self.b.seal_block(merge);
        self.b.switch_to_block(merge);
        results
    }

    fn load(&mut self, address: &Address, scalar: Scalar) -> Data {
        match self.reach(address, scalar.size()) {
            Reach::Same(place, inside) => {
                let place = match inside {
                    Some(inside) => {
                        let nothing = self.nothing();
                        self.b.ins().select(inside, place, nothing)
                    }
                    None => place,
                };
                Data::Uniform(self.load_scalar(scalar, place))
            }
            Reach::Row(place, inside) => {
                // Without a bound only the active lanes are known to be inside.
                let condition = if inside.is_some() { inside } else { self.all_active() };
                Data::Varying(self.fast_or_slow(
                    condition,
                    |this| this.load_row(scalar, place),
                    |this| this.load_each(address, scalar),
                ))
            }
            Reach::Lanes => Data::Varying(self.load_each(address, scalar)),
        }
    }

    fn load_each(&mut self, address: &Address, scalar: Scalar) -> Vec<Value> {
        let nothing = self.nothing();
        let places = self.lane_addresses(address, nothing);
        self.load_lanes(scalar, &places)
    }

    fn store_each(&mut self, address: &Address, value: ValueID) {
        let places = self.lane_addresses(address, self.context);
        let parts = self.varying(value);
        self.store_lanes(self.kernel.scalar(value), &parts, &places);
    }

    fn store(&mut self, address: &Address, value: ValueID) {
        let scalar = self.kernel.scalar(value);
        match (self.reach(address, scalar.size()), self.uniform(value)) {
            (Reach::Same(place, inside), Some(value)) => {
                let place = match inside {
                    Some(inside) => self.b.ins().select(inside, place, self.context),
                    None => place,
                };
                self.store_scalar(scalar, value, place);
            }
            (Reach::Row(place, inside), _) => {
                let active = self.all_active();
                let condition = self.condition(inside, active);
                self.fast_or_slow(
                    condition,
                    |this| {
                        let parts = this.varying(value);
                        this.store_row(scalar, &parts, place);
                        Vec::new()
                    },
                    |this| {
                        this.store_each(address, value);
                        Vec::new()
                    },
                );
            }
            _ => self.store_each(address, value),
        }
    }

    /// An index into an array without bound: that of lanes that are not active
    /// may be anything, and becomes zero.
    fn safe_index(&mut self, index: ValueID) -> Vec<Value> {
        let index = self.varying(index);
        if self.active.is_none() {
            return index;
        }
        let active = self.active_mask();
        self.both(&active, &index)
    }

    /// `base + index * size` for each lane.
    fn array_addresses(&mut self, base: Value, index: &[Value], size: u32) -> Vec<Value> {
        (0..self.lanes)
            .map(|lane| {
                let index = self.lane(Scalar::U32, index, lane);
                self.array_element(base, index, size)
            })
            .collect()
    }

    fn shared_array(&mut self, id: SharedID) -> (Scalar, Value) {
        let offset = self.shared[id.0 as usize];
        (self.kernel.shared[id.0 as usize].scalar, self.b.ins().iadd_imm_s(self.shared_base, offset as i64))
    }

    fn array_element(&mut self, base: Value, index: Value, size: u32) -> Value {
        let index = self.b.ins().uextend(types::I64, index);
        let bytes = self.b.ins().imul_imm_s(index, size as i64);
        self.b.ins().iadd(base, bytes)
    }

    fn load_shared(&mut self, id: SharedID, index: ValueID) -> Data {
        let (scalar, base) = self.shared_array(id);
        match self.data(index) {
            Data::Uniform(index) => {
                let place = self.array_element(base, index, scalar.size());
                Data::Uniform(self.load_scalar(scalar, place))
            }
            Data::Linear(first, 1) => {
                let condition = self.all_active();
                Data::Varying(self.fast_or_slow(
                    condition,
                    |this| {
                        let place = this.array_element(base, first, scalar.size());
                        this.load_row(scalar, place)
                    },
                    |this| this.load_shared_each(base, scalar, index),
                ))
            }
            _ => Data::Varying(self.load_shared_each(base, scalar, index)),
        }
    }

    fn load_shared_each(&mut self, base: Value, scalar: Scalar, index: ValueID) -> Vec<Value> {
        let index = self.safe_index(index);
        let places = self.array_addresses(base, &index, scalar.size());
        self.load_lanes(scalar, &places)
    }

    fn store_shared(&mut self, id: SharedID, index: ValueID, value: ValueID) {
        let (scalar, base) = self.shared_array(id);
        let data = self.data(index);
        if let (Data::Uniform(index), Some(value)) = (&data, self.uniform(value)) {
            let place = self.array_element(base, *index, scalar.size());
            return self.store_scalar(scalar, value, place);
        }
        if let Data::Linear(first, 1) = data {
            let condition = self.all_active();
            self.fast_or_slow(
                condition,
                |this| {
                    let place = this.array_element(base, first, scalar.size());
                    let parts = this.varying(value);
                    this.store_row(scalar, &parts, place);
                    Vec::new()
                },
                |this| {
                    this.store_shared_each(base, scalar, index, value);
                    Vec::new()
                },
            );
            return;
        }
        self.store_shared_each(base, scalar, index, value);
    }

    fn store_shared_each(&mut self, base: Value, scalar: Scalar, index: ValueID, value: ValueID) {
        let places = self.shared_places(base, scalar, index);
        let parts = self.varying(value);
        self.store_lanes(scalar, &parts, &places);
    }

    /// The address for each lane, or the sink for lanes that are not active.
    fn shared_places(&mut self, base: Value, scalar: Scalar, index: ValueID) -> Vec<Value> {
        let index = self.varying(index);
        let places = self.array_addresses(base, &index, scalar.size());
        let mask = self.active.is_some().then(|| self.active_mask());
        let places = (0..).zip(places).map(|(lane, place)| self.choose(mask.as_deref(), lane, place, self.context));
        places.collect()
    }

    /// The bytes one element of a private array takes in a lane.
    fn slot_size(scalar: Scalar) -> u32 {
        scalar.size().max(4)
    }

    fn load_local(&mut self, id: LocalID, index: Option<ValueID>) -> Data {
        let scalar = self.kernel.locals[id.0 as usize].scalar;
        let offset = match (&self.locals[id.0 as usize], index) {
            (LocalSlot::Variable(variables), _) => {
                let variables = variables.clone();
                let values = self.read(&variables);
                return if self.analysis.is_local_varying(id) {
                    Data::Varying(values)
                } else {
                    Data::Uniform(values[0])
                };
            }
            (LocalSlot::Array(offset), _) => *offset,
        };
        let Some(index) = index else { unreachable!("the validator checked that arrays are indexed") };
        let base = self.b.ins().iadd_imm_s(self.context, offset as i64);
        let size = Self::slot_size(scalar);
        if let Some(index) = self.uniform(index) {
            let row = self.array_element(base, index, size * self.lanes);
            let ty = Self::vector_type(scalar);
            let parts = (0..self.parts(scalar)).map(|p| self.b.ins().load(ty, Self::flags(), row, p as i32 * 16));
            return Data::Varying(parts.collect());
        }
        let index = self.safe_index(index);
        let rows = self.array_addresses(base, &index, size * self.lanes);
        let ty = Self::vector_type(scalar).lane_type();
        let lanes: Vec<_> = (0i32..)
            .zip(rows)
            .map(|(lane, row)| self.b.ins().load(ty, Self::flags(), row, lane * size as i32))
            .collect();
        Data::Varying(self.gather(scalar, &lanes))
    }

    /// `whole` says that lanes which are not active have no use for the
    /// variable.
    fn store_local(&mut self, id: LocalID, index: Option<ValueID>, value: ValueID, whole: bool) {
        let scalar = self.kernel.locals[id.0 as usize].scalar;
        let offset = match &self.locals[id.0 as usize] {
            LocalSlot::Variable(variables) => {
                let variables = variables.clone();
                let new = if !self.analysis.is_local_varying(id) {
                    vec![self.leading(value)]
                } else {
                    let new = self.varying(value);
                    if self.active.is_some() && !whole {
                        let (active, old) = (self.active_mask(), self.read(&variables));
                        self.blend(scalar, &active, &new, &old)
                    } else {
                        new
                    }
                };
                return self.assign(&variables, &new);
            }
            LocalSlot::Array(offset) => *offset,
        };
        let Some(index) = index else { unreachable!("the validator checked that arrays are indexed") };
        let base = self.b.ins().iadd_imm_s(self.context, offset as i64);
        let size = Self::slot_size(scalar);
        let mut parts = self.varying(value);
        if let Some(index) = self.uniform(index) {
            let row = self.array_element(base, index, size * self.lanes);
            if self.active.is_some() {
                let ty = Self::vector_type(scalar);
                let old: Vec<_> = (0..self.parts(scalar))
                    .map(|part| self.b.ins().load(ty, Self::flags(), row, part as i32 * 16))
                    .collect();
                let active = self.active_mask();
                parts = self.blend(scalar, &active, &parts, &old);
            }
            for (part, value) in (0..).zip(&parts) {
                self.b.ins().store(Self::flags(), *value, row, part * 16);
            }
            return;
        }
        let index = self.varying(index);
        let rows = self.array_addresses(base, &index, size * self.lanes);
        let mask = self.active.is_some().then(|| self.active_mask());
        for (lane, row) in (0..).zip(rows) {
            let place = self.b.ins().iadd_imm_s(row, (lane * size) as i64);
            let place = self.choose(mask.as_deref(), lane, place, self.context);
            let value = self.lane(scalar, &parts, lane);
            self.b.ins().store(Self::flags(), value, place, 0);
        }
    }

    // Atomic operations.

    /// The address for each lane, or the sink for lanes that change nothing.
    fn atomic_places(&mut self, place: &AtomicPlace, scalar: Scalar) -> Vec<Value> {
        match place {
            AtomicPlace::Buffer(address) => self.lane_addresses(address, self.context),
            AtomicPlace::Shared { id, index } => {
                let (_, base) = self.shared_array(*id);
                self.shared_places(base, scalar, *index)
            }
        }
    }

    fn atomic(&mut self, id: ValueID, op: AtomicOp, place: &AtomicPlace, value: ValueID) -> Data {
        let scalar = self.kernel.scalar(id);
        let signed = scalar.is_signed();
        let rmw = match op {
            AtomicOp::Load | AtomicOp::Store => None,
            AtomicOp::Add => Some((AtomicRmwOp::Add, SubgroupOp::Add)),
            AtomicOp::Sub => Some((AtomicRmwOp::Sub, SubgroupOp::Add)),
            AtomicOp::Min if signed => Some((AtomicRmwOp::Smin, SubgroupOp::Min)),
            AtomicOp::Min => Some((AtomicRmwOp::Umin, SubgroupOp::Min)),
            AtomicOp::Max if signed => Some((AtomicRmwOp::Smax, SubgroupOp::Max)),
            AtomicOp::Max => Some((AtomicRmwOp::Umax, SubgroupOp::Max)),
            AtomicOp::And => Some((AtomicRmwOp::And, SubgroupOp::And)),
            AtomicOp::Or => Some((AtomicRmwOp::Or, SubgroupOp::Or)),
            AtomicOp::Xor => Some((AtomicRmwOp::Xor, SubgroupOp::Xor)),
            AtomicOp::Exchange => Some((AtomicRmwOp::Xchg, SubgroupOp::Add)),
        };
        // An exchange may move the bits of a float.
        let held = Self::scalar_type(scalar);
        let ty = if Self::is_wide(scalar) { types::I64 } else { types::I32 };
        let flags = Self::flags().with_aligned(true);
        let values = self.varying(value);
        // Lanes that only add to one place do it together.
        if let (Some((rmw, reduction)), false) = (rmw, op == AtomicOp::Exchange || self.used.contains(&id))
            && let AtomicPlace::Buffer(address) = place
            && let Reach::Same(place, inside) = self.reach(address, scalar.size())
        {
            let total = self.reduce(reduction, scalar, &values);
            let place = match inside {
                Some(inside) => self.b.ins().select(inside, place, self.context),
                None => place,
            };
            let old = self.b.ins().atomic_rmw(ty, flags, rmw, place, total);
            return Data::Varying(self.splat(scalar, old));
        }
        let places = self.atomic_places(place, scalar);
        let lanes: Vec<_> = (0..)
            .zip(places)
            .map(|(lane, place)| {
                let value = self.lane(scalar, &values, lane);
                let value = self.retype(value, ty);
                let old = match (op, rmw) {
                    (AtomicOp::Store, _) => {
                        self.b.ins().atomic_store(flags, value, place);
                        value
                    }
                    (_, Some((rmw, _))) => self.b.ins().atomic_rmw(ty, flags, rmw, place, value),
                    _ => self.b.ins().atomic_load(ty, flags, place),
                };
                let old = self.retype(old, held);
                self.found(id, place, old)
            })
            .collect();
        Data::Varying(self.gather(scalar, &lanes))
    }

    /// What an atomic operation gives for a lane: zero if it went to the sink.
    fn found(&mut self, id: ValueID, place: Value, old: Value) -> Value {
        if !self.used.contains(&id) {
            return old;
        }
        let missed = self.b.ins().icmp(IntCC::Equal, place, self.context);
        let ty = self.b.func.dfg.value_type(old);
        let zero = self.zero(ty);
        self.b.ins().select(missed, zero, old)
    }

    fn compare_exchange(&mut self, id: ValueID, place: &AtomicPlace, expected: ValueID, value: ValueID) -> Data {
        let scalar = self.kernel.scalar(id);
        let flags = Self::flags().with_aligned(true);
        let places = self.atomic_places(place, scalar);
        let (expected, values) = (self.varying(expected), self.varying(value));
        let lanes: Vec<_> = (0..)
            .zip(places)
            .map(|(lane, place)| {
                let (expected, value) = (self.lane(scalar, &expected, lane), self.lane(scalar, &values, lane));
                let old = self.b.ins().atomic_cas(flags, place, expected, value);
                self.found(id, place, old)
            })
            .collect();
        Data::Varying(self.gather(scalar, &lanes))
    }

    // Subgroup operations.

    fn identity(&mut self, op: SubgroupOp, scalar: Scalar) -> Value {
        let constant = match (op, scalar) {
            (SubgroupOp::Mul, s) if s.is_float() => Constant::float(s, 1.0),
            (SubgroupOp::Mul, s) => Constant::integer(s, 1),
            (SubgroupOp::Min, s) if s.is_float() => Constant::float(s, f64::INFINITY),
            (SubgroupOp::Max, s) if s.is_float() => Constant::float(s, f64::NEG_INFINITY),
            (SubgroupOp::Min, s) if s.is_signed() => Constant::integer(s, i128::MAX >> (128 - s.bits())),
            (SubgroupOp::Min, s) => Constant::integer(s, (1i128 << s.bits()) - 1),
            (SubgroupOp::Max, s) if s.is_signed() => Constant::integer(s, -(1i128 << (s.bits() - 1))),
            (SubgroupOp::And, s) => Constant::integer(s, -1),
            (_, s) if s.is_float() => Constant::float(s, 0.0),
            (_, s) => Constant::integer(s, 0),
        };
        self.constant(constant)
    }

    const fn combination(op: SubgroupOp) -> BinaryOp {
        match op {
            SubgroupOp::Add | SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd => BinaryOp::Add,
            SubgroupOp::Mul => BinaryOp::Mul,
            SubgroupOp::Min => BinaryOp::Min,
            SubgroupOp::Max => BinaryOp::Max,
            SubgroupOp::And => BinaryOp::And,
            SubgroupOp::Or => BinaryOp::Or,
            SubgroupOp::Xor => BinaryOp::Xor,
        }
    }

    /// The values of active lanes, and what changes nothing for the others.
    fn contributions(&mut self, op: SubgroupOp, scalar: Scalar, parts: &[Value]) -> Vec<Value> {
        if self.active.is_none() {
            return parts.to_vec();
        }
        let identity = self.identity(op, scalar);
        let identity = self.splat(scalar, identity);
        let active = self.active_mask();
        self.blend(scalar, &active, parts, &identity)
    }

    fn reduce(&mut self, op: SubgroupOp, scalar: Scalar, parts: &[Value]) -> Value {
        let combination = Self::combination(op);
        let mut parts = self.contributions(op, scalar, parts);
        while parts.len() > 1 {
            parts = parts
                .chunks(2)
                .map(|pair| self.binary_part(Width::Vector, scalar, combination, pair[0], pair[1]))
                .collect();
        }
        let mut total = self.b.ins().extractlane(parts[0], 0);
        for lane in 1..Self::per_part(scalar) {
            let value = self.b.ins().extractlane(parts[0], lane as u8);
            total = self.binary_part(Width::Scalar, scalar, combination, total, value);
        }
        total
    }

    fn scan(&mut self, op: SubgroupOp, scalar: Scalar, parts: &[Value]) -> Vec<Value> {
        let parts = self.contributions(op, scalar, parts);
        let mut total = self.identity(op, scalar);
        let lanes: Vec<_> = (0..self.lanes)
            .map(|lane| {
                let before = total;
                let value = self.lane(scalar, &parts, lane);
                total = self.binary_part(Width::Scalar, scalar, BinaryOp::Add, total, value);
                if op == SubgroupOp::ExclusiveAdd { before } else { total }
            })
            .collect();
        self.gather(scalar, &lanes)
    }

    /// What a `U32` value is in a lane, if that is known now.
    fn known(&self, value: ValueID, lane: u32, depth: u32) -> Option<Constant> {
        match self.definitions[value.0 as usize]? {
            Op::Constant(constant) => Some(constant),
            Op::Builtin(Builtin::Lane) => Some(Constant::u32(lane)),
            Op::Binary(op, a, b) if depth > 0 => {
                self.known(a, lane, depth - 1)?.binary(op, self.known(b, lane, depth - 1)?)
            }
            _ => None,
        }
    }

    fn shuffle(&mut self, scalar: Scalar, value: ValueID, lane: ValueID) -> Data {
        if let Some(value) = self.uniform(value) {
            return Data::Uniform(value);
        }
        let parts = self.varying(value);
        let known: Option<Vec<u32>> =
            (0..self.lanes).map(|l| self.known(lane, l, 4).map(|c| c.bits as u32 % self.lanes)).collect();
        if let Some(sources) = known {
            if sources.iter().all(|source| *source == sources[0]) {
                return Data::Uniform(self.lane(scalar, &parts, sources[0]));
            }
            let shuffled = sources.chunks(4).map(|sources| self.permute(scalar, &parts, sources));
            return Data::Varying(shuffled.collect());
        }
        // Only a look into memory finds a lane by a number.
        let slot = self.b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, self.lanes * 4, 4));
        for (index, part) in (0..).zip(&parts) {
            self.b.ins().stack_store(types::I64, *part, slot, index * 16);
        }
        let start = self.b.ins().stack_addr(types::I64, slot, 0);
        let ty = Self::vector_type(scalar).lane_type();
        if let Some(lane) = self.uniform(lane) {
            let lane = self.b.ins().band_imm_s(lane, self.lanes as i64 - 1);
            let place = self.array_element(start, lane, 4);
            return Data::Uniform(self.b.ins().load(ty, Self::flags(), place, 0));
        }
        let lane = self.varying(lane);
        let mask = self.b.ins().iconst(types::I32, self.lanes as i64 - 1);
        let mask = self.b.ins().splat(types::I32X4, mask);
        let lane: Vec<_> = lane.iter().map(|l| self.b.ins().band(*l, mask)).collect();
        let places = self.array_addresses(start, &lane, 4);
        let lanes: Vec<_> = places.iter().map(|place| self.b.ins().load(ty, Self::flags(), *place, 0)).collect();
        Data::Varying(self.gather(scalar, &lanes))
    }

    /// A vector of the given lanes.
    fn permute(&mut self, scalar: Scalar, parts: &[Value], sources: &[u32]) -> Value {
        let mut from: Vec<u32> = sources.iter().map(|lane| lane / 4).collect();
        from.sort_unstable();
        from.dedup();
        if from.len() > 2 {
            let lanes: Vec<_> = sources.iter().map(|lane| self.lane(scalar, parts, *lane)).collect();
            return self.gather(scalar, &lanes)[0];
        }
        let (a, b) = (from[0], from[from.len() - 1]);
        let bytes = sources.iter().flat_map(|lane| {
            let start = if lane / 4 == a { lane % 4 * 4 } else { 16 + lane % 4 * 4 };
            (0..4).map(move |byte| (start + byte) as u8)
        });
        self.shuffle_bytes(parts[a as usize], parts[b as usize], &bytes.collect::<Vec<_>>())
    }

    /// Bytes of `a` (0 to 15) and `b` (16 to 31), as a vector like `a`.
    fn shuffle_bytes(&mut self, a: Value, b: Value, bytes: &[u8]) -> Value {
        let ty = self.b.func.dfg.value_type(a);
        let (a, b) = (self.retype(a, types::I8X16), self.retype(b, types::I8X16));
        let mask = self.b.func.dfg.immediates.push(V128Imm::from(bytes).into());
        let out = self.b.ins().shuffle(a, b, mask);
        self.retype(out, ty)
    }

    // Operations.

    fn operation(&mut self, id: ValueID, op: &Op) -> Data {
        let scalar = self.kernel.scalar(id);
        match op {
            Op::Load(address) => return self.load(address, scalar),
            Op::LoadLocal { id, index } => return self.load_local(*id, *index),
            Op::LoadShared { id, index } => return self.load_shared(*id, *index),
            Op::Atomic { op, place, value } => return self.atomic(id, *op, place, *value),
            Op::CompareExchange { place, expected, value } => {
                return self.compare_exchange(id, place, *expected, *value);
            }
            Op::Builtin(builtin) => return self.builtin(id, *builtin),
            Op::Argument(offset) => {
                let place = self.b.ins().iadd_imm_s(self.arguments, *offset as i64);
                return Data::Uniform(self.load_scalar(scalar, place));
            }
            Op::AddressOf(index) => {
                return match self.parameters[*index as usize] {
                    Some(pointer) => Data::Uniform(pointer),
                    None => unreachable!("the parameter is a buffer"),
                };
            }
            Op::Subgroup(op @ (SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd), a) => {
                let parts = self.varying(*a);
                return Data::Varying(self.scan(*op, scalar, &parts));
            }
            Op::Subgroup(op, a) => {
                let parts = self.varying(*a);
                return Data::Uniform(self.reduce(*op, scalar, &parts));
            }
            Op::Shuffle(a, lane) => return self.shuffle(scalar, *a, *lane),
            Op::Any(a) | Op::All(a) => {
                let is_any = matches!(op, Op::Any(_));
                let mask = self.varying(*a);
                let active = self.active_mask();
                let selected = if is_any { self.both(&active, &mask) } else { self.without(&active, &mask) };
                let any = self.any(&selected);
                return Data::Uniform(if is_any { any } else { self.b.ins().bxor_imm_s(any, 1) });
            }
            _ => {}
        }
        match self.analysis.shape(id) {
            Shape::Uniform => Data::Uniform(self.compute(Width::Scalar, scalar, op)[0]),
            Shape::Linear(step) => Data::Linear(self.compute(Width::Scalar, scalar, op)[0], step),
            Shape::Varying => Data::Varying(self.compute(Width::Vector, scalar, op)),
        }
    }

    fn builtin(&mut self, id: ValueID, builtin: Builtin) -> Data {
        let load = |this: &mut Self, offset: usize, axis: u8| {
            let flags = MemFlagsData::trusted();
            let offset = offset + axis as usize * 4;
            Data::Uniform(this.b.ins().load(types::I32, flags, this.frame, offset as i32))
        };
        let size = self.kernel.workgroup;
        match builtin {
            Builtin::GroupID(axis) => load(self, offset_of!(Frame, group), axis),
            Builtin::GroupCount(axis) => load(self, offset_of!(Frame, count), axis),
            Builtin::SubgroupID => load(self, offset_of!(Frame, subgroup), 0),
            Builtin::Lane => Data::Linear(self.b.ins().iconst(types::I32, 0), 1),
            Builtin::SubgroupSize => Data::Uniform(self.b.ins().iconst(types::I32, self.lanes as i64)),
            Builtin::SubgroupCount => {
                let count = size.iter().product::<u32>().div_ceil(self.lanes);
                Data::Uniform(self.b.ins().iconst(types::I32, count as i64))
            }
            Builtin::VertexIndex | Builtin::InstanceIndex => {
                unreachable!("vertex shaders are parts of kernels for this backend")
            }
            Builtin::LocalID(axis) => {
                let below: u32 = size[..axis as usize].iter().product();
                let width = size[axis as usize];
                let position = |this: &mut Self, index: Value| {
                    let index = this.b.ins().udiv_imm_u(index, below as i64);
                    this.b.ins().urem_imm_u(index, width as i64)
                };
                match self.analysis.shape(id) {
                    Shape::Uniform => Data::Uniform(position(self, self.first)),
                    Shape::Linear(step) => Data::Linear(position(self, self.first), step),
                    Shape::Varying => {
                        let index = self.lane_numbers(self.first, 1);
                        if below.is_power_of_two() && width.is_power_of_two() {
                            let mask = self.b.ins().iconst(types::I32, width as i64 - 1);
                            let mask = self.b.ins().splat(types::I32X4, mask);
                            let parts = index.iter().map(|index| {
                                let index = self.b.ins().ushr_imm_s(*index, below.trailing_zeros() as i64);
                                self.b.ins().band(index, mask)
                            });
                            return Data::Varying(parts.collect());
                        }
                        let operands: &[(Scalar, &[Value])] = &[(Scalar::U32, &index)];
                        Data::Varying(self.lane_by_lane(Scalar::U32, operands, |this, i| position(this, i[0])))
                    }
                }
            }
        }
    }

    fn operand(&mut self, width: Width, id: ValueID) -> Vec<Value> {
        match width {
            Width::Scalar => vec![self.leading(id)],
            Width::Vector => self.varying(id),
        }
    }

    /// Computes a pure operation with scalars or with vectors.
    fn compute(&mut self, width: Width, scalar: Scalar, op: &Op) -> Vec<Value> {
        match op {
            Op::Unary(op, a) => {
                let a = self.operand(width, *a);
                self.unary(width, scalar, *op, &a)
            }
            Op::Binary(op, a, b) => {
                let shift = matches!(op, BinaryOp::Shl | BinaryOp::Shr);
                if let (true, Width::Vector, Some(amount)) = (shift, width, self.uniform(*b)) {
                    // Vectors are shifted by one amount for all lanes.
                    let a = self.varying(*a);
                    return a.iter().map(|a| self.shift(scalar, *op, *a, amount)).collect();
                }
                let (a, b) = (self.operand(width, *a), self.operand(width, *b));
                self.binary(width, scalar, *op, &a, &b)
            }
            Op::Compare(op, a, b) => {
                let of = self.kernel.scalar(*a);
                let (a, b) = (self.operand(width, *a), self.operand(width, *b));
                match width {
                    Width::Scalar => vec![self.compare_scalars(of, *op, a[0], b[0])],
                    Width::Vector => self.compare_vectors(of, *op, &a, &b),
                }
            }
            Op::Select(condition, a, b) => {
                if width == Width::Scalar {
                    let condition = self.leading(*condition);
                    let (a, b) = (self.leading(*a), self.leading(*b));
                    return vec![self.b.ins().select(condition, a, b)];
                }
                let mask = self.varying(*condition);
                let (a, b) = (self.varying(*a), self.varying(*b));
                self.blend(scalar, &mask, &a, &b)
            }
            Op::Fma(a, b, c) => {
                let [a, b, c] = [a, b, c].map(|v| self.operand(width, *v));
                if super::NativeProgram::has_fma() {
                    return (0..a.len()).map(|i| self.b.ins().fma(a[i], b[i], c[i])).collect();
                }
                let address =
                    if scalar == Scalar::F64 { Host::fma64 as *const () } else { Host::fma32 as *const () } as usize;
                self.on_host(width, scalar, address, &[&a, &b, &c])
            }
            Op::Cast(a) => {
                let from = self.kernel.scalar(*a);
                let mut operand = self.operand(width, *a);
                if from == Scalar::F16 && !self.is_rounded(*a) {
                    operand = operand.iter().map(|value| self.round_half(width, *value)).collect();
                }
                // Numbers with a sign become floats at once on every processor,
                // those without in eight steps on x86.
                let from = if from == Scalar::U32 && self.is_below_sign(*a, 4) { Scalar::I32 } else { from };
                self.cast(width, from, scalar, &operand)
            }
            Op::Bitcast(a) => {
                let from = self.kernel.scalar(*a);
                let a = self.operand(width, *a);
                a.iter().map(|a| self.reinterpret(width, from, scalar, *a)).collect()
            }
            Op::Dot4 { signed, a, b } => {
                // The product is the same with the small bytes first.
                let (small, other) = if self.has_small_bytes(*b, 4) { (*b, *a) } else { (*a, *b) };
                let is_small = self.has_small_bytes(small, 4);
                let (a, b) = (self.varying(small), self.varying(other));
                let parts: Vec<_> = a.iter().zip(&b).map(|(a, b)| self.dot4(*signed, is_small, *a, *b)).collect();
                match width {
                    Width::Scalar => vec![self.b.ins().extractlane(parts[0], 0)],
                    Width::Vector => parts,
                }
            }
            _ => unreachable!("not a pure operation"),
        }
    }

    fn on_host(&mut self, width: Width, scalar: Scalar, address: usize, operands: &[&[Value]]) -> Vec<Value> {
        if width == Width::Scalar {
            let operands: Vec<_> = operands.iter().map(|o| o[0]).collect();
            return vec![self.call_host(address, &operands)];
        }
        let operands: Vec<_> = operands.iter().map(|o| (scalar, *o)).collect();
        self.lane_by_lane(scalar, &operands, |this, operands| this.call_host(address, operands))
    }

    /// Brings a 32-bit result back to the range of a smaller integer.
    fn wrap(&mut self, scalar: Scalar, value: Value) -> Value {
        if !scalar.is_integer() || scalar.size() >= 4 {
            return value;
        }
        let missing = 32 - scalar.bits() as i64;
        let high = self.b.ins().ishl_imm_s(value, missing);
        if scalar.is_signed() { self.b.ins().sshr_imm_s(high, missing) } else { self.b.ins().ushr_imm_s(high, missing) }
    }

    fn unary(&mut self, width: Width, scalar: Scalar, op: UnaryOp, a: &[Value]) -> Vec<Value> {
        let on_bits =
            matches!(op, UnaryOp::CountOnes | UnaryOp::LeadingZeros | UnaryOp::TrailingZeros | UnaryOp::ReverseBits);
        if on_bits {
            let compute = |this: &mut Self, a: Value| match op {
                UnaryOp::CountOnes => this.b.ins().popcnt(a),
                UnaryOp::LeadingZeros => this.b.ins().clz(a),
                UnaryOp::TrailingZeros => this.b.ins().ctz(a),
                _ => this.b.ins().bitrev(a),
            };
            return match width {
                Width::Scalar => vec![compute(self, a[0])],
                Width::Vector => self.lane_by_lane(scalar, &[(scalar, a)], |this, a| compute(this, a[0])),
            };
        }
        if let Some(function) = Host::unary(op) {
            return self.on_host(width, scalar, function as *const () as usize, &[a]);
        }
        let float = scalar.is_float();
        a.iter()
            .map(|a| {
                let a = *a;
                match op {
                    UnaryOp::Neg if float => self.b.ins().fneg(a),
                    UnaryOp::Neg => {
                        let negated = self.b.ins().ineg(a);
                        self.wrap(scalar, negated)
                    }
                    UnaryOp::Not if scalar == Scalar::Bool && width == Width::Scalar => self.b.ins().bxor_imm_s(a, 1),
                    UnaryOp::Not => {
                        let inverted = self.b.ins().bnot(a);
                        self.wrap(scalar, inverted)
                    }
                    UnaryOp::Abs if float => self.b.ins().fabs(a),
                    UnaryOp::Abs if scalar.is_signed() => {
                        let size = self.b.ins().iabs(a);
                        self.wrap(scalar, size)
                    }
                    UnaryOp::Abs => a,
                    UnaryOp::Floor => self.b.ins().floor(a),
                    UnaryOp::Ceil => self.b.ins().ceil(a),
                    UnaryOp::Round => self.b.ins().nearest(a),
                    UnaryOp::Trunc => self.b.ins().trunc(a),
                    UnaryOp::Sqrt => self.b.ins().sqrt(a),
                    UnaryOp::Rsqrt => {
                        let root = self.b.ins().sqrt(a);
                        let one = self.constant(Constant::float(scalar, 1.0));
                        let one = if width == Width::Vector {
                            self.b.ins().splat(Self::vector_type(scalar), one)
                        } else {
                            one
                        };
                        self.b.ins().fdiv(one, root)
                    }
                    UnaryOp::DerivativeX | UnaryOp::DerivativeY => {
                        unreachable!("derivatives of kernels are made of shuffles")
                    }
                    _ => unreachable!("handled above"),
                }
            })
            .collect()
    }

    fn shift(&mut self, scalar: Scalar, op: BinaryOp, a: Value, amount: Value) -> Value {
        match op {
            BinaryOp::Shl => {
                let shifted = self.b.ins().ishl(a, amount);
                self.wrap(scalar, shifted)
            }
            _ if scalar.is_signed() => self.b.ins().sshr(a, amount),
            _ => self.b.ins().ushr(a, amount),
        }
    }

    fn binary(&mut self, width: Width, scalar: Scalar, op: BinaryOp, a: &[Value], b: &[Value]) -> Vec<Value> {
        let host = match (op, scalar) {
            (BinaryOp::Rem, Scalar::F64) => Some(Host::rem64 as *const ()),
            (BinaryOp::Rem, s) if s.is_float() => Some(Host::rem32 as *const ()),
            (BinaryOp::Pow, _) => Some(Host::pow as *const ()),
            (BinaryOp::Atan2, _) => Some(Host::atan2 as *const ()),
            _ => None,
        };
        if let Some(address) = host {
            return self.on_host(width, scalar, address as usize, &[a, b]);
        }
        let one_by_one = match op {
            BinaryOp::Div | BinaryOp::Rem => scalar.is_integer(),
            BinaryOp::Shl | BinaryOp::Shr => true,
            BinaryOp::Min | BinaryOp::Max => scalar.is_integer() && Self::is_wide(scalar),
            _ => false,
        };
        if one_by_one && width == Width::Vector {
            let operands: &[(Scalar, &[Value])] = &[(scalar, a), (scalar, b)];
            return self
                .lane_by_lane(scalar, operands, |this, v| this.binary_part(Width::Scalar, scalar, op, v[0], v[1]));
        }
        a.iter().zip(b).map(|(a, b)| self.binary_part(width, scalar, op, *a, *b)).collect()
    }

    /// One scalar or one vector of an operation.
    fn binary_part(&mut self, width: Width, scalar: Scalar, op: BinaryOp, a: Value, b: Value) -> Value {
        let float = scalar.is_float();
        let signed = scalar.is_signed();
        let result = match op {
            BinaryOp::Add if float => return self.b.ins().fadd(a, b),
            BinaryOp::Sub if float => return self.b.ins().fsub(a, b),
            BinaryOp::Mul if float => return self.b.ins().fmul(a, b),
            BinaryOp::Div if float => return self.b.ins().fdiv(a, b),
            BinaryOp::Min | BinaryOp::Max if float => {
                let order = if op == BinaryOp::Min { FloatCC::LessThan } else { FloatCC::GreaterThan };
                let mut first = self.b.ins().fcmp(order, a, b);
                let unordered = self.b.ins().fcmp(FloatCC::Unordered, b, b);
                first = self.b.ins().bor(first, unordered);
                if width == Width::Scalar {
                    return self.b.ins().select(first, a, b);
                }
                let mask = self.retype(first, Self::vector_type(scalar));
                return self.b.ins().bitselect(mask, a, b);
            }
            BinaryOp::Add => self.b.ins().iadd(a, b),
            BinaryOp::Sub => self.b.ins().isub(a, b),
            BinaryOp::Mul => self.b.ins().imul(a, b),
            BinaryOp::Div if signed => self.b.ins().sdiv(a, b),
            BinaryOp::Div => self.b.ins().udiv(a, b),
            BinaryOp::Rem if signed => self.b.ins().srem(a, b),
            BinaryOp::Rem => self.b.ins().urem(a, b),
            BinaryOp::Min if signed => self.b.ins().smin(a, b),
            BinaryOp::Min => self.b.ins().umin(a, b),
            BinaryOp::Max if signed => self.b.ins().smax(a, b),
            BinaryOp::Max => self.b.ins().umax(a, b),
            BinaryOp::And => self.b.ins().band(a, b),
            BinaryOp::Or => self.b.ins().bor(a, b),
            BinaryOp::Xor => self.b.ins().bxor(a, b),
            BinaryOp::Shl | BinaryOp::Shr => return self.shift(scalar, op, a, b),
            BinaryOp::MulHigh if width == Width::Scalar => {
                let wide = |this: &mut Self, v: Value| {
                    if signed { this.b.ins().sextend(types::I64, v) } else { this.b.ins().uextend(types::I64, v) }
                };
                let (a, b) = (wide(self, a), wide(self, b));
                let product = self.b.ins().imul(a, b);
                let high = self.b.ins().ushr_imm_s(product, 32);
                self.b.ins().ireduce(types::I32, high)
            }
            BinaryOp::MulHigh => {
                let mut halves = [a, b].map(|v| {
                    if signed {
                        [self.b.ins().swiden_low(v), self.b.ins().swiden_high(v)]
                    } else {
                        [self.b.ins().uwiden_low(v), self.b.ins().uwiden_high(v)]
                    }
                });
                for i in 0..2 {
                    halves[0][i] = self.b.ins().imul(halves[0][i], halves[1][i]);
                }
                let bytes = [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31];
                let high = self.shuffle_bytes(halves[0][0], halves[0][1], &bytes);
                self.retype(high, types::I32X4)
            }
            BinaryOp::Pow | BinaryOp::Atan2 => unreachable!("these are functions of the host"),
        };
        self.wrap(scalar, result)
    }

    const fn float_order(op: CompareOp) -> FloatCC {
        match op {
            CompareOp::Eq => FloatCC::Equal,
            CompareOp::Ne => FloatCC::NotEqual,
            CompareOp::Lt => FloatCC::LessThan,
            CompareOp::Le => FloatCC::LessThanOrEqual,
            CompareOp::Gt => FloatCC::GreaterThan,
            CompareOp::Ge => FloatCC::GreaterThanOrEqual,
        }
    }

    const fn integer_order(op: CompareOp, signed: bool) -> IntCC {
        match (op, signed) {
            (CompareOp::Eq, _) => IntCC::Equal,
            (CompareOp::Ne, _) => IntCC::NotEqual,
            (CompareOp::Lt, true) => IntCC::SignedLessThan,
            (CompareOp::Le, true) => IntCC::SignedLessThanOrEqual,
            (CompareOp::Gt, true) => IntCC::SignedGreaterThan,
            (CompareOp::Ge, true) => IntCC::SignedGreaterThanOrEqual,
            (CompareOp::Lt, false) => IntCC::UnsignedLessThan,
            (CompareOp::Le, false) => IntCC::UnsignedLessThanOrEqual,
            (CompareOp::Gt, false) => IntCC::UnsignedGreaterThan,
            (CompareOp::Ge, false) => IntCC::UnsignedGreaterThanOrEqual,
        }
    }

    fn compare_scalars(&mut self, scalar: Scalar, op: CompareOp, a: Value, b: Value) -> Value {
        if scalar.is_float() {
            self.b.ins().fcmp(Self::float_order(op), a, b)
        } else {
            self.b.ins().icmp(Self::integer_order(op, scalar.is_signed()), a, b)
        }
    }

    fn compare_vectors(&mut self, scalar: Scalar, op: CompareOp, a: &[Value], b: &[Value]) -> Vec<Value> {
        let masks: Vec<_> = a.iter().zip(b).map(|(a, b)| self.compare_part(scalar, op, *a, *b)).collect();
        if !Self::is_wide(scalar) {
            return masks;
        }
        self.narrow(&masks)
    }

    fn compare_part(&mut self, scalar: Scalar, op: CompareOp, a: Value, b: Value) -> Value {
        if scalar.is_float() {
            return self.b.ins().fcmp(Self::float_order(op), a, b);
        }
        if !matches!(scalar, Scalar::U64) || matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return self.b.ins().icmp(Self::integer_order(op, scalar.is_signed()), a, b);
        }
        // Processors compare 64-bit lanes as signed numbers.
        let sign = self.b.ins().iconst(types::I64, i64::MIN);
        let sign = self.b.ins().splat(types::I64X2, sign);
        let (a, b) = (self.b.ins().bxor(a, sign), self.b.ins().bxor(b, sign));
        self.b.ins().icmp(Self::integer_order(op, true), a, b)
    }

    /// The low halves of 64-bit lanes.
    fn narrow(&mut self, parts: &[Value]) -> Vec<Value> {
        let bytes = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27];
        let narrowed = parts.chunks(2).map(|pair| {
            let both = self.shuffle_bytes(pair[0], pair[1], &bytes);
            self.retype(both, types::I32X4)
        });
        narrowed.collect()
    }

    /// Whether a `U32` is known to be the same number as an `I32`.
    fn is_below_sign(&self, id: ValueID, depth: u32) -> bool {
        match self.definitions[id.0 as usize] {
            Some(Op::Constant(constant)) => constant.bits as u32 <= i32::MAX as u32,
            Some(Op::Cast(a)) => matches!(self.kernel.scalar(a), Scalar::Bool | Scalar::U8 | Scalar::U16),
            Some(Op::Binary(BinaryOp::And, a, b)) if depth > 0 => {
                self.is_below_sign(a, depth - 1) || self.is_below_sign(b, depth - 1)
            }
            Some(Op::Binary(BinaryOp::Or, a, b)) if depth > 0 => {
                self.is_below_sign(a, depth - 1) && self.is_below_sign(b, depth - 1)
            }
            Some(Op::Binary(BinaryOp::Shr, _, by)) => {
                matches!(self.definitions[by.0 as usize], Some(Op::Constant(by)) if !(by.bits as u32).is_multiple_of(32))
            }
            _ => false,
        }
    }

    /// Whether all bytes of a `U32` are known to be below 128.
    fn has_small_bytes(&self, id: ValueID, depth: u32) -> bool {
        match self.definitions[id.0 as usize] {
            Some(Op::Constant(constant)) => constant.bits as u32 & 0x8080_8080 == 0,
            Some(Op::Binary(BinaryOp::And, a, b)) if depth > 0 => {
                self.has_small_bytes(a, depth - 1) || self.has_small_bytes(b, depth - 1)
            }
            Some(Op::Binary(BinaryOp::Or, a, b)) if depth > 0 => {
                self.has_small_bytes(a, depth - 1) && self.has_small_bytes(b, depth - 1)
            }
            _ => false,
        }
    }

    /// `is_small` says that all bytes of `a` are below 128.
    fn dot4(&mut self, signed: bool, is_small: bool, a: Value, b: Value) -> Value {
        let [a, b] = [a, b].map(|v| self.retype(v, types::I8X16));
        if cfg!(target_arch = "x86_64") && signed && is_small {
            // Two products of these cannot saturate the sum of 16 bits.
            let pairs = self.b.ins().x86_pmaddubsw(b, a);
            let (low, high) = (self.b.ins().swiden_low(pairs), self.b.ins().swiden_high(pairs));
            return self.b.ins().iadd_pairwise(low, high);
        }
        let [a, b] = [a, b].map(|v| {
            if signed {
                [self.b.ins().swiden_low(v), self.b.ins().swiden_high(v)]
            } else {
                [self.b.ins().uwiden_low(v), self.b.ins().uwiden_high(v)]
            }
        });
        let sums = std::array::from_fn::<_, 2, _>(|i| {
            if cfg!(target_arch = "x86_64") {
                // What `pmaddwd` does. Bytes are positive in 16 bits, too.
                let [low, high] = [false, true].map(|is_high| {
                    let [a, b] = [a[i], b[i]]
                        .map(|v| if is_high { self.b.ins().swiden_high(v) } else { self.b.ins().swiden_low(v) });
                    self.b.ins().imul(a, b)
                });
                return self.b.ins().iadd_pairwise(low, high);
            }
            let products = self.b.ins().imul(a[i], b[i]);
            let (low, high) = if signed {
                (self.b.ins().swiden_low(products), self.b.ins().swiden_high(products))
            } else {
                (self.b.ins().uwiden_low(products), self.b.ins().uwiden_high(products))
            };
            self.b.ins().iadd_pairwise(low, high)
        });
        self.b.ins().iadd_pairwise(sums[0], sums[1])
    }

    // Conversions.

    /// Halves, as bits in 32-bit lanes, to `f32`.
    fn halves_to_floats(&mut self, bits: Value) -> Value {
        let number = |this: &mut Self, bits: u32| {
            let scalar = this.b.ins().iconst(types::I32, bits as i64);
            this.b.ins().splat(types::I32X4, scalar)
        };
        let magnitude_mask = number(self, 0x7fff);
        let magnitude = self.b.ins().band(bits, magnitude_mask);
        let sign = self.b.ins().bxor(bits, magnitude);
        let sign = self.b.ins().ishl_imm_s(sign, 16);
        // The exponent is 112 too small, also for subnormal halves.
        let shifted = self.b.ins().ishl_imm_s(magnitude, 13);
        let shifted = self.retype(shifted, types::F32X4);
        let factor = number(self, 0x7780_0000);
        let factor = self.retype(factor, types::F32X4);
        let scaled = self.b.ins().fmul(shifted, factor);
        let scaled = self.retype(scaled, types::I32X4);
        let largest = number(self, 0x7bff);
        let special = self.b.ins().icmp(IntCC::SignedGreaterThan, magnitude, largest);
        let exponent = number(self, 0x7f80_0000);
        let exponent = self.b.ins().band(special, exponent);
        let result = self.b.ins().bor(scaled, exponent);
        let result = self.b.ins().bor(result, sign);
        self.retype(result, types::F32X4)
    }

    /// `f32` to the bits of the nearest half, ties to even.
    fn halves_from_floats(&mut self, value: Value) -> Value {
        let number = |this: &mut Self, bits: u32| {
            let scalar = this.b.ins().iconst(types::I32, bits as i64);
            this.b.ins().splat(types::I32X4, scalar)
        };
        let bits = self.retype(value, types::I32X4);
        let sign_mask = number(self, 0x8000_0000);
        let sign = self.b.ins().band(bits, sign_mask);
        let magnitude = self.b.ins().bxor(bits, sign);
        // Subnormal: adding 0.5 leaves the wanted bits at the end of the sum.
        let half = number(self, 0x3f00_0000);
        let half_float = self.retype(half, types::F32X4);
        let magnitude_float = self.retype(magnitude, types::F32X4);
        let sum = self.b.ins().fadd(magnitude_float, half_float);
        let sum = self.retype(sum, types::I32X4);
        let subnormal = self.b.ins().isub(sum, half);
        // Normal: the exponent gets smaller by 112, and the rest is rounded.
        let odd = self.b.ins().ushr_imm_s(magnitude, 13);
        let one = number(self, 1);
        let odd = self.b.ins().band(odd, one);
        let adjustment = number(self, 0xc800_0fff);
        let normal = self.b.ins().iadd(magnitude, adjustment);
        let normal = self.b.ins().iadd(normal, odd);
        let normal = self.b.ins().ushr_imm_s(normal, 13);
        let first_normal = number(self, 113 << 23);
        let is_subnormal = self.b.ins().icmp(IntCC::SignedLessThan, magnitude, first_normal);
        let finite = self.b.ins().bitselect(is_subnormal, subnormal, normal);
        let too_large = number(self, 0x4780_0000);
        let is_finite = self.b.ins().icmp(IntCC::SignedLessThan, magnitude, too_large);
        let infinity = number(self, 0x7f80_0000);
        let is_nan = self.b.ins().icmp(IntCC::SignedGreaterThan, magnitude, infinity);
        // The upper bits of a NaN are kept. If they are zero it needs another.
        let half_infinity = number(self, 0x7c00);
        let payload = self.b.ins().ushr_imm_s(magnitude, 13);
        let mantissa = number(self, 0x03ff);
        let payload = self.b.ins().band(payload, mantissa);
        let (quiet, zero) = (number(self, 0x0200), number(self, 0));
        let is_empty = self.b.ins().icmp(IntCC::Equal, payload, zero);
        let payload = self.b.ins().bitselect(is_empty, quiet, payload);
        let nan = self.b.ins().bor(half_infinity, payload);
        let special = self.b.ins().bitselect(is_nan, nan, half_infinity);
        let result = self.b.ins().bitselect(is_finite, finite, special);
        let sign = self.b.ins().ushr_imm_s(sign, 16);
        self.b.ins().bor(result, sign)
    }

    fn scalar_from_half(&mut self, bits: Value) -> Value {
        let vector = self.b.ins().scalar_to_vector(types::I32X4, bits);
        let vector = self.halves_to_floats(vector);
        self.b.ins().extractlane(vector, 0)
    }

    fn half_from_scalar(&mut self, value: Value) -> Value {
        let vector = self.b.ins().scalar_to_vector(types::F32X4, value);
        let vector = self.halves_from_floats(vector);
        self.b.ins().extractlane(vector, 0)
    }

    fn half_bits(&mut self, width: Width, value: Value) -> Value {
        if width == Width::Vector { self.halves_from_floats(value) } else { self.half_from_scalar(value) }
    }

    fn half_value(&mut self, width: Width, bits: Value) -> Value {
        if width == Width::Vector { self.halves_to_floats(bits) } else { self.scalar_from_half(bits) }
    }

    fn round_half(&mut self, width: Width, value: Value) -> Value {
        let bits = self.half_bits(width, value);
        self.half_value(width, bits)
    }

    /// Whether a half is known to have no more digits than its type.
    fn is_rounded(&self, id: ValueID) -> bool {
        let definition = self.definitions[id.0 as usize];
        let is_exact = |op: &Op| {
            // (Private variables and arrays hold what was computed.)
            matches!(op, Op::Constant(_) | Op::Argument(_) | Op::Load(_) | Op::LoadShared { .. })
                || matches!(op, Op::Cast(_) | Op::Bitcast(_))
        };
        definition.as_ref().is_some_and(is_exact)
    }

    fn reinterpret(&mut self, width: Width, from: Scalar, to: Scalar, value: Value) -> Value {
        match (from, to) {
            (Scalar::F16, _) => {
                let bits = self.half_bits(width, value);
                self.wrap(to, bits)
            }
            (_, Scalar::F16) => {
                let bits = self.wrap(Scalar::U16, value);
                self.half_value(width, bits)
            }
            _ => {
                let ty = if width == Width::Vector { Self::vector_type(to) } else { Self::scalar_type(to) };
                let value = self.retype(value, ty);
                self.wrap(to, value)
            }
        }
    }

    fn cast(&mut self, width: Width, from: Scalar, to: Scalar, a: &[Value]) -> Vec<Value> {
        // Halves are computed with as `f32`.
        if to == Scalar::F16 {
            let single = self.cast(width, from, Scalar::F32, a);
            return single.into_iter().map(|value| self.round_half(width, value)).collect();
        }
        let from = if from == Scalar::F16 { Scalar::F32 } else { from };
        if from == to {
            return a.to_vec();
        }
        if width == Width::Scalar {
            return vec![self.cast_scalar(from, to, a[0])];
        }
        if from == Scalar::Bool {
            let one = self.b.ins().iconst(types::I32, 1);
            let one = self.b.ins().splat(types::I32X4, one);
            let numbers: Vec<_> = a.iter().map(|a| self.b.ins().band(*a, one)).collect();
            return self.cast(width, Scalar::U32, to, &numbers);
        }
        match (Self::is_wide(from), Self::is_wide(to)) {
            (false, false) => a.iter().map(|a| self.cast_part(from, to, *a)).collect(),
            (false, true) if from.is_integer() && to.is_integer() => a
                .iter()
                .flat_map(|a| {
                    if from.is_signed() {
                        [self.b.ins().swiden_low(*a), self.b.ins().swiden_high(*a)]
                    } else {
                        [self.b.ins().uwiden_low(*a), self.b.ins().uwiden_high(*a)]
                    }
                })
                .collect(),
            (true, false) if from.is_integer() && to.is_integer() => {
                let narrowed = self.narrow(a);
                narrowed.into_iter().map(|part| self.wrap(to, part)).collect()
            }
            (true, true) if from.is_integer() && to.is_integer() => a.to_vec(),
            _ => self.lane_by_lane(to, &[(from, a)], |this, a| this.cast_scalar(from, to, a[0])),
        }
    }

    /// Between types of up to 32 bits.
    fn cast_part(&mut self, from: Scalar, to: Scalar, a: Value) -> Value {
        match (from.is_float(), to.is_float()) {
            (true, false) if !to.is_signed() && to.size() == 4 => self.b.ins().fcvt_to_uint_sat(types::I32X4, a),
            (true, false) => {
                let value = self.b.ins().fcvt_to_sint_sat(types::I32X4, a);
                self.saturate(Width::Vector, to, value)
            }
            (false, true) if from.is_signed() => self.b.ins().fcvt_from_sint(types::F32X4, a),
            (false, true) => self.b.ins().fcvt_from_uint(types::F32X4, a),
            _ => self.wrap(to, a),
        }
    }

    /// Brings a 32-bit number to the nearest one of a smaller type.
    fn saturate(&mut self, width: Width, to: Scalar, value: Value) -> Value {
        if to.size() >= 4 {
            return value;
        }
        let (low, high) = if to.is_signed() {
            (-(1i64 << (to.bits() - 1)), (1i64 << (to.bits() - 1)) - 1)
        } else {
            (0, (1i64 << to.bits()) - 1)
        };
        let [low, high] = [low, high].map(|limit| {
            let limit = self.b.ins().iconst(types::I32, limit as u32 as i64);
            if width == Width::Vector { self.b.ins().splat(types::I32X4, limit) } else { limit }
        });
        let value = self.b.ins().smax(value, low);
        self.b.ins().smin(value, high)
    }

    fn cast_scalar(&mut self, from: Scalar, to: Scalar, a: Value) -> Value {
        let ty = Self::scalar_type(to);
        if from == Scalar::Bool {
            let number = self.b.ins().uextend(types::I32, a);
            return if to == Scalar::U32 { number } else { self.cast_scalar(Scalar::U32, to, number) };
        }
        match (from.is_float(), to.is_float()) {
            (true, true) if to == Scalar::F64 => self.b.ins().fpromote(ty, a),
            (true, true) => self.b.ins().fdemote(ty, a),
            (true, false) if to.is_signed() || to.size() < 4 => {
                let value = self.b.ins().fcvt_to_sint_sat(ty, a);
                self.saturate(Width::Scalar, to, value)
            }
            (true, false) => self.b.ins().fcvt_to_uint_sat(ty, a),
            (false, true) if from.is_signed() => self.b.ins().fcvt_from_sint(ty, a),
            (false, true) => self.b.ins().fcvt_from_uint(ty, a),
            (false, false) => match (Self::is_wide(from), Self::is_wide(to)) {
                (false, true) if from.is_signed() => self.b.ins().sextend(types::I64, a),
                (false, true) => self.b.ins().uextend(types::I64, a),
                (true, false) => {
                    let low = self.b.ins().ireduce(types::I32, a);
                    self.wrap(to, low)
                }
                (true, true) => a,
                (false, false) => self.wrap(to, a),
            },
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
    /// Each for itself.
    Lanes,
}
