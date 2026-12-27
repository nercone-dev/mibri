//! Kernels as Rust, for the compiler that builds a program.
//!
//! A subgroup is one call of a function. Every value that differs between its
//! lanes becomes a row of [`Lanes`](super::lanes::Lanes), and every value that
//! does not stays a scalar. Conditions that differ between lanes turn into
//! masks. A barrier ends the function, which the caller enters again at that
//! point once every subgroup of the workgroup has come so far: whatever has a
//! barrier inside is written as a machine that goes from one part to the next,
//! and everything else with the `if`s and `loop`s of Rust.

use super::analysis::{Analysis, Shape};
use super::tile::ProcessorTile;
use crate::ir::*;
use std::collections::HashSet;
use std::fmt::Write;

/// A function that runs a kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RustSource {
    /// The function, which needs all of [`lanes`](super::lanes) in scope.
    pub text: String,
    /// Bytes of context that it needs for each subgroup.
    pub context_size: u32,
}

/// The type of a variable of the function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    scalar: Scalar,
    is_row: bool,
}

/// Expressions for a value. They are names or constants, so that they can be
/// used more than once.
#[derive(Clone, Debug)]
enum Data {
    Uniform(String),
    /// The value of the first lane and the difference between lanes.
    Linear(String, u32),
    Varying(String),
}

/// Something that changes.
#[derive(Clone, Debug)]
struct Variable {
    name: String,
    held: Held,
}

enum LocalSlot {
    Variable(Variable),
    /// The offset in the context. Each element is a row.
    Array(u32),
}

/// A place to go to.
#[derive(Clone, Copy, Debug)]
enum Label {
    /// Behind a block or loop with this number.
    Behind(u32),
    /// A part of the machine.
    Part(u32),
    /// The end of the kernel.
    End,
}

/// A loop around the statement being written.
#[derive(Clone)]
struct Loop {
    next: Label,
    exit: Label,
    /// For loops that lanes leave at different times: the lanes that are still
    /// in the loop, and those that are still in this round.
    masks: Option<[Variable; 2]>,
}

/// What is written after a statement.
#[derive(Clone, Copy, PartialEq)]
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
    Same(String, Option<String>),
    /// At neighbouring addresses, from this one on.
    Row(String, Option<String>),
    /// Each for itself.
    Lanes,
}

/// Finds the values that say where memory is reached. What another thread
/// may write must not change between a comparison and its use there.
struct Indices {
    values: HashSet<ValueID>,
    locals: HashSet<LocalID>,
    shared: HashSet<SharedID>,
}

impl Indices {
    fn of(kernel: &Kernel) -> HashSet<ValueID> {
        let mut indices = Self { values: HashSet::new(), locals: HashSet::new(), shared: HashSet::new() };
        loop {
            let known = (indices.values.len(), indices.locals.len(), indices.shared.len());
            indices.block(&kernel.body);
            if known == (indices.values.len(), indices.locals.len(), indices.shared.len()) {
                return indices.values;
            }
        }
    }

    fn address(&mut self, address: &Address) {
        let mut address = *address;
        address.operands(&mut |value| {
            self.values.insert(*value);
        });
    }

    fn place(&mut self, place: &MemoryPlace) {
        match place {
            MemoryPlace::Buffer(address) => self.address(address),
            MemoryPlace::Shared { index, .. } => {
                self.values.insert(*index);
            }
        }
    }

    /// Goes from the last use to the first computation.
    fn block(&mut self, block: &Block) {
        for statement in block.iter().rev() {
            statement.blocks().into_iter().rev().flatten().for_each(|block| self.block(block));
            match statement {
                Statement::Let(id, op) => self.operation(*id, *op),
                Statement::Store { address, .. } => self.address(address),
                Statement::StoreLocal { id, index, value } => {
                    self.values.extend(index);
                    if self.locals.contains(id) {
                        self.values.insert(*value);
                    }
                }
                Statement::StoreShared { id, index, value } => {
                    self.values.insert(*index);
                    if self.shared.contains(id) {
                        self.values.insert(*value);
                    }
                }
                // (The index starts there.)
                Statement::For { index, start, end, .. } => {
                    if self.values.contains(index) {
                        self.values.extend([*start, *end]);
                    }
                }
                Statement::TileLoad { place, stride, .. } | Statement::TileStore { place, stride, .. } => {
                    self.place(place);
                    self.values.insert(*stride);
                }
                _ => {}
            }
        }
    }

    fn operation(&mut self, id: ValueID, mut op: Op) {
        match op {
            Op::Load(address) => return self.address(&address),
            Op::LoadLocal { id: local, index } => {
                self.values.extend(index);
                if self.values.contains(&id) {
                    self.locals.insert(local);
                }
                return;
            }
            Op::LoadShared { id: shared, index } => {
                self.values.insert(index);
                if self.values.contains(&id) {
                    self.shared.insert(shared);
                }
                return;
            }
            Op::Atomic { place, .. } | Op::CompareExchange { place, .. } => return self.place(&place),
            _ => {}
        }
        if self.values.contains(&id) {
            op.operands(&mut |value| {
                self.values.insert(*value);
            });
        }
    }
}

/// Writes one kernel as a function.
pub struct RustWriter<'a> {
    kernel: &'a Kernel,
    analysis: Analysis<'a>,
    lanes: u32,
    definitions: Vec<Option<Op>>,
    used: HashSet<ValueID>,
    indices: HashSet<ValueID>,
    values: Vec<Option<Data>>,
    locals: Vec<LocalSlot>,
    /// Offsets in the shared memory.
    shared: Vec<u32>,
    /// Offsets in the context.
    tiles: Vec<u32>,
    loops: Vec<Loop>,
    /// The ends of the blocks around the current statement.
    ends: Vec<Label>,
    /// Lanes that have not returned, if they return at different times.
    alive: Option<Variable>,
    /// Lanes the current statement is for; `None` for all.
    active: Option<Variable>,
    /// Whether the current statement is one of the machine and not inside of
    /// something that has no barrier.
    is_machine: bool,
    /// What the machine has to keep at a barrier, of what the current statement
    /// can see.
    scope: Vec<Variable>,
    /// Offsets in the context of what was kept.
    kept: Vec<(String, u32)>,
    context_size: u32,
    /// Variables of the function, which all parts of the machine can see.
    declarations: String,
    code: String,
    parts: Vec<String>,
    /// The part that is being written.
    part: usize,
    names: u32,
    /// Blocks and loops that something jumps behind.
    targets: HashSet<u32>,
    depth: usize,
}

impl<'a> RustWriter<'a> {
    /// Bytes at the start of the context that stray writes go to.
    const SINK: u32 = 64;

    /// Writes a compute kernel for subgroups of `lanes`, a power of two from 4
    /// to 32, as a function called `name`. The processor has the `features`
    /// when it is called.
    pub fn write(kernel: &'a Kernel, lanes: u32, name: &str, features: &str) -> Result<RustSource, String> {
        let is_foreign =
            |s: &Statement| matches!(s, Statement::Texture(..) | Statement::StoreTexture { .. } | Statement::Discard);
        if kernel.contains(&is_foreign) {
            return Err("textures are memory for processors, and shaders are parts of kernels".to_owned());
        }
        let mut shared = Vec::new();
        let mut size = 0;
        for array in &kernel.shared {
            shared.push(size);
            size += (array.length * array.scalar.size()).next_multiple_of(16);
        }
        let analysis = Analysis::new(kernel, lanes);
        let has_barriers = kernel.contains(&|s| matches!(s, Statement::Barrier));
        let mut writer = Self {
            kernel,
            lanes,
            definitions: vec![None; kernel.values.len()],
            used: HashSet::new(),
            indices: Indices::of(kernel),
            values: vec![None; kernel.values.len()],
            locals: Vec::new(),
            shared,
            tiles: Vec::new(),
            loops: Vec::new(),
            ends: vec![Label::End],
            alive: None,
            active: None,
            is_machine: has_barriers,
            scope: Vec::new(),
            kept: Vec::new(),
            context_size: Self::SINK,
            declarations: String::new(),
            code: String::new(),
            parts: vec![String::new()],
            part: 0,
            names: 0,
            targets: HashSet::new(),
            depth: 1,
            analysis,
        };
        writer.collect(&kernel.body);
        writer.declare();
        if writer.block(&kernel.body) {
            writer.line("return 0;");
        }
        Ok(RustSource { text: writer.function(name, features), context_size: writer.context_size })
    }

    fn function(&mut self, name: &str, features: &str) -> String {
        let mut text = String::new();
        if !features.is_empty() {
            let _ = writeln!(text, "#[target_feature(enable = {features:?})]");
        }
        let _ = writeln!(text, "pub unsafe fn {name}(frame: &Frame, state: u32) -> u32 {{");
        let _ = writeln!(text, "    type V = {};", if features.is_empty() { "Usual" } else { "AVX2" });
        text += "    let arguments = frame.arguments.expose_provenance() as u64;\n";
        text += "    let shared = frame.shared.expose_provenance() as u64;\n";
        text += "    let context = frame.context.expose_provenance() as u64;\n";
        let _ = writeln!(text, "    let first = frame.subgroup * {};", self.lanes);
        for (index, parameter) in self.kernel.parameters.iter().enumerate() {
            if let Parameter::Buffer { offset, .. } = parameter {
                let _ = writeln!(text, "    let p{index} = Memory::read::<u64>(arguments + {offset});");
            }
        }
        // (Also if no barrier can be reached: then there is one part.)
        if self.declarations.is_empty() {
            text += &self.code;
        } else {
            self.parts[self.part] = std::mem::take(&mut self.code);
            text += &self.declarations;
            text += "    let mut part = state;\n    'machine: loop {\n        match part {\n";
            for (index, part) in self.parts.iter().enumerate() {
                let _ = writeln!(text, "            {index} => {{\n{part}            }}");
            }
            text += "            _ => return 0,\n        }\n    }\n";
        }
        text += "}\n";
        text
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

    // Text.

    fn line(&mut self, text: impl AsRef<str>) {
        let depth = if self.is_machine { 4 } else { self.depth };
        let _ = writeln!(self.code, "{:1$}{2}", "", depth * 4, text.as_ref());
    }

    fn name(&mut self, start: &str) -> String {
        self.names += 1;
        format!("{start}{}", self.names)
    }

    /// The type of one lane. `F16` is held as `f32`, and a `bool` as a mask
    /// where lanes differ.
    const fn lane_type(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool => "u32",
            Scalar::I8 => "i8",
            Scalar::U8 => "u8",
            Scalar::I16 => "i16",
            Scalar::U16 => "u16",
            Scalar::I32 => "i32",
            Scalar::U32 => "u32",
            Scalar::I64 => "i64",
            Scalar::U64 => "u64",
            Scalar::F16 | Scalar::F32 => "f32",
            Scalar::F64 => "f64",
        }
    }

    const fn lane_size(scalar: Scalar) -> u32 {
        match scalar {
            Scalar::Bool | Scalar::F16 => 4,
            other => other.size(),
        }
    }

    /// The type of the elements of a row in memory: halves come as their bits.
    const fn row_element(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::F16 => "u16",
            other => Self::element(other),
        }
    }

    /// The type of an element in memory.
    const fn element(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool => "Flag",
            Scalar::F16 => "Half",
            other => Self::lane_type(other),
        }
    }

    fn row_type(&self, scalar: Scalar) -> String {
        format!("Lanes<{}, {}>", Self::lane_type(scalar), self.lanes)
    }

    fn type_name(&self, held: Held) -> String {
        match held {
            Held { scalar, is_row: true } => self.row_type(scalar),
            Held { scalar: Scalar::Bool, .. } => "bool".to_owned(),
            Held { scalar, .. } => Self::lane_type(scalar).to_owned(),
        }
    }

    /// Something that can change, and that the machine keeps at barriers.
    fn variable(&mut self, held: Held, value: &str) -> Variable {
        let name = self.name("x");
        self.declare_variable(&name, held, value);
        let variable = Variable { name, held };
        self.scope.push(variable.clone());
        variable
    }

    fn declare_variable(&mut self, name: &str, held: Held, value: &str) {
        let ty = self.type_name(held);
        if self.is_machine {
            let _ = writeln!(self.declarations, "    let mut {name} = <{ty}>::default();");
            self.line(format!("{name} = {value};"));
        } else {
            self.line(format!("let mut {name}: {ty} = {value};"));
        }
    }

    fn mask(&mut self, value: &str) -> Variable {
        self.variable(Held { scalar: Scalar::Bool, is_row: true }, value)
    }

    fn assign(&mut self, variable: &Variable, value: &str) {
        self.line(format!("{} = {value};", variable.name));
    }

    /// A name for an expression.
    fn bind(&mut self, value: &str) -> String {
        let name = self.name("t");
        self.line(format!("let {name} = {value};"));
        name
    }

    // Places in the code.

    fn new_part(&mut self) -> Label {
        self.parts.push(String::new());
        Label::Part(self.parts.len() as u32 - 1)
    }

    fn new_target(&mut self) -> Label {
        self.names += 1;
        Label::Behind(self.names)
    }

    /// Goes on writing at a part of the machine.
    fn place(&mut self, label: Label) {
        let Label::Part(part) = label else { return };
        self.parts[self.part] = std::mem::take(&mut self.code);
        self.part = part as usize;
    }

    fn jump_text(&mut self, label: Label) -> String {
        match label {
            Label::Behind(number) => {
                self.targets.insert(number);
                format!("break 'b{number};")
            }
            Label::Part(part) => format!("{{ part = {part}; continue 'machine; }}"),
            Label::End => "return 0;".to_owned(),
        }
    }

    fn jump(&mut self, label: Label) {
        let jump = self.jump_text(label);
        self.line(jump);
    }

    fn jump_if(&mut self, condition: &str, label: Label) {
        let jump = self.jump_text(label);
        self.line(format!("if {condition} {{ {jump} }}"));
    }

    /// Writes something inside of braces that `label` stands behind.
    fn braces(&mut self, start: &str, label: Label, keyword: &str, body: impl FnOnce(&mut Self)) {
        let before = std::mem::take(&mut self.code);
        self.depth += 1;
        body(self);
        self.depth -= 1;
        let inside = std::mem::replace(&mut self.code, before);
        let name = match label {
            Label::Behind(number) if self.targets.contains(&number) => format!("'b{number}: "),
            _ => String::new(),
        };
        self.line(format!("{start}{name}{keyword}{{"));
        self.code += &inside;
        self.line("}");
    }

    // Variables and masks.

    fn declare(&mut self) {
        for (index, local) in (0..).zip(&self.kernel.locals) {
            let slot = match local.length {
                Some(length) => {
                    let offset = self.context_size.next_multiple_of(64);
                    self.context_size = offset + length * self.lanes * Self::lane_size(local.scalar);
                    LocalSlot::Array(offset)
                }
                None => {
                    let held = Held { scalar: local.scalar, is_row: self.analysis.is_local_varying(LocalID(index)) };
                    let zero = format!("<{}>::default()", self.type_name(held));
                    LocalSlot::Variable(self.variable(held, &zero))
                }
            };
            self.locals.push(slot);
        }
        for tile in &self.kernel.tiles {
            let offset = self.context_size.next_multiple_of(64);
            self.context_size = offset + ProcessorTile::size(tile);
            self.tiles.push(offset);
        }
        // The last subgroup of a workgroup may be incomplete.
        let invocations = self.kernel.workgroup.iter().product::<u32>();
        if !invocations.is_multiple_of(self.lanes) {
            let value = format!(
                "<u32 as NumberRows<V>>::lt_row(Lanes::count(first, 1), {})",
                self.splat(Scalar::U32, &format!("{invocations}u32"))
            );
            self.active = Some(self.mask(&value));
        }
        if self.analysis.returns_diverge() {
            let mask = self.active_mask();
            self.alive = Some(self.mask(&mask));
        }
    }

    /// The active lanes as an expression.
    fn active_mask(&self) -> String {
        match &self.active {
            Some(active) => active.name.clone(),
            None => format!("Mask::<{}>::splat(!0)", self.lanes),
        }
    }

    /// The active ones among some lanes.
    fn active_of(&self, mask: &str) -> String {
        match &self.active {
            Some(active) => format!("V::and({}, {mask})", active.name),
            None => mask.to_owned(),
        }
    }

    fn splat(&self, scalar: Scalar, value: &str) -> String {
        if scalar == Scalar::Bool {
            format!("Mask::<{}>::all_or_none({value})", self.lanes)
        } else {
            format!("<{}>::splat({value})", self.row_type(scalar))
        }
    }

    // Values.

    fn constant(constant: Constant) -> String {
        match constant.scalar {
            Scalar::Bool => (constant.bits != 0).to_string(),
            Scalar::F16 => format!("f32::from_bits({:#x})", constant.as_f64().map_or(0, |v| (v as f32).to_bits())),
            Scalar::F32 => format!("f32::from_bits({:#x})", constant.bits as u32),
            Scalar::F64 => format!("f64::from_bits({:#x})", constant.bits),
            scalar => format!("({}{})", constant.as_integer().unwrap_or(0), Self::lane_type(scalar)),
        }
    }

    fn data(&self, id: ValueID) -> Data {
        if let Some(constant) = self.analysis.constant(id) {
            return Data::Uniform(Self::constant(constant));
        }
        match &self.values[id.0 as usize] {
            Some(data) => data.clone(),
            None => unreachable!("the validator checked that values are computed before they are used"),
        }
    }

    fn uniform(&self, id: ValueID) -> Option<String> {
        match self.data(id) {
            Data::Uniform(value) => Some(value),
            _ => None,
        }
    }

    /// The value of the first lane, which stands for all of them in uniform
    /// and linear operations.
    fn leading(&self, id: ValueID) -> String {
        match self.data(id) {
            Data::Uniform(value) | Data::Linear(value, _) => value,
            Data::Varying(_) => unreachable!("the value varies between lanes"),
        }
    }

    fn row(&self, id: ValueID) -> String {
        let scalar = self.kernel.scalar(id);
        match self.data(id) {
            Data::Uniform(value) => self.splat(scalar, &value),
            Data::Linear(first, step) if scalar == Scalar::I32 => {
                format!("Mask::<{}>::count({first} as u32, {step}).map(|lane| lane as i32)", self.lanes)
            }
            Data::Linear(first, step) => format!("Mask::<{}>::count({first}, {step})", self.lanes),
            Data::Varying(row) => row,
        }
    }

    fn first_lane(&self, id: ValueID) -> String {
        match self.data(id) {
            Data::Uniform(value) | Data::Linear(value, _) => value,
            Data::Varying(row) if self.kernel.scalar(id) == Scalar::Bool => format!("({row}.lane(0) != 0)"),
            Data::Varying(row) => format!("{row}.lane(0)"),
        }
    }

    /// Computes a value once and gives it its name.
    fn define(&mut self, id: ValueID, data: Data) {
        let scalar = self.kernel.scalar(id);
        let (value, is_row) = match &data {
            Data::Uniform(value) | Data::Linear(value, _) => (value, false),
            Data::Varying(value) => (value, true),
        };
        let held = Held { scalar, is_row };
        let name = format!("v{}", id.0);
        if self.is_machine {
            self.declare_variable(&name, held, value);
            if self.analysis.is_kept(id) {
                self.scope.push(Variable { name: name.clone(), held });
            }
        } else {
            let ty = self.type_name(held);
            self.line(format!("let {name}: {ty} = {value};"));
        }
        self.values[id.0 as usize] = Some(match data {
            Data::Uniform(_) => Data::Uniform(name),
            Data::Linear(_, step) => Data::Linear(name, step),
            Data::Varying(_) => Data::Varying(name),
        });
    }

    // Statements.

    /// Writes a block, and tells whether its end is reached.
    fn block(&mut self, block: &Block) -> bool {
        let scope = self.scope.len();
        let next = self.statements(block);
        self.scope.truncate(scope);
        next != Next::Elsewhere
    }

    fn statements(&mut self, block: &Block) -> Next {
        for statement in block {
            let is_machine = self.is_machine;
            let has_blocks = statement.blocks().into_iter().flatten().next().is_some();
            // What has no barrier inside is a part of the current part.
            if has_blocks && !statement.contains(&|s| matches!(s, Statement::Barrier)) {
                self.is_machine = false;
                self.depth = if is_machine { 4 } else { self.depth };
            }
            let mut next = self.statement(statement);
            self.is_machine = is_machine;
            if has_blocks {
                next = self.after(statement, next);
            }
            if next != Next::Statement {
                return next;
            }
        }
        Next::Statement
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
                return if self.branch(*condition, then, otherwise) { Next::Statement } else { Next::Elsewhere };
            }
            Statement::For { index, start, end, body } => {
                self.count(statement, *index, *start, *end, body);
            }
            Statement::While { head, condition, body } => {
                self.repeat(statement, head, *condition, body);
            }
            Statement::Break | Statement::Continue => return self.leave_loop(matches!(statement, Statement::Break)),
            Statement::Return => return self.leave_function(),
            Statement::Barrier => self.barrier(),
            Statement::Texture(..) | Statement::StoreTexture { .. } | Statement::Discard => {
                unreachable!("kernels with these are refused")
            }
            Statement::TileZero(tile) => {
                let (kind, place) = (self.tile_text(*tile), self.tile(*tile));
                self.line(format!("Tiles::clear({kind}, {place});"));
            }
            Statement::TileLoad { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, true);
            }
            Statement::TileStore { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, false);
            }
            Statement::TileMultiply { accumulator, a, b } => {
                let [sum, a, b] = [accumulator, a, b].map(|tile| self.tile(*tile));
                let shape = Self::shape_text(&self.kernel.tiles[accumulator.0 as usize].shape);
                self.line(format!("Tiles::multiply({shape}, {sum}, {a}, {b});"));
            }
        }
        Next::Statement
    }

    fn shape_text(shape: &TileShape) -> String {
        let TileShape { rows, inner, columns, a, b, accumulator } = shape;
        format!(
            "TileShape {{ rows: {rows}, inner: {inner}, columns: {columns}, a: Scalar::{a:?}, b: Scalar::{b:?}, \
             accumulator: Scalar::{accumulator:?} }}"
        )
    }

    fn tile_text(&self, id: TileID) -> String {
        let Tile { shape, role } = &self.kernel.tiles[id.0 as usize];
        format!("Tile {{ shape: {}, role: TileUse::{role:?} }}", Self::shape_text(shape))
    }

    fn tile(&self, id: TileID) -> String {
        format!("context + {}", self.tiles[id.0 as usize])
    }

    /// Loads or stores a tile, with what the first lane says: all have to say the
    /// same.
    fn move_tile(&mut self, id: TileID, place: &MemoryPlace, stride: ValueID, transposed: bool, is_load: bool) {
        let memory = match place {
            MemoryPlace::Buffer(address) => {
                let root = match address.root {
                    Root::Pointer(pointer) => self.first_lane(pointer),
                    Root::Parameter(index) => format!("p{index}"),
                };
                let base = address.base.map(|base| self.first_lane(base));
                let start = Self::displaced(address, &root, base.as_deref());
                format!("Memory::place({start}, {}, {})", self.first_lane(address.index), address.stride)
            }
            MemoryPlace::Shared { id, index } => {
                let (scalar, base) = self.shared_array(*id);
                format!("Memory::place({base}, {}, {})", self.first_lane(*index), scalar.size())
            }
        };
        let (kind, tile, stride) = (self.tile_text(id), self.tile(id), self.first_lane(stride));
        self.line(format!("Tiles::transfer({kind}, {tile}, {memory}, {stride}, {transposed}, {is_load});"));
    }

    // Lanes that go different ways.

    fn leave_loop(&mut self, is_break: bool) -> Next {
        let Some(Loop { next, exit, masks }) = self.loops.last().cloned() else { return Next::Statement };
        let Some([running, round]) = masks else {
            self.jump(if is_break { exit } else { next });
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
            self.jump(Label::End);
            return Next::Elsewhere;
        };
        self.retire(&alive);
        let masks: Vec<_> = self.loops.iter().filter_map(|l| l.masks.clone()).flatten().collect();
        masks.iter().for_each(|mask| self.retire(mask));
        Next::End
    }

    /// Takes the active lanes out of a mask.
    fn retire(&mut self, mask: &Variable) {
        let rest = format!("V::without({}, {})", mask.name, self.active_mask());
        self.assign(mask, &rest);
    }

    /// Finds out which lanes are still there after a statement that some may
    /// have left the block in.
    fn after(&mut self, statement: &Statement, next: Next) -> Next {
        if next == Next::Elsewhere {
            return next;
        }
        let staying = match self.loops.last() {
            Some(innermost) => innermost.masks.as_ref().map(|[_, round]| round.clone()),
            None => self.alive.clone(),
        };
        let Some(staying) = staying.filter(|_| Analysis::leaves(statement, false)) else { return Next::Statement };
        let mask = self.active_of(&staying.name);
        let mask = self.mask(&mask);
        let end = self.ends.last().copied().unwrap_or(Label::End);
        self.jump_if(&format!("!V::any({})", mask.name), end);
        self.active = Some(mask);
        Next::Statement
    }

    /// Writes a block for the lanes in `active`. What leaves it goes to `end`,
    /// which comes right after it, or where the machine goes on.
    fn nested(&mut self, block: &Block, active: Option<Variable>, end: Label) -> bool {
        let before = std::mem::replace(&mut self.active, active);
        self.ends.push(end);
        let reached = self.block(block);
        if reached && let Label::Part(_) = end {
            self.jump(end);
        }
        self.ends.pop();
        self.active = before;
        reached
    }

    fn branch(&mut self, condition: ValueID, then: &Block, otherwise: &Block) -> bool {
        let scope = self.scope.len();
        let active = self.active.clone();
        let reached = match self.uniform(condition) {
            Some(condition) => self.branch_together(&condition, [then, otherwise], active),
            None => {
                let condition = self.row(condition);
                let yes = self.active_of(&condition);
                let no = format!("V::without({}, {condition})", self.active_mask());
                let yes = self.mask(&yes);
                let no = (!otherwise.is_empty()).then(|| self.mask(&no));
                self.masked(then, yes);
                if let Some(no) = no {
                    self.masked(otherwise, no);
                }
                true
            }
        };
        self.scope.truncate(scope);
        reached
    }

    /// Writes a block that is left out if no lane of the mask is set.
    fn masked(&mut self, block: &Block, mask: Variable) {
        let any = format!("V::any({})", mask.name);
        if self.is_machine {
            let (first, merge) = (self.new_part(), self.new_part());
            self.jump_if(&any, first);
            self.jump(merge);
            self.place(first);
            self.nested(block, Some(mask), merge);
            self.place(merge);
        } else {
            let end = self.new_target();
            self.braces(&format!("if {any} {{ "), end, "", |this| {
                this.nested(block, Some(mask), end);
            });
            self.line("}");
        }
    }

    /// All lanes go the same way.
    fn branch_together(&mut self, condition: &str, [then, otherwise]: [&Block; 2], active: Option<Variable>) -> bool {
        if self.is_machine {
            let [first, second, merge] = [(); 3].map(|()| self.new_part());
            self.jump_if(condition, first);
            self.jump(second);
            self.place(first);
            let then = self.nested(then, active.clone(), merge);
            self.place(second);
            let otherwise = self.nested(otherwise, active, merge);
            self.place(merge);
            return then || otherwise;
        }
        let mut reached = false;
        for (start, block) in [(format!("if {condition} {{ "), then), ("else { ".to_owned(), otherwise)] {
            if block.is_empty() && !start.starts_with("if") {
                return true;
            }
            let end = self.new_target();
            self.braces(&start, end, "", |this| reached |= this.nested(block, active.clone(), end));
            self.line("}");
        }
        reached
    }

    /// Masks for the lanes of a loop that they leave one by one.
    fn loop_masks(&mut self, statement: &Statement) -> Option<[Variable; 2]> {
        self.analysis.is_divergent(statement).then(|| {
            let mask = self.active_mask();
            [self.mask(&mask), self.mask(&mask)]
        })
    }

    fn count(&mut self, statement: &Statement, index: ValueID, start: ValueID, end: ValueID, body: &Block) {
        let scope = self.scope.len();
        let scalar = self.kernel.scalar(index);
        let shape = self.analysis.shape(index);
        let is_row = shape == Shape::Varying;
        let first = if is_row { self.row(start) } else { self.leading(start) };
        let counter = self.variable(Held { scalar, is_row }, &first);
        self.values[index.0 as usize] = Some(match shape {
            Shape::Varying => Data::Varying(counter.name.clone()),
            Shape::Linear(step) => Data::Linear(counter.name.clone(), step),
            Shape::Uniform => Data::Uniform(counter.name.clone()),
        });
        let masks = self.loop_masks(statement);
        // The head of each round: gives the lanes that go on.
        let head = |this: &mut Self, exit: Label| {
            let ty = Self::lane_type(scalar);
            let Some([running, round]) = &masks else {
                let (index, end) = (this.leading(index), this.leading(end));
                this.jump_if(&format!("!<{ty} as Number>::lt({index}, {end})"), exit);
                return this.active.clone();
            };
            let (index, end) = (this.row(index), this.row(end));
            let mask = format!("V::and({}, <{ty} as NumberRows<V>>::lt_row({index}, {end}))", running.name);
            this.assign(running, &mask);
            this.assign(round, &running.name);
            this.jump_if(&format!("!V::any({})", running.name), exit);
            Some(this.mask(&round.name))
        };
        let raise = |this: &mut Self| {
            let ty = Self::lane_type(scalar);
            let raised = if is_row {
                format!("<{ty} as NumberRows<V>>::add_row({}, Lanes::splat(1))", counter.name)
            } else {
                format!("<{ty} as Number>::add({}, 1)", counter.name)
            };
            this.assign(&counter, &raised);
        };
        if self.is_machine {
            let [start, next, exit] = [(); 3].map(|()| self.new_part());
            self.jump(start);
            self.place(start);
            let active = head(self, exit);
            self.loops.push(Loop { next, exit, masks: masks.clone() });
            self.nested(body, active, next);
            self.loops.pop();
            self.place(next);
            raise(self);
            self.jump(start);
            self.place(exit);
        } else {
            let (next, exit) = (self.new_target(), self.new_target());
            self.braces("", exit, "loop ", |this| {
                let active = head(this, exit);
                this.loops.push(Loop { next, exit, masks: masks.clone() });
                this.braces("", next, "", |this| {
                    this.nested(body, active, next);
                });
                this.loops.pop();
                raise(this);
            });
        }
        self.scope.truncate(scope);
    }

    fn repeat(&mut self, statement: &Statement, head: &Block, condition: ValueID, body: &Block) {
        let scope = self.scope.len();
        let masks = self.loop_masks(statement);
        let before = self.active.clone();
        if self.is_machine {
            let [start, next, exit] = [(); 3].map(|()| self.new_part());
            self.jump(start);
            self.place(start);
            self.round(head, condition, body, Loop { next, exit, masks });
            self.place(next);
            self.jump(start);
            self.place(exit);
        } else {
            let (next, exit) = (self.new_target(), self.new_target());
            self.braces("", exit, "loop ", |this| {
                this.braces("", next, "", |this| this.round(head, condition, body, Loop { next, exit, masks }));
            });
        }
        self.active = before;
        self.scope.truncate(scope);
    }

    /// One round of a `While`, which ends at `next`.
    fn round(&mut self, head: &Block, condition: ValueID, body: &Block, around: Loop) {
        let Loop { next, exit, masks } = around.clone();
        if let Some([running, round]) = &masks {
            self.assign(round, &running.name);
            self.jump_if(&format!("!V::any({})", running.name), exit);
            self.active = Some(self.mask(&round.name));
        }
        self.loops.push(around);
        self.ends.push(next);
        // The body sees the values of the head, so both are one scope.
        let reached = self.statements(head);
        if reached == Next::End
            && let Label::Part(_) = next
        {
            self.jump(next);
        }
        if reached == Next::Statement {
            match self.uniform(condition) {
                Some(condition) => self.jump_if(&format!("!{condition}"), exit),
                None => {
                    let condition = self.row(condition);
                    let leaving = format!("V::without({}, {condition})", self.active_mask());
                    let leaving = self.bind(&leaving);
                    let staying = self.active_of(&condition);
                    let staying = self.mask(&staying);
                    for mask in masks.iter().flatten() {
                        self.assign(mask, &format!("V::without({}, {leaving})", mask.name));
                    }
                    self.jump_if(&format!("!V::any({})", staying.name), next);
                    self.active = Some(staying);
                }
            }
            let active = self.active.clone();
            self.nested(body, active, next);
        }
        self.ends.pop();
        self.loops.pop();
    }

    /// Leaves the function and lets it be entered again here.
    fn barrier(&mut self) {
        let mut recalled = Vec::new();
        for Variable { name, held } in self.scope.clone() {
            let known = self.kept.iter().find(|(kept, _)| *kept == name).map(|(_, offset)| *offset);
            let offset = known.unwrap_or_else(|| {
                let size = if held.is_row { Self::lane_size(held.scalar) * self.lanes } else { 8 };
                let offset = self.context_size.next_multiple_of(size.min(64));
                self.context_size = offset + size;
                self.kept.push((name.clone(), offset));
                offset
            });
            self.line(format!("Memory::keep(context + {offset}, {name});"));
            recalled.push(format!("{name} = Memory::recall(context + {offset});"));
        }
        let resume = self.new_part();
        if let Label::Part(part) = resume {
            self.line(format!("return {part};"));
        }
        self.place(resume);
        recalled.into_iter().for_each(|line| self.line(line));
    }

    // Memory.

    /// `read` or, for what says where memory is reached, `fetch`.
    fn reading(&self, id: ValueID) -> &'static str {
        if self.indices.contains(&id) { "fetch" } else { "read" }
    }

    /// The address that the index counts from, given its parts in one lane.
    fn displaced(address: &Address, root: &str, base: Option<&str>) -> String {
        let start = match base {
            Some(base) => format!("Memory::displaced({root}, {base}, {})", address.stride),
            None => root.to_owned(),
        };
        if address.offset == 0 { start } else { format!("{start}.wrapping_add({})", address.offset) }
    }

    fn root(&self, address: &Address) -> Data {
        match address.root {
            Root::Pointer(pointer) => self.data(pointer),
            Root::Parameter(index) => Data::Uniform(format!("p{index}")),
        }
    }

    /// Finds out how the lanes reach memory.
    fn reach(&self, address: &Address, size: u32) -> Reach {
        let common = |value: Option<ValueID>| match value.map(|value| self.data(value)) {
            None => Some(None),
            Some(Data::Uniform(value)) => Some(Some(value)),
            Some(_) => None,
        };
        let (Data::Uniform(root), Some(base), Some(bound)) =
            (self.root(address), common(address.base), common(address.bound))
        else {
            return Reach::Lanes;
        };
        let start = Self::displaced(address, &root, base.as_deref());
        let place = |index: &str| format!("Memory::place({start}, {index}, {})", address.stride);
        match self.data(address.index) {
            Data::Uniform(index) => Reach::Same(place(&index), bound.map(|bound| format!("{index} < {bound}"))),
            Data::Linear(first, 1) if address.stride == size => {
                let inside = bound.map(|bound| format!("Memory::has_row::<{}>({first}, {bound})", self.lanes));
                Reach::Row(place(&first), inside)
            }
            _ => Reach::Lanes,
        }
    }

    /// The addresses of the lanes, and the mask of those that are active and
    /// inside.
    fn lane_places(&self, address: &Address) -> (String, String) {
        let index = self.row(address.index);
        let wide = |data: Data| match data {
            Data::Uniform(value) => self.splat(Scalar::U64, &value),
            Data::Linear(..) => unreachable!("only numbers of 32 bits are linear"),
            Data::Varying(row) => row,
        };
        let start = match (self.root(address), address.base.map(|base| self.data(base))) {
            (Data::Uniform(root), None) => self.splat(Scalar::U64, &Self::displaced(address, &root, None)),
            (Data::Uniform(root), Some(Data::Uniform(base))) => {
                self.splat(Scalar::U64, &Self::displaced(address, &root, Some(&base)))
            }
            (root, None) => format!("{}.map(|root| {})", wide(root), Self::displaced(address, "root", None)),
            (root, Some(base)) => {
                let start = Self::displaced(address, "root", Some("base"));
                format!("{}.zip({}, |root, base| {start})", wide(root), wide(base))
            }
        };
        let places = format!("Memory::places({start}, {index}, {})", address.stride);
        let mask = match address.bound {
            Some(bound) => {
                let inside = format!("<u32 as NumberRows<V>>::lt_row({index}, {})", self.row(bound));
                self.active_of(&inside)
            }
            None => self.active_mask(),
        };
        (places, mask)
    }

    /// The places of elements of a shared array, whose index is below its length
    /// in all active lanes.
    fn shared_places(&self, id: SharedID, index: ValueID) -> (String, String) {
        let (scalar, base) = self.shared_array(id);
        let start = self.splat(Scalar::U64, &base);
        (format!("Memory::places({start}, {}, {})", self.row(index), scalar.size()), self.active_mask())
    }

    fn shared_array(&self, id: SharedID) -> (Scalar, String) {
        (self.kernel.shared[id.0 as usize].scalar, format!("(shared + {})", self.shared[id.0 as usize]))
    }

    /// Whether all lanes are active, if it takes a look to know.
    fn all_active(&self) -> Option<String> {
        self.active.as_ref().map(|active| format!("V::all({})", active.name))
    }

    /// Does the usual thing if all of the conditions hold, and otherwise the
    /// slow one.
    fn fast_or_slow(conditions: [Option<String>; 2], fast: &str, slow: &str) -> String {
        let conditions: Vec<_> = conditions.into_iter().flatten().collect();
        if conditions.is_empty() {
            return fast.to_owned();
        }
        format!("if {} {{ {fast} }} else {{ {slow} }}", conditions.join(" && "))
    }

    /// What was read as a value of the kernel: a flag becomes a `bool` or a mask.
    fn seen(scalar: Scalar, is_row: bool, value: String) -> String {
        match (scalar, is_row) {
            (Scalar::Bool, true) => format!("Mask::from_flags({value})"),
            (Scalar::F16, true) => format!("V::halves_to_f32({value})"),
            (Scalar::Bool, false) => format!("({value} != 0)"),
            _ => value,
        }
    }

    /// The other way round.
    fn stored(scalar: Scalar, is_row: bool, value: String) -> String {
        match (scalar, is_row) {
            (Scalar::Bool, true) => format!("{value}.flags()"),
            (Scalar::F16, true) => format!("V::f32_to_halves({value})"),
            (Scalar::Bool, false) => format!("({value} as u8)"),
            _ => value,
        }
    }

    fn load(&self, id: ValueID, address: &Address, scalar: Scalar) -> Data {
        let (element, row_element, read) = (Self::element(scalar), Self::row_element(scalar), self.reading(id));
        let each = || {
            let (places, mask) = self.lane_places(address);
            format!("Memory::{read}_each::<{row_element}, {}>({mask}, {places})", self.lanes)
        };
        let row = match self.reach(address, scalar.size()) {
            Reach::Same(place, inside) => {
                let value = match inside {
                    Some(inside) => format!("Memory::{read}_if::<{element}>({inside}, {place})"),
                    None => format!("Memory::{read}::<{element}>({place})"),
                };
                return Data::Uniform(Self::seen(scalar, false, value));
            }
            Reach::Row(place, inside) => {
                let fast = format!("Memory::{read}_row::<{row_element}, {}>({place})", self.lanes);
                // Without a bound only the active lanes are known to be inside.
                let active = if inside.is_some() { None } else { self.all_active() };
                Self::fast_or_slow([inside, active], &fast, &each())
            }
            Reach::Lanes => each(),
        };
        let row = if matches!(scalar, Scalar::Bool | Scalar::F16) { format!("({{ {row} }})") } else { row };
        Data::Varying(Self::seen(scalar, true, row))
    }

    fn write_each(&self, scalar: Scalar, (places, mask): (String, String), value: &str) -> String {
        format!(
            "Memory::write_each::<{}, {}>({mask}, {places}, {value}, context)",
            Self::row_element(scalar),
            self.lanes
        )
    }

    fn store(&mut self, address: &Address, value: ValueID) {
        let scalar = self.kernel.scalar(value);
        let (element, row_element) = (Self::element(scalar), Self::row_element(scalar));
        let reach = self.reach(address, scalar.size());
        if let (Reach::Same(place, inside), Some(value)) = (&reach, self.uniform(value)) {
            let value = Self::stored(scalar, false, value);
            return self.line(match inside {
                Some(inside) => format!("Memory::write_if::<{element}>({inside}, {place}, {value}, context);"),
                None => format!("Memory::write::<{element}>({place}, {value});"),
            });
        }
        let row = Self::stored(scalar, true, self.row(value));
        let each = self.write_each(scalar, self.lane_places(address), &row);
        let text = match reach {
            Reach::Row(place, inside) => {
                let fast = format!("Memory::write_row::<{row_element}, {}>({place}, {row})", self.lanes);
                Self::fast_or_slow([inside, self.all_active()], &fast, &each)
            }
            _ => each,
        };
        self.line(text + ";");
    }

    fn load_shared(&self, id: SharedID, index: ValueID) -> Data {
        let (scalar, base) = self.shared_array(id);
        let (element, row_element) = (Self::element(scalar), Self::row_element(scalar));
        let each = || {
            let (places, mask) = self.shared_places(id, index);
            format!("Memory::read_each::<{row_element}, {}>({mask}, {places})", self.lanes)
        };
        let row = match self.data(index) {
            Data::Uniform(index) => {
                let value = format!("Memory::read::<{element}>(Memory::place({base}, {index}, {}))", scalar.size());
                return Data::Uniform(Self::seen(scalar, false, value));
            }
            Data::Linear(first, 1) => {
                let place = format!("Memory::place({base}, {first}, {})", scalar.size());
                let fast = format!("Memory::read_row::<{row_element}, {}>({place})", self.lanes);
                Self::fast_or_slow([self.all_active(), None], &fast, &each())
            }
            _ => each(),
        };
        let row = if matches!(scalar, Scalar::Bool | Scalar::F16) { format!("({{ {row} }})") } else { row };
        Data::Varying(Self::seen(scalar, true, row))
    }

    fn store_shared(&mut self, id: SharedID, index: ValueID, value: ValueID) {
        let (scalar, base) = self.shared_array(id);
        let (element, row_element) = (Self::element(scalar), Self::row_element(scalar));
        let data = self.data(index);
        if let (Data::Uniform(index), Some(value)) = (&data, self.uniform(value)) {
            let value = Self::stored(scalar, false, value);
            let place = format!("Memory::place({base}, {index}, {})", scalar.size());
            return self.line(format!("Memory::write::<{element}>({place}, {value});"));
        }
        let row = Self::stored(scalar, true, self.row(value));
        let each = self.write_each(scalar, self.shared_places(id, index), &row);
        let text = match data {
            Data::Linear(first, 1) => {
                let place = format!("Memory::place({base}, {first}, {})", scalar.size());
                let fast = format!("Memory::write_row::<{row_element}, {}>({place}, {row})", self.lanes);
                Self::fast_or_slow([self.all_active(), None], &fast, &each)
            }
            _ => each,
        };
        self.line(text + ";");
    }

    /// The place of a row of a private array, or of the element of each lane.
    fn private(&self, id: LocalID, offset: u32, index: ValueID) -> Result<String, (String, String)> {
        let size = Self::lane_size(self.kernel.locals[id.0 as usize].scalar);
        let stride = size * self.lanes;
        if let Some(index) = self.uniform(index) {
            return Ok(format!("Memory::place(context + {offset}, {index}, {stride})"));
        }
        let start = format!("Mask::<{}>::count(0, {size}).map(|lane| context + {offset} + lane as u64)", self.lanes);
        Err((format!("Memory::places({start}, {}, {stride})", self.row(index)), self.active_mask()))
    }

    /// (Elements of private arrays are what lanes hold.)
    fn load_local(&self, id: LocalID, index: Option<ValueID>) -> Data {
        let offset = match &self.locals[id.0 as usize] {
            LocalSlot::Variable(Variable { name, held }) => {
                return if held.is_row { Data::Varying(name.clone()) } else { Data::Uniform(name.clone()) };
            }
            LocalSlot::Array(offset) => *offset,
        };
        let Some(index) = index else { unreachable!("the validator checked that arrays are indexed") };
        let held = Self::lane_type(self.kernel.locals[id.0 as usize].scalar);
        Data::Varying(match self.private(id, offset, index) {
            Ok(row) => format!("Memory::read_row::<{held}, {}>({row})", self.lanes),
            Err((places, mask)) => format!("Memory::read_each::<{held}, {}>({mask}, {places})", self.lanes),
        })
    }

    /// `whole` says that lanes which are not active have no use for the
    /// variable.
    fn store_local(&mut self, id: LocalID, index: Option<ValueID>, value: ValueID, whole: bool) {
        let offset = match &self.locals[id.0 as usize] {
            LocalSlot::Variable(variable) => {
                let variable = variable.clone();
                let new = if !variable.held.is_row {
                    self.leading(value)
                } else {
                    let new = self.row(value);
                    match &self.active {
                        Some(active) if !whole => format!("V::select({}, {new}, {})", active.name, variable.name),
                        _ => new,
                    }
                };
                return self.assign(&variable, &new);
            }
            LocalSlot::Array(offset) => *offset,
        };
        let Some(index) = index else { unreachable!("the validator checked that arrays are indexed") };
        let held = Self::lane_type(self.kernel.locals[id.0 as usize].scalar);
        let (lanes, value) = (self.lanes, self.row(value));
        let text = match self.private(id, offset, index) {
            Ok(row) => {
                let new = match &self.active {
                    Some(active) => {
                        format!("V::select({}, {value}, Memory::read_row::<{held}, {lanes}>({row}))", active.name)
                    }
                    None => value,
                };
                format!("Memory::write_row::<{held}, {lanes}>({row}, {new});")
            }
            Err((places, mask)) => {
                format!("Memory::write_each::<{held}, {lanes}>({mask}, {places}, {value}, context);")
            }
        };
        self.line(text);
    }

    // Atomic operations.

    /// The integer that has the bits of a type.
    fn word(scalar: Scalar) -> Scalar {
        match scalar {
            Scalar::F32 => Scalar::U32,
            Scalar::F64 => Scalar::U64,
            other => other,
        }
    }

    fn bits(&self, from: Scalar, to: Scalar, row: &str) -> String {
        self.reinterpret(true, from, to, row)
    }

    fn atomic_places(&self, place: &MemoryPlace) -> (String, String) {
        match place {
            MemoryPlace::Buffer(address) => self.lane_places(address),
            MemoryPlace::Shared { id, index } => self.shared_places(*id, *index),
        }
    }

    fn atomic(&mut self, id: ValueID, op: AtomicOp, place: &MemoryPlace, value: ValueID) -> Data {
        let scalar = self.kernel.scalar(id);
        let word = Self::word(scalar);
        let ty = Self::lane_type(word);
        let (function, reduction) = match op {
            AtomicOp::Load => ("load", None),
            AtomicOp::Store => ("store", None),
            AtomicOp::Add => ("add", Some(SubgroupOp::Add)),
            AtomicOp::Sub => ("sub", Some(SubgroupOp::Add)),
            AtomicOp::Min => ("min", Some(SubgroupOp::Min)),
            AtomicOp::Max => ("max", Some(SubgroupOp::Max)),
            AtomicOp::And => ("and", Some(SubgroupOp::And)),
            AtomicOp::Or => ("or", Some(SubgroupOp::Or)),
            AtomicOp::Xor => ("xor", Some(SubgroupOp::Xor)),
            AtomicOp::Exchange => ("exchange", None),
        };
        let function = format!("<{ty} as Atomic>::{function}");
        let row = self.row(value);
        // Lanes that only add to one place do it together.
        if let (Some(reduction), false, MemoryPlace::Buffer(address)) = (reduction, self.used.contains(&id), place)
            && let Reach::Same(place, inside) = self.reach(address, scalar.size())
        {
            let total = self.reduce(reduction, scalar, &row);
            let inside = inside.unwrap_or_else(|| "true".to_owned());
            let old = format!("Memory::atomic_if::<{ty}>({inside}, {place}, {total}, {function})");
            return Data::Varying(self.splat(scalar, &old));
        }
        let (places, mask) = self.atomic_places(place);
        let row = self.bits(scalar, word, &row);
        let old = format!("Memory::atomic_each::<{ty}, {}>({mask}, {places}, {row}, {function})", self.lanes);
        Data::Varying(self.bits(word, scalar, &old))
    }

    fn compare_exchange(&self, id: ValueID, place: &MemoryPlace, expected: ValueID, value: ValueID) -> Data {
        let scalar = self.kernel.scalar(id);
        let word = Self::word(scalar);
        let [expected, value] = [expected, value].map(|row| self.bits(scalar, word, &self.row(row)));
        let (places, mask) = self.atomic_places(place);
        let (ty, lanes) = (Self::lane_type(word), self.lanes);
        let old = format!("Memory::exchange_each::<{ty}, {lanes}>({mask}, {places}, {expected}, {value})");
        Data::Varying(self.bits(word, scalar, &old))
    }

    // Subgroup operations.

    /// What changes nothing.
    fn identity(op: SubgroupOp, scalar: Scalar) -> String {
        Self::constant(match (op, scalar) {
            (SubgroupOp::Mul, s) if s.is_float() => Constant::float(s, 1.0),
            (SubgroupOp::Mul, s) => Constant::integer(s, 1),
            // A NaN loses against every number, but not against another.
            (SubgroupOp::Min | SubgroupOp::Max, s) if s.is_float() => Constant::float(s, f64::NAN),
            (SubgroupOp::Min, s) if s.is_signed() => Constant::integer(s, i128::MAX >> (128 - s.bits())),
            (SubgroupOp::Min, s) => Constant::integer(s, (1i128 << s.bits()) - 1),
            (SubgroupOp::Max, s) if s.is_signed() => Constant::integer(s, -(1i128 << (s.bits() - 1))),
            (SubgroupOp::And, s) => Constant::integer(s, -1),
            // (Not 0.0, which would take the sign of a sum of -0.0. But that is what
            // the first lane sees before it.)
            (SubgroupOp::ExclusiveAdd, s) if s.is_float() => Constant::float(s, 0.0),
            (_, s) if s.is_float() => Constant::float(s, -0.0),
            (_, s) => Constant::integer(s, 0),
        })
    }

    fn combination(op: SubgroupOp, scalar: Scalar) -> String {
        let function = match op {
            SubgroupOp::Add | SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd => "Number>::add",
            SubgroupOp::Mul => "Number>::mul",
            SubgroupOp::Min => "Number>::min",
            SubgroupOp::Max => "Number>::max",
            SubgroupOp::And => "Integer>::and",
            SubgroupOp::Or => "Integer>::or",
            SubgroupOp::Xor => "Integer>::xor",
        };
        format!("<{} as {function}", Self::lane_type(scalar))
    }

    /// The values of active lanes, and what changes nothing for the others.
    fn contributions(&self, op: SubgroupOp, scalar: Scalar, row: &str) -> String {
        match &self.active {
            Some(active) => {
                let identity = self.splat(scalar, &Self::identity(op, scalar));
                format!("V::select({}, {row}, {identity})", active.name)
            }
            None => row.to_owned(),
        }
    }

    fn reduce(&self, op: SubgroupOp, scalar: Scalar, row: &str) -> String {
        format!("{}.reduce({})", self.contributions(op, scalar, row), Self::combination(op, scalar))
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

    fn shuffle(&self, value: ValueID, lane: ValueID) -> Data {
        if let Some(value) = self.uniform(value) {
            return Data::Uniform(value);
        }
        let scalar = self.kernel.scalar(value);
        let row = self.row(value);
        let one = |lane: String| {
            let value = format!("{row}.lane({lane})");
            Data::Uniform(if scalar == Scalar::Bool { format!("({value} != 0)") } else { value })
        };
        if let Some(lane) = self.uniform(lane) {
            return one(lane);
        }
        let known: Option<Vec<u32>> =
            (0..self.lanes).map(|l| self.known(lane, l, 4).map(|c| c.bits as u32 % self.lanes)).collect();
        let lanes = match known {
            Some(sources) => format!("Lanes({sources:?})"),
            None => self.row(lane),
        };
        Data::Varying(format!("{row}.shuffle({lanes})"))
    }

    // Operations.

    fn operation(&mut self, id: ValueID, op: &Op) -> Data {
        let scalar = self.kernel.scalar(id);
        match op {
            Op::Load(address) => return self.load(id, address, scalar),
            Op::LoadLocal { id, index } => return self.load_local(*id, *index),
            Op::LoadShared { id, index } => return self.load_shared(*id, *index),
            Op::Atomic { op, place, value } => return self.atomic(id, *op, place, *value),
            Op::CompareExchange { place, expected, value } => {
                return self.compare_exchange(id, place, *expected, *value);
            }
            Op::Builtin(builtin) => return self.builtin(id, *builtin),
            Op::Argument(offset) => {
                let value = format!("Memory::read::<{}>(arguments + {offset})", Self::element(scalar));
                return Data::Uniform(Self::seen(scalar, false, value));
            }
            Op::AddressOf(index) => return Data::Uniform(format!("p{index}")),
            Op::Subgroup(op @ (SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd), a) => {
                let row = self.contributions(*op, scalar, &self.row(*a));
                let (nothing, is_inclusive) = (Self::identity(*op, scalar), *op == SubgroupOp::InclusiveAdd);
                let add = Self::combination(*op, scalar);
                return Data::Varying(format!("{row}.scan({nothing}, {is_inclusive}, {add})"));
            }
            Op::Subgroup(op, a) => return Data::Uniform(self.reduce(*op, scalar, &self.row(*a))),
            Op::Shuffle(a, lane) => return self.shuffle(*a, *lane),
            Op::Any(a) => return Data::Uniform(format!("V::any({})", self.active_of(&self.row(*a)))),
            Op::All(a) => {
                return Data::Uniform(format!("!V::any(V::without({}, {}))", self.active_mask(), self.row(*a)));
            }
            _ => {}
        }
        match self.analysis.shape(id) {
            Shape::Uniform => Data::Uniform(self.compute(false, scalar, op)),
            Shape::Linear(step) => Data::Linear(self.compute(false, scalar, op), step),
            Shape::Varying => Data::Varying(self.compute(true, scalar, op)),
        }
    }

    fn builtin(&self, id: ValueID, builtin: Builtin) -> Data {
        let size = self.kernel.workgroup;
        match builtin {
            Builtin::GroupID(axis) => Data::Uniform(format!("frame.group[{axis}]")),
            Builtin::GroupCount(axis) => Data::Uniform(format!("frame.count[{axis}]")),
            Builtin::SubgroupID => Data::Uniform("frame.subgroup".to_owned()),
            Builtin::Lane => Data::Linear("0".to_owned(), 1),
            Builtin::SubgroupSize => Data::Uniform(self.lanes.to_string()),
            Builtin::SubgroupCount => Data::Uniform(size.iter().product::<u32>().div_ceil(self.lanes).to_string()),
            Builtin::VertexIndex | Builtin::InstanceIndex => {
                unreachable!("vertex shaders are parts of kernels for this backend")
            }
            Builtin::LocalID(axis) => {
                let below: u32 = size[..axis as usize].iter().product();
                let position = |index: &str| format!("{index} / {below} % {}", size[axis as usize]);
                match self.analysis.shape(id) {
                    Shape::Uniform => Data::Uniform(position("first")),
                    Shape::Linear(step) => Data::Linear(position("first"), step),
                    Shape::Varying => Data::Varying(format!(
                        "Mask::<{}>::count(first, 1).map(|index| {})",
                        self.lanes,
                        position("index")
                    )),
                }
            }
        }
    }

    /// Calls a function with operands, for one lane or a row.
    fn call(&self, is_row: bool, function: &str, operands: &[ValueID]) -> String {
        let operands: Vec<_> =
            operands.iter().map(|id| if is_row { self.row(*id) } else { self.leading(*id) }).collect();
        Self::apply(is_row, function, &operands)
    }

    /// Rows have functions of their own for what a trait does for one lane, and
    /// for some conversions; all others are called lane by lane.
    fn apply(is_row: bool, function: &str, operands: &[String]) -> String {
        let listed = operands.join(", ");
        if !is_row {
            return format!("{function}({listed})");
        }
        if let Some((ty, name)) = function.strip_prefix('<').and_then(|rest| rest.split_once(">::"))
            && let Some((ty, of @ ("Number" | "Integer" | "Float"))) = ty.split_once(" as ")
        {
            return format!("<{ty} as {of}Rows<V>>::{name}_row({listed})");
        }
        let whole = match function {
            "Half::round" => "round_to_halves",
            "Half::to_word" => "f32_to_halves",
            "Half::from_word" => "halves_to_f32",
            "Word::dot4_signed" => "dot4_signed",
            "Word::dot4_unsigned" => "dot4_unsigned",
            "<i32 as Convert<f32>>::convert" => "i32_to_f32",
            "<u32 as Convert<f32>>::convert" => "u32_to_f32",
            "<f32 as Convert<i32>>::convert" => "f32_to_i32",
            "<f32 as Convert<u32>>::convert" => "f32_to_u32",
            _ => "",
        };
        match operands {
            _ if !whole.is_empty() => format!("V::{whole}({listed})"),
            [a] if function == "<u32 as Convert<i32>>::convert" => format!("{a}.reinterpret::<i32>()"),
            [a] if function == "<i32 as Convert<u32>>::convert" => format!("{a}.reinterpret::<u32>()"),
            [a, b] => format!("{a}.zip({b}, {function})"),
            [a, b, c] => format!("{a}.zip3({b}, {c}, {function})"),
            _ => format!("{listed}.map({function})"),
        }
    }

    /// Computes a pure operation for one lane or a row.
    fn compute(&self, is_row: bool, scalar: Scalar, op: &Op) -> String {
        let ty = Self::lane_type(scalar);
        match op {
            Op::Unary(UnaryOp::Not, a) if scalar == Scalar::Bool && !is_row => format!("!{}", self.leading(*a)),
            Op::Unary(op, a) => {
                let function = match op {
                    UnaryOp::Neg => "Number>::neg",
                    UnaryOp::Abs => "Number>::abs",
                    UnaryOp::Not => "Integer>::not",
                    UnaryOp::CountOnes => "Integer>::count_ones",
                    UnaryOp::LeadingZeros => "Integer>::leading_zeros",
                    UnaryOp::TrailingZeros => "Integer>::trailing_zeros",
                    UnaryOp::ReverseBits => "Integer>::reverse_bits",
                    UnaryOp::Floor => "Float>::floor",
                    UnaryOp::Ceil => "Float>::ceil",
                    UnaryOp::Round => "Float>::round",
                    UnaryOp::Trunc => "Float>::trunc",
                    UnaryOp::Sqrt => "Float>::sqrt",
                    UnaryOp::Rsqrt => "Float>::rsqrt",
                    UnaryOp::Exp => return self.call(is_row, "Word::exp", &[*a]),
                    UnaryOp::Exp2 => return self.call(is_row, "Word::exp2", &[*a]),
                    UnaryOp::Ln => return self.call(is_row, "Word::ln", &[*a]),
                    UnaryOp::Log2 => return self.call(is_row, "Word::log2", &[*a]),
                    UnaryOp::Sin => return self.call(is_row, "Word::sin", &[*a]),
                    UnaryOp::Cos => return self.call(is_row, "Word::cos", &[*a]),
                    UnaryOp::Tanh => return self.call(is_row, "Word::tanh", &[*a]),
                    UnaryOp::DerivativeX | UnaryOp::DerivativeY => {
                        unreachable!("derivatives of kernels are made of shuffles")
                    }
                };
                self.call(is_row, &format!("<{ty} as {function}"), &[*a])
            }
            Op::Binary(op, a, b) if scalar == Scalar::Bool && !is_row => {
                let operator = match op {
                    BinaryOp::And => "&",
                    BinaryOp::Or => "|",
                    _ => "^",
                };
                format!("({} {operator} {})", self.leading(*a), self.leading(*b))
            }
            Op::Binary(op, a, b) => {
                let function = match op {
                    BinaryOp::Add => "Number>::add",
                    BinaryOp::Sub => "Number>::sub",
                    BinaryOp::Mul => "Number>::mul",
                    BinaryOp::Div => "Number>::div",
                    BinaryOp::Rem => "Number>::rem",
                    BinaryOp::Min => "Number>::min",
                    BinaryOp::Max => "Number>::max",
                    BinaryOp::And => "Integer>::and",
                    BinaryOp::Or => "Integer>::or",
                    BinaryOp::Xor => "Integer>::xor",
                    BinaryOp::Shl => "Integer>::shl",
                    BinaryOp::Shr => "Integer>::shr",
                    BinaryOp::Pow => return self.call(is_row, "Word::pow", &[*a, *b]),
                    BinaryOp::Atan2 => return self.call(is_row, "Word::atan2", &[*a, *b]),
                    BinaryOp::MulHigh if scalar.is_signed() => {
                        return self.call(is_row, "Word::mul_high_signed", &[*a, *b]);
                    }
                    BinaryOp::MulHigh => return self.call(is_row, "Word::mul_high_unsigned", &[*a, *b]),
                };
                self.call(is_row, &format!("<{ty} as {function}"), &[*a, *b])
            }
            Op::Compare(op, a, b) => {
                let function = match op {
                    CompareOp::Eq => "eq",
                    CompareOp::Ne => "ne",
                    CompareOp::Lt => "lt",
                    CompareOp::Le => "le",
                    CompareOp::Gt => "gt",
                    CompareOp::Ge => "ge",
                };
                let of = self.kernel.scalar(*a);
                let mut operands = [*a, *b].map(|id| if is_row { self.row(id) } else { self.leading(id) });
                let mut ty = Self::lane_type(of);
                if of == Scalar::Bool {
                    // As numbers: `false` is less.
                    ty = "u8";
                    operands = operands.map(|value| Self::stored(of, is_row, value));
                }
                let [a, b] = operands;
                let function = format!("<{ty} as Number>::{function}");
                Self::apply(is_row, &function, &[a, b])
            }
            Op::Select(condition, a, b) => {
                if is_row {
                    return format!("V::select({}, {}, {})", self.row(*condition), self.row(*a), self.row(*b));
                }
                let [condition, a, b] = [condition, a, b].map(|id| self.leading(*id));
                format!("if {condition} {{ {a} }} else {{ {b} }}")
            }
            Op::Fma(a, b, c) => self.call(is_row, &format!("<{ty} as Float>::fma"), &[*a, *b, *c]),
            Op::Cast(a) => self.cast(is_row, *a, scalar),
            Op::Bitcast(a) => {
                let from = self.kernel.scalar(*a);
                let value = if is_row { self.row(*a) } else { self.leading(*a) };
                self.reinterpret(is_row, from, scalar, &value)
            }
            Op::Dot4 { signed, a, b } => {
                self.call(is_row, if *signed { "Word::dot4_signed" } else { "Word::dot4_unsigned" }, &[*a, *b])
            }
            _ => unreachable!("not a pure operation"),
        }
    }

    /// The same bits as another type. A half is held as something else.
    fn reinterpret(&self, is_row: bool, from: Scalar, to: Scalar, value: &str) -> String {
        let value = match from {
            Scalar::F16 => Self::apply(is_row, "Half::to_word", &[value.to_owned()]),
            _ => value.to_owned(),
        };
        let bits = |scalar: Scalar| Self::lane_type(if scalar == Scalar::F16 { Scalar::U16 } else { scalar });
        let value = match (bits(from), bits(to)) {
            (from, to) if from == to => value,
            (_, to) if is_row => format!("{value}.reinterpret::<{to}>()"),
            (from, to) => format!("<{from} as Reinterpret<{to}>>::reinterpret({value})"),
        };
        if to == Scalar::F16 { Self::apply(is_row, "Half::from_word", &[value]) } else { value }
    }

    fn cast(&self, is_row: bool, a: ValueID, to: Scalar) -> String {
        let from = self.kernel.scalar(a);
        let mut value = if is_row { self.row(a) } else { self.leading(a) };
        let mut held = Self::lane_type(from);
        match from {
            Scalar::Bool if is_row => value = format!("{value}.map(|mask| mask & 1)"),
            Scalar::Bool => value = format!("({value} as u32)"),
            Scalar::F16 if !self.is_rounded(a) => value = Self::apply(is_row, "Half::round", &[value]),
            // Numbers with a sign become floats at once on every processor,
            // those without in many steps on x86.
            Scalar::U32 if to.is_float() && self.is_below_sign(a, 4) => {
                value = Self::apply(is_row, "<u32 as Convert<i32>>::convert", &[value]);
                held = "i32";
            }
            _ => {}
        }
        if to == Scalar::F16 {
            if from == Scalar::F64 {
                return Self::apply(is_row, "Half::round_double", &[value]);
            }
            if from != Scalar::F16 {
                let single = Self::apply(is_row, &format!("<{held} as Convert<f32>>::convert"), &[value]);
                return Self::apply(is_row, "Half::round", &[single]);
            }
            return value;
        }
        Self::apply(is_row, &format!("<{held} as Convert<{}>>::convert", Self::lane_type(to)), &[value])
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
}
