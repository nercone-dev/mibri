//! PTX, the assembly language NVIDIA's driver takes, written without help from
//! NVIDIA's compiler.

use crate::ir::*;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Writes one kernel.
///
/// Integers of up to 32 bits are held in registers of 32, extended as their
/// type says, and halves are held as `f32`.
pub struct PTXWriter<'a> {
    kernel: &'a Kernel,
    constants: Vec<Option<Constant>>,
    /// Values the body assigns; the optimizer leaves many without use.
    assigned: Vec<bool>,
    out: String,
    /// How many registers of each class there are.
    registers: HashMap<&'static str, u32>,
    labels: u32,
    /// Where `break` and `continue` go in the loops around.
    loops: Vec<(u32, u32)>,
    /// Values that are the number of the lane.
    lanes: HashSet<ValueID>,
    /// Values that are the number of another lane in the same square of four.
    neighbours: HashSet<ValueID>,
}

/// Where the elements in a register are in a tile.
#[derive(Clone, Copy)]
struct TilePart {
    rows: [u32; 3],
    columns: [u32; 3],
}

impl<'a> PTXWriter<'a> {
    /// The name every program's entry point has.
    pub const ENTRY: &'static str = "mibri_main";
    /// Bytes of arguments a kernel can have, by the specification of PTX.
    pub const MOST_ARGUMENTS: u32 = 32764;
    /// Lanes in a warp.
    pub const LANES: u32 = 32;

    /// The module, for an architecture such as `sm_80`.
    pub fn write(kernel: &'a Kernel, architecture: u32) -> String {
        let mut writer = Self {
            kernel,
            constants: kernel.constants(),
            assigned: kernel.assigned(),
            out: String::new(),
            registers: HashMap::new(),
            labels: 0,
            loops: Vec::new(),
            lanes: HashSet::new(),
            neighbours: HashSet::new(),
        };
        writer.declarations();
        writer.block(&kernel.body);
        writer.line("ret;");
        // Later versions allow longer blocks, but fewer drivers know them.
        let version = if kernel.argument_size > 4352 { "8.1" } else { "7.0" };
        let mut module = format!(".version {version}\n.target sm_{architecture}\n.address_size 64\n");
        let entry = Self::ENTRY;
        let [x, y, z] = kernel.workgroup;
        // Writing to a string cannot fail.
        let _ = writeln!(module, ".visible .entry {entry}(.param .align 16 .b8 args[{}])", kernel.argument_size);
        let _ = writeln!(module, ".reqntid {x}, {y}, {z}\n{{");
        for (index, shared) in kernel.shared.iter().enumerate() {
            let bytes = shared.length * shared.scalar.size();
            let _ = writeln!(module, "  .shared .align 16 .b8 s{index}[{bytes}];");
        }
        for (index, local) in kernel.locals.iter().enumerate() {
            if let Some(length) = local.length {
                let _ = writeln!(module, "  .local .align 8 .b8 l{index}[{}];", length * local.scalar.size());
            }
        }
        for class in ["p", "r", "d", "f", "g", "h"] {
            if let Some(count) = writer.registers.get(class) {
                let _ = writeln!(module, "  .reg .{} %{class}<{count}>;", Self::class_type(class));
            }
        }
        // Constants are literals and need none.
        for (index, scalar) in kernel.values.iter().enumerate() {
            if writer.assigned[index] && writer.constants[index].is_none() {
                let _ = writeln!(module, "  .reg .{} %v{index};", Self::class_type(Self::class(*scalar)));
            }
        }
        for (index, local) in kernel.locals.iter().enumerate() {
            if local.length.is_none() {
                let _ = writeln!(module, "  .reg .{} %l{index};", Self::class_type(Self::class(local.scalar)));
            }
        }
        for (index, tile) in kernel.tiles.iter().enumerate() {
            let ty = if tile.scalar() == Scalar::F32 { "f32" } else { "b32" };
            let _ = writeln!(module, "  .reg .{ty} %t{index}_<{}>;", Self::parts(tile).len());
        }
        module.push_str(&writer.out);
        module.push_str("}\n");
        module
    }

    /// The letter of the registers that hold a type.
    fn class(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool => "p",
            Scalar::I64 | Scalar::U64 => "d",
            Scalar::F16 | Scalar::F32 => "f",
            Scalar::F64 => "g",
            _ => "r",
        }
    }

    fn class_type(class: &str) -> &'static str {
        match class {
            "p" => "pred",
            "d" => "b64",
            "f" => "f32",
            "g" => "f64",
            "h" => "b16",
            _ => "b32",
        }
    }

    /// The type instructions compute in.
    fn held(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool => "pred",
            Scalar::I64 => "s64",
            Scalar::U64 => "u64",
            Scalar::F16 | Scalar::F32 => "f32",
            Scalar::F64 => "f64",
            s if s.is_signed() => "s32",
            _ => "u32",
        }
    }

    fn untyped(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool => "pred",
            s if s.size() == 8 => "b64",
            _ => "b32",
        }
    }

    fn register(&mut self, class: &'static str) -> String {
        let count = self.registers.entry(class).or_insert(0);
        *count += 1;
        format!("%{class}{}", *count - 1)
    }

    fn label(&mut self) -> u32 {
        self.labels += 1;
        self.labels
    }

    fn line(&mut self, text: impl AsRef<str>) {
        self.out.push_str("  ");
        self.out.push_str(text.as_ref());
        self.out.push('\n');
    }

    fn mark(&mut self, label: u32) {
        let _ = writeln!(self.out, "L{label}:");
    }

    fn literal(constant: Constant) -> String {
        match constant.scalar {
            Scalar::F64 => format!("0d{:016X}", constant.bits),
            Scalar::F32 => format!("0f{:08X}", constant.bits as u32),
            Scalar::F16 => format!("0f{:08X}", half::f16::from_bits(constant.bits as u16).to_f32().to_bits()),
            Scalar::U64 => format!("{}U", constant.bits),
            Scalar::I64 if constant.bits as i64 == i64::MIN => "0x8000000000000000".to_owned(),
            Scalar::I64 => (constant.bits as i64).to_string(),
            Scalar::Bool => unreachable!("predicates have no literals"),
            s if s.is_signed() => (constant.bits as i32).to_string(),
            _ => (constant.bits as u32).to_string(),
        }
    }

    /// A value as an operand: a literal if it is a constant.
    fn operand(&mut self, id: ValueID) -> String {
        match self.constants[id.0 as usize] {
            Some(constant) if constant.scalar == Scalar::Bool => {
                let register = self.register("p");
                self.line(format!("setp.eq.u32 {register}, {}, 1;", constant.bits));
                register
            }
            Some(constant) => Self::literal(constant),
            None => format!("%v{}", id.0),
        }
    }

    /// A value in a register, for instructions that take no literals.
    fn value(&mut self, id: ValueID) -> String {
        let scalar = self.kernel.scalar(id);
        let operand = self.operand(id);
        if operand.starts_with('%') {
            return operand;
        }
        let register = self.register(Self::class(scalar));
        self.line(format!("mov.{} {register}, {operand};", Self::held(scalar)));
        register
    }

    fn declarations(&mut self) {
        for (index, local) in self.kernel.locals.iter().enumerate() {
            match (local.length, local.scalar) {
                (None, Scalar::Bool) => self.line(format!("setp.ne.u32 %l{index}, 0, 0;")),
                (None, Scalar::F16 | Scalar::F32) => self.line(format!("mov.f32 %l{index}, 0f00000000;")),
                (None, Scalar::F64) => self.line(format!("mov.f64 %l{index}, 0d0000000000000000;")),
                (None, scalar) => self.line(format!("mov.{} %l{index}, 0;", Self::untyped(scalar))),
                (Some(_), _) => {}
            }
        }
    }

    fn block(&mut self, block: &Block) {
        for statement in block {
            self.statement(statement);
        }
    }

    fn statement(&mut self, statement: &Statement) {
        match statement {
            Statement::Let(_, Op::Constant(_)) => {}
            Statement::Let(id, op) => self.assign(*id, op),
            Statement::Store { address, value } => {
                let (place, guard) = self.place(address);
                self.store("global", &place, *value, &guard);
            }
            Statement::StoreLocal { id, index: None, value } => {
                let scalar = self.kernel.scalar(*value);
                let value = self.operand(*value);
                self.copy(scalar, &format!("%l{}", id.0), &value);
            }
            Statement::StoreLocal { id, index: Some(index), value } => {
                let place = self.element(&format!("l{}", id.0), *index, self.kernel.scalar(*value));
                self.store("local", &place, *value, "");
            }
            Statement::StoreShared { id, index, value } => {
                let place = self.element(&format!("s{}", id.0), *index, self.kernel.scalar(*value));
                self.store("shared", &place, *value, "");
            }
            Statement::If { condition, then, otherwise } => {
                let condition = self.operand(*condition);
                let (second, end) = (self.label(), self.label());
                self.line(format!("@!{condition} bra L{second};"));
                self.block(then);
                if !otherwise.is_empty() {
                    self.line(format!("bra L{end};"));
                }
                self.mark(second);
                self.block(otherwise);
                self.mark(end);
            }
            Statement::For { index, start, end, body } => {
                let scalar = self.kernel.scalar(*index);
                let (ty, i) = (Self::held(scalar), format!("%v{}", index.0));
                let start = self.operand(*start);
                let limit = self.value(*end);
                let (head, next, exit) = (self.label(), self.label(), self.label());
                let done = self.register("p");
                self.line(format!("mov.{} {i}, {start};", Self::untyped(scalar)));
                self.mark(head);
                self.line(format!("setp.ge.{ty} {done}, {i}, {limit};"));
                self.line(format!("@{done} bra L{exit};"));
                self.loops.push((exit, next));
                self.block(body);
                self.loops.pop();
                self.mark(next);
                self.line(format!("add.{ty} {i}, {i}, 1;"));
                self.line(format!("bra L{head};"));
                self.mark(exit);
            }
            Statement::While { head, condition, body } => {
                let (start, exit) = (self.label(), self.label());
                self.mark(start);
                self.loops.push((exit, start));
                self.block(head);
                let condition = self.operand(*condition);
                self.line(format!("@!{condition} bra L{exit};"));
                self.block(body);
                self.loops.pop();
                self.line(format!("bra L{start};"));
                self.mark(exit);
            }
            Statement::Break | Statement::Continue => {
                if let Some((exit, next)) = self.loops.last().copied() {
                    let target = if matches!(statement, Statement::Break) { exit } else { next };
                    self.line(format!("bra L{target};"));
                }
            }
            Statement::Return => self.line("ret;"),
            Statement::Barrier => self.line("bar.sync 0;"),
            Statement::Texture(..) | Statement::StoreTexture { .. } | Statement::Discard => {
                unreachable!("textures are memory for this target, and shaders are parts of kernels")
            }
            Statement::TileZero(id) => {
                let tile = self.kernel.tiles[id.0 as usize];
                for part in 0..Self::parts(&tile).len() {
                    self.line(format!("mov.b32 %t{}_{part}, 0;", id.0));
                }
            }
            Statement::TileLoad { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, true);
            }
            Statement::TileStore { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, false);
            }
            Statement::TileMultiply { accumulator, a, b } => {
                let list = |tile: &TileID| {
                    let parts = Self::parts(&self.kernel.tiles[tile.0 as usize]).len();
                    let names: Vec<_> = (0..parts).map(|part| format!("%t{}_{part}", tile.0)).collect();
                    names.join(", ")
                };
                let (c, a, b) = (list(accumulator), list(a), list(b));
                let name = match self.kernel.tiles[accumulator.0 as usize].scalar() {
                    Scalar::F32 => "m16n8k16.row.col.f32.f16.f16.f32",
                    _ => "m16n8k32.row.col.s32.s8.s8.s32",
                };
                self.line(format!("mma.sync.aligned.{name} {{{c}}}, {{{a}}}, {{{b}}}, {{{c}}};"));
            }
        }
    }

    // Tiles.

    /// The products `mma.sync` computes.
    pub fn tiles(architecture: u32) -> Vec<TileShape> {
        if architecture < 80 {
            return Vec::new();
        }
        let shape = |inner, a, accumulator| TileShape { rows: 16, inner, columns: 8, a, b: a, accumulator };
        vec![shape(16, Scalar::F16, Scalar::F32), shape(32, Scalar::I8, Scalar::I32)]
    }

    /// What the registers of a lane hold of a tile. With `g` and `q` the lane
    /// divided by four and the rest, a register starts at row
    /// `g * rows[0] + q * rows[1] + rows[2]`, and the same with columns.
    fn parts(tile: &Tile) -> Vec<TilePart> {
        // Factors fill their registers: two halves, or four bytes.
        let many = 4 / tile.scalar().size();
        match tile.role {
            TileUse::A => [(0, 0), (8, 0), (0, 4 * many), (8, 4 * many)]
                .map(|(row, column)| TilePart { rows: [1, 0, row], columns: [0, many, column] })
                .to_vec(),
            TileUse::B => [0, 4 * many].map(|row| TilePart { rows: [0, many, row], columns: [1, 0, 0] }).to_vec(),
            TileUse::Accumulator => [(0, 0), (0, 1), (8, 0), (8, 1)]
                .map(|(row, column)| TilePart { rows: [1, 0, row], columns: [0, 2, column] })
                .to_vec(),
        }
    }

    /// Loads or stores a tile.
    fn move_tile(&mut self, id: TileID, place: &MemoryPlace, stride: ValueID, transposed: bool, load: bool) {
        let tile = self.kernel.tiles[id.0 as usize];
        let size = tile.scalar().size();
        let (space, base) = match place {
            MemoryPlace::Buffer(address) => ("global", self.place(address).0),
            MemoryPlace::Shared { id, index } => ("shared", self.element(&format!("s{}", id.0), *index, tile.scalar())),
        };
        let stride = self.value(stride);
        let index = self.index();
        let (group, quarter) = (self.register("r"), self.register("r"));
        self.line(format!("bfe.u32 {group}, {index}, 2, 3;"));
        self.line(format!("and.b32 {quarter}, {index}, 3;"));
        // Bytes from element to element of a register.
        let along = (tile.role == TileUse::A) != transposed;
        // What is not made of whole words has to be put together.
        let step = (!along && size < 4).then(|| {
            let (bytes, wide) = (self.register("r"), self.register("d"));
            self.line(format!("mul.lo.u32 {bytes}, {stride}, {size};"));
            self.line(format!("cvt.u64.u32 {wide}, {bytes};"));
            wide
        });
        for (number, part) in Self::parts(&tile).into_iter().enumerate() {
            let register = format!("%t{}_{number}", id.0);
            let (lines, within) = if transposed { (part.columns, part.rows) } else { (part.rows, part.columns) };
            let mut position = |[groups, quarters, more]: [u32; 3]| {
                let at = self.register("r");
                self.line(format!("mad.lo.u32 {at}, {group}, {groups}, {more};"));
                self.line(format!("mad.lo.u32 {at}, {quarter}, {quarters}, {at};"));
                at
            };
            let (line, within) = (position(lines), position(within));
            let (bytes, first) = (self.register("d"), self.register("d"));
            self.line(format!("mad.lo.u32 {line}, {line}, {stride}, {within};"));
            self.line(format!("mul.wide.u32 {bytes}, {line}, {size};"));
            let (start, offset) = base.split_once('+').unwrap_or((&base, "0"));
            self.line(format!("add.u64 {first}, {start}, {bytes};"));
            self.line(format!("add.u64 {first}, {first}, {offset};"));
            match &step {
                // An element of a sum, or neighbours: whole words.
                None => {
                    let line = if load {
                        format!("ld.{space}.b32 {register}, [{first}];")
                    } else {
                        format!("st.{space}.b32 [{first}], {register};")
                    };
                    self.line(line);
                }
                Some(step) => self.move_apart(space, &register, &first, step, size, load),
            }
        }
    }

    /// Loads or stores the elements of a register that are `step` bytes
    /// apart, beginning at `place`, which becomes the end.
    fn move_apart(&mut self, space: &str, register: &str, place: &str, step: &str, size: u32, load: bool) {
        let bits = size * 8;
        for element in 0..4 / size {
            if element > 0 {
                self.line(format!("add.u64 {place}, {place}, {step};"));
            }
            let value = self.register("r");
            let shift = element * bits;
            if load {
                self.line(format!("ld.{space}.u{bits} {value}, [{place}];"));
                match element {
                    0 => self.line(format!("mov.b32 {register}, {value};")),
                    _ => self.line(format!("bfi.b32 {register}, {value}, {register}, {shift}, {bits};")),
                }
            } else {
                self.line(format!("shr.u32 {value}, {register}, {shift};"));
                self.line(format!("st.{space}.u{bits} [{place}], {value};"));
            }
        }
    }

    fn copy(&mut self, scalar: Scalar, to: &str, from: &str) {
        if scalar == Scalar::Bool {
            self.line(format!("or.pred {to}, {from}, {from};"));
        } else {
            self.line(format!("mov.{} {to}, {from};", Self::untyped(scalar)));
        }
    }

    // Memory.

    /// The address of an element, and the predicate that says whether it is
    /// inside, written as a guard.
    fn place(&mut self, address: &Address) -> (String, String) {
        let guard = match address.bound {
            None => String::new(),
            Some(bound) => {
                let (index, bound) = (self.value(address.index), self.operand(bound));
                let inside = self.register("p");
                self.line(format!("setp.lt.u32 {inside}, {index}, {bound};"));
                format!("@{inside} ")
            }
        };
        let root = match address.root {
            Root::Pointer(pointer) => self.value(pointer),
            Root::Parameter(index) => self.parameter(index),
        };
        let place = self.register("d");
        match (address.base, self.constants[address.index.0 as usize]) {
            (None, Some(index)) => {
                let bytes = index.bits * address.stride as u64;
                self.line(format!("add.u64 {place}, {root}, {bytes};"));
            }
            (None, None) => {
                let (index, bytes) = (self.value(address.index), self.register("d"));
                self.line(format!("mul.wide.u32 {bytes}, {index}, {};", address.stride));
                self.line(format!("add.u64 {place}, {root}, {bytes};"));
            }
            (Some(base), _) => {
                let (base, index) = (self.value(base), self.value(address.index));
                let (wide, sum) = (self.register("d"), self.register("d"));
                self.line(format!("cvt.u64.u32 {wide}, {index};"));
                self.line(format!("add.u64 {sum}, {base}, {wide};"));
                self.line(format!("mad.lo.u64 {place}, {sum}, {}, {root};", address.stride));
            }
        }
        (format!("{place}+{}", address.offset), guard)
    }

    fn parameter(&mut self, index: u32) -> String {
        let Parameter::Buffer { offset, .. } = self.kernel.parameters[index as usize] else {
            unreachable!("the parameter is a buffer")
        };
        let root = self.register("d");
        self.line(format!("ld.param.u64 {root}, [args+{offset}];"));
        root
    }

    /// The address of an element of a shared or private array.
    fn element(&mut self, name: &str, index: ValueID, scalar: Scalar) -> String {
        if let Some(index) = self.constants[index.0 as usize] {
            let base = self.register("d");
            self.line(format!("mov.u64 {base}, {name};"));
            return format!("{base}+{}", index.bits * scalar.size() as u64);
        }
        let index = self.value(index);
        let (base, bytes, place) = (self.register("d"), self.register("d"), self.register("d"));
        self.line(format!("mov.u64 {base}, {name};"));
        self.line(format!("mul.wide.u32 {bytes}, {index}, {};", scalar.size()));
        self.line(format!("add.u64 {place}, {base}, {bytes};"));
        place
    }

    /// The type an element has in memory.
    fn stored(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool | Scalar::U8 => "u8",
            Scalar::I8 => "s8",
            Scalar::I16 => "s16",
            Scalar::U16 => "u16",
            Scalar::F16 => "b16",
            other => Self::held(other),
        }
    }

    fn load(&mut self, space: &str, place: &str, to: &str, scalar: Scalar, guard: &str) {
        let ty = Self::stored(scalar);
        match scalar {
            Scalar::Bool => {
                let byte = self.register("r");
                self.line(format!("mov.b32 {byte}, 0;"));
                self.line(format!("{guard}ld.{space}.u8 {byte}, [{place}];"));
                self.line(format!("setp.ne.u32 {to}, {byte}, 0;"));
            }
            Scalar::F16 => {
                let half = self.register("h");
                self.line(format!("mov.b16 {half}, 0;"));
                self.line(format!("{guard}ld.{space}.b16 {half}, [{place}];"));
                self.line(format!("cvt.f32.f16 {to}, {half};"));
            }
            _ => {
                if !guard.is_empty() {
                    let zero = Self::literal(Constant { scalar, bits: 0 });
                    self.line(format!("mov.{} {to}, {zero};", Self::held(scalar)));
                }
                self.line(format!("{guard}ld.{space}.{ty} {to}, [{place}];"));
            }
        }
    }

    fn store(&mut self, space: &str, place: &str, value: ValueID, guard: &str) {
        let scalar = self.kernel.scalar(value);
        let ty = Self::stored(scalar);
        let value = self.value(value);
        let value = match scalar {
            Scalar::Bool => self.number_of(&value),
            Scalar::F16 => self.half(&value),
            _ => value,
        };
        self.line(format!("{guard}st.{space}.{ty} [{place}], {value};"));
    }

    /// A predicate as 0 or 1.
    fn number_of(&mut self, predicate: &str) -> String {
        let number = self.register("r");
        self.line(format!("selp.b32 {number}, 1, 0, {predicate};"));
        number
    }

    /// An `f32` as the bits of the nearest half.
    fn half(&mut self, value: &str) -> String {
        let half = self.register("h");
        self.line(format!("cvt.rn.f16.f32 {half}, {value};"));
        half
    }

    fn atomic(&mut self, id: ValueID, op: &Op) {
        let scalar = self.kernel.scalar(id);
        let (Op::Atomic { place, .. } | Op::CompareExchange { place, .. }) = op else {
            unreachable!("only atomic operations come here")
        };
        let (space, place, guard) = match place {
            MemoryPlace::Buffer(address) => {
                let (place, guard) = self.place(address);
                ("global", place, guard)
            }
            MemoryPlace::Shared { id, index } => {
                ("shared", self.element(&format!("s{}", id.0), *index, scalar), String::new())
            }
        };
        let to = format!("%v{}", id.0);
        if !guard.is_empty() {
            let zero = Self::literal(Constant { scalar, bits: 0 });
            self.line(format!("mov.{} {to}, {zero};", Self::held(scalar)));
        }
        let (ty, bits) = (Self::held(scalar), Self::untyped(scalar));
        // Sums of signed numbers have the same bits, but no instruction for 64.
        let sum = if scalar.is_float() { ty } else { ["u32", "u64"][(scalar.size() == 8) as usize] };
        match op {
            Op::CompareExchange { expected, value, .. } => {
                let (expected, value) = (self.value(*expected), self.value(*value));
                self.line(format!("{guard}atom.{space}.cas.{bits} {to}, [{place}], {expected}, {value};"));
            }
            Op::Atomic { op, value, .. } => {
                let mut value = self.value(*value);
                let (name, ty) = match op {
                    AtomicOp::Load => {
                        self.line(format!("{guard}ld.volatile.{space}.{ty} {to}, [{place}];"));
                        return;
                    }
                    AtomicOp::Store => {
                        self.line(format!("{guard}st.volatile.{space}.{ty} [{place}], {value};"));
                        return;
                    }
                    AtomicOp::Sub => {
                        let negative = self.register(Self::class(scalar));
                        let signed = if scalar.is_float() { ty } else { ["s32", "s64"][(scalar.size() == 8) as usize] };
                        self.line(format!("neg.{signed} {negative}, {value};"));
                        value = negative;
                        ("add", sum)
                    }
                    AtomicOp::Add => ("add", sum),
                    AtomicOp::Min => ("min", ty),
                    AtomicOp::Max => ("max", ty),
                    AtomicOp::And => ("and", bits),
                    AtomicOp::Or => ("or", bits),
                    AtomicOp::Xor => ("xor", bits),
                    AtomicOp::Exchange => ("exch", bits),
                };
                self.line(format!("{guard}atom.{space}.{name}.{ty} {to}, [{place}], {value};"));
            }
            _ => {}
        }
    }

    // Operations.

    fn assign(&mut self, id: ValueID, op: &Op) {
        let scalar = self.kernel.scalar(id);
        let to = format!("%v{}", id.0);
        match op {
            Op::Constant(_) => {}
            Op::Atomic { .. } | Op::CompareExchange { .. } => self.atomic(id, op),
            Op::Builtin(builtin) => {
                if *builtin == Builtin::Lane {
                    self.lanes.insert(id);
                }
                self.builtin(&to, *builtin);
            }
            Op::Argument(offset) => self.load("param", &format!("args+{offset}"), &to, scalar, ""),
            Op::Load(address) => {
                let (place, guard) = self.place(address);
                self.load("global", &place, &to, scalar, &guard);
            }
            Op::LoadLocal { id, index: None } => self.copy(scalar, &to, &format!("%l{}", id.0)),
            Op::LoadLocal { id, index: Some(index) } => {
                let place = self.element(&format!("l{}", id.0), *index, scalar);
                self.load("local", &place, &to, scalar, "");
            }
            Op::LoadShared { id, index } => {
                let place = self.element(&format!("s{}", id.0), *index, scalar);
                self.load("shared", &place, &to, scalar, "");
            }
            Op::Unary(op, a) => {
                let a = self.value(*a);
                self.unary(&to, scalar, *op, &a);
            }
            Op::Binary(op, a, b) => {
                let is_side = |value: &ValueID| self.constants[value.0 as usize].is_some_and(|c| c.bits < 4);
                if *op == BinaryOp::Xor && self.lanes.contains(a) && is_side(b) {
                    self.neighbours.insert(id);
                }
                self.binary(&to, scalar, *op, *a, *b);
            }
            Op::Compare(op, a, b) => {
                let of = self.kernel.scalar(*a);
                let name = match op {
                    CompareOp::Eq => "eq",
                    // A NaN is not equal to anything.
                    CompareOp::Ne if of.is_float() => "neu",
                    CompareOp::Ne => "ne",
                    CompareOp::Lt => "lt",
                    CompareOp::Le => "le",
                    CompareOp::Gt => "gt",
                    CompareOp::Ge => "ge",
                };
                let (a, b) = (self.value(*a), self.operand(*b));
                if of == Scalar::Bool {
                    self.line(format!("xor.pred {to}, {a}, {b};"));
                    if *op == CompareOp::Eq {
                        self.line(format!("not.pred {to}, {to};"));
                    }
                } else {
                    self.line(format!("setp.{name}.{} {to}, {a}, {b};", Self::held(of)));
                }
            }
            Op::Select(condition, a, b) => {
                let (condition, a, b) = (self.operand(*condition), self.operand(*a), self.operand(*b));
                if scalar == Scalar::Bool {
                    let (yes, no, other) = (self.register("p"), self.register("p"), self.register("p"));
                    self.line(format!("and.pred {yes}, {condition}, {a};"));
                    self.line(format!("not.pred {other}, {condition};"));
                    self.line(format!("and.pred {no}, {other}, {b};"));
                    self.line(format!("or.pred {to}, {yes}, {no};"));
                } else {
                    self.line(format!("selp.{} {to}, {a}, {b}, {condition};", Self::untyped(scalar)));
                }
            }
            Op::Fma(a, b, c) => {
                let [a, b, c] = [a, b, c].map(|v| self.value(*v));
                self.line(format!("fma.rn.{} {to}, {a}, {b}, {c};", Self::held(scalar)));
            }
            Op::Cast(a) => self.cast(&to, scalar, *a),
            Op::Bitcast(a) => self.reinterpret(&to, scalar, *a),
            Op::Dot4 { signed, a, b } => {
                let (a, b) = (self.value(*a), self.value(*b));
                let ty = if *signed { "s32" } else { "u32" };
                self.line(format!("dp4a.{ty}.{ty} {to}, {a}, {b}, 0;"));
            }
            Op::Shuffle(a, lane) => {
                let is_square = self.neighbours.contains(lane);
                let (a, lane, mut mask) = (self.value(*a), self.operand(*lane), self.members());
                if is_square {
                    mask = self.square(&mask);
                }
                self.line(format!("shfl.sync.idx.b32 {to}, {a}, {lane}, {}, {mask};", Self::LANES - 1));
            }
            Op::Any(a) | Op::All(a) => {
                let name = if matches!(op, Op::Any(_)) { "any" } else { "all" };
                let (a, mask) = (self.value(*a), self.members());
                self.line(format!("vote.sync.{name}.pred {to}, {a}, {mask};"));
            }
            Op::Subgroup(..) => unreachable!("reductions are made of shuffles for this target"),
        }
    }

    /// The lanes of the subgroup, all of which take part in what it does
    /// together. The last subgroup of a workgroup may be incomplete.
    fn members(&mut self) -> String {
        let invocations = self.kernel.workgroup.iter().product::<u32>();
        if invocations.is_multiple_of(Self::LANES) {
            return "-1".to_owned();
        }
        let whole = invocations / Self::LANES * Self::LANES;
        let (index, last, mask) = (self.index(), self.register("p"), self.register("r"));
        self.line(format!("setp.ge.u32 {last}, {index}, {whole};"));
        self.line(format!("selp.b32 {mask}, {}, -1, {last};", (1u32 << (invocations - whole)) - 1));
        mask
    }

    /// Those of the members in the same square of four lanes. Every lane that a `shfl.sync`
    /// names has to get to it. Derivatives only need their square, and others may go
    /// another way: a shader may ask for them under a condition.
    fn square(&mut self, members: &str) -> String {
        let (index, first, mask) = (self.index(), self.register("r"), self.register("r"));
        self.line(format!("and.b32 {first}, {index}, 28;"));
        self.line(format!("shl.b32 {mask}, 15, {first};"));
        self.line(format!("and.b32 {mask}, {mask}, {members};"));
        mask
    }

    /// The index of the invocation in its workgroup.
    fn index(&mut self) -> String {
        let [width, height, depth] = self.kernel.workgroup;
        let index = self.register("r");
        self.line(format!("mov.u32 {index}, %tid.x;"));
        for (axis, size, below) in [("y", height, width), ("z", depth, width * height)] {
            if size > 1 {
                let at = self.register("r");
                self.line(format!("mov.u32 {at}, %tid.{axis};"));
                self.line(format!("mad.lo.u32 {index}, {at}, {below}, {index};"));
            }
        }
        index
    }

    fn builtin(&mut self, to: &str, builtin: Builtin) {
        let axis = |axis: u8| ["x", "y", "z"][axis as usize];
        let subgroups = self.kernel.workgroup.iter().product::<u32>().div_ceil(Self::LANES);
        match builtin {
            Builtin::LocalID(a) => self.line(format!("mov.u32 {to}, %tid.{};", axis(a))),
            Builtin::GroupID(a) => self.line(format!("mov.u32 {to}, %ctaid.{};", axis(a))),
            Builtin::GroupCount(a) => self.line(format!("mov.u32 {to}, %nctaid.{};", axis(a))),
            Builtin::Lane => {
                let index = self.index();
                self.line(format!("and.b32 {to}, {index}, {};", Self::LANES - 1));
            }
            Builtin::SubgroupSize => self.line(format!("mov.u32 {to}, {};", Self::LANES)),
            Builtin::SubgroupID => {
                let index = self.index();
                self.line(format!("shr.u32 {to}, {index}, {};", Self::LANES.trailing_zeros()));
            }
            Builtin::SubgroupCount => self.line(format!("mov.u32 {to}, {subgroups};")),
            Builtin::GroupsInRow => self.line(format!("mov.u32 {to}, 1;")),
            Builtin::VertexIndex | Builtin::InstanceIndex => {
                unreachable!("vertex shaders are parts of kernels for this target")
            }
        }
    }

    /// Brings a 32-bit result back to the range of a smaller integer.
    fn wrap(&mut self, to: &str, scalar: Scalar) {
        if !scalar.is_integer() || scalar.size() >= 4 {
            return;
        }
        let missing = 32 - scalar.bits();
        if scalar.is_signed() {
            self.line(format!("shl.b32 {to}, {to}, {missing};"));
            self.line(format!("shr.s32 {to}, {to}, {missing};"));
        } else {
            self.line(format!("and.b32 {to}, {to}, {};", u32::MAX >> missing));
        }
    }

    fn unary(&mut self, to: &str, scalar: Scalar, op: UnaryOp, a: &str) {
        let (ty, bits) = (Self::held(scalar), Self::untyped(scalar));
        let signed = if scalar.is_float() { ty } else { ["s32", "s64"][(scalar.size() == 8) as usize] };
        match op {
            UnaryOp::Neg => {
                self.line(format!("neg.{signed} {to}, {a};"));
                self.wrap(to, scalar);
            }
            UnaryOp::Not => {
                self.line(format!("not.{bits} {to}, {a};"));
                self.wrap(to, scalar);
            }
            UnaryOp::Abs if scalar.is_float() || scalar.is_signed() => {
                self.line(format!("abs.{ty} {to}, {a};"));
                self.wrap(to, scalar);
            }
            UnaryOp::Abs => self.line(format!("mov.{bits} {to}, {a};")),
            UnaryOp::Floor => self.line(format!("cvt.rmi.{ty}.{ty} {to}, {a};")),
            UnaryOp::Ceil => self.line(format!("cvt.rpi.{ty}.{ty} {to}, {a};")),
            UnaryOp::Round => self.line(format!("cvt.rni.{ty}.{ty} {to}, {a};")),
            UnaryOp::Trunc => self.line(format!("cvt.rzi.{ty}.{ty} {to}, {a};")),
            UnaryOp::Sqrt => self.line(format!("sqrt.rn.{ty} {to}, {a};")),
            UnaryOp::Rsqrt if scalar == Scalar::F64 => {
                self.line(format!("sqrt.rn.f64 {to}, {a};"));
                self.line(format!("rcp.rn.f64 {to}, {to};"));
            }
            UnaryOp::Rsqrt => self.line(format!("rsqrt.approx.f32 {to}, {a};")),
            UnaryOp::CountOnes => self.line(format!("popc.b32 {to}, {a};")),
            UnaryOp::LeadingZeros => self.line(format!("clz.b32 {to}, {a};")),
            UnaryOp::TrailingZeros => {
                let reversed = self.register("r");
                self.line(format!("brev.b32 {reversed}, {a};"));
                self.line(format!("clz.b32 {to}, {reversed};"));
            }
            UnaryOp::ReverseBits => self.line(format!("brev.b32 {to}, {a};")),
            UnaryOp::Exp
            | UnaryOp::Exp2
            | UnaryOp::Ln
            | UnaryOp::Log2
            | UnaryOp::Sin
            | UnaryOp::Cos
            | UnaryOp::Tanh => unreachable!("this target uses Mibri's own functions"),
            UnaryOp::DerivativeX | UnaryOp::DerivativeY => {
                unreachable!("derivatives of kernels are made of shuffles")
            }
        }
    }

    fn binary(&mut self, to: &str, scalar: Scalar, op: BinaryOp, a: ValueID, b: ValueID) {
        let (ty, bits, float) = (Self::held(scalar), Self::untyped(scalar), scalar.is_float());
        let (a, mut b) = (self.value(a), self.operand(b));
        if matches!(op, BinaryOp::Shl | BinaryOp::Shr) && scalar.size() == 8 {
            // Amounts are always 32-bit numbers.
            if b.starts_with('%') {
                let amount = self.register("r");
                self.line(format!("cvt.u32.u64 {amount}, {b};"));
                b = amount;
            } else {
                b = b.trim_end_matches('U').to_owned();
            }
        }
        let instruction = match op {
            // With a rounding mode nothing is contracted.
            BinaryOp::Add if float => format!("add.rn.{ty}"),
            BinaryOp::Sub if float => format!("sub.rn.{ty}"),
            BinaryOp::Mul if float => format!("mul.rn.{ty}"),
            BinaryOp::Div if float => format!("div.rn.{ty}"),
            BinaryOp::Add => format!("add.{ty}"),
            BinaryOp::Sub => format!("sub.{ty}"),
            BinaryOp::Mul => format!("mul.lo.{ty}"),
            BinaryOp::Div => format!("div.{ty}"),
            BinaryOp::Rem if !float => format!("rem.{ty}"),
            BinaryOp::Min => format!("min.{ty}"),
            BinaryOp::Max => format!("max.{ty}"),
            BinaryOp::And => format!("and.{bits}"),
            BinaryOp::Or => format!("or.{bits}"),
            BinaryOp::Xor => format!("xor.{bits}"),
            BinaryOp::Shl => format!("shl.{bits}"),
            BinaryOp::Shr => format!("shr.{ty}"),
            BinaryOp::MulHigh => format!("mul.hi.{ty}"),
            BinaryOp::Rem | BinaryOp::Atan2 => unreachable!("this target uses Mibri's own functions"),
        };
        self.line(format!("{instruction} {to}, {a}, {b};"));
        // The others stay in the range of their operands. (The minimum divided
        // by -1 does not, but the builder makes a negation of it.)
        if matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Shl) {
            self.wrap(to, scalar);
        }
    }

    fn cast(&mut self, to: &str, scalar: Scalar, a: ValueID) {
        let from = self.kernel.scalar(a);
        let mut a = self.value(a);
        if from == Scalar::F16 {
            // It may have more digits until now.
            let (half, rounded) = (self.half(&a), self.register("f"));
            self.line(format!("cvt.f32.f16 {rounded}, {half};"));
            a = rounded;
        }
        let (ty, of) = (Self::held(scalar), Self::held(from));
        match (from.is_float(), scalar.is_float()) {
            _ if from == Scalar::Bool => {
                let number = self.number_of(&a);
                match scalar.is_float() {
                    true => self.line(format!("cvt.rn.{ty}.u32 {to}, {number};")),
                    false if scalar.size() == 8 => self.line(format!("cvt.u64.u32 {to}, {number};")),
                    false => self.line(format!("mov.b32 {to}, {number};")),
                }
            }
            (true, true) => {
                match (from, scalar) {
                    (Scalar::F64, Scalar::F64) => self.line(format!("mov.f64 {to}, {a};")),
                    (Scalar::F64, _) => self.line(format!("cvt.rn.f32.f64 {to}, {a};")),
                    (_, Scalar::F64) => self.line(format!("cvt.f64.f32 {to}, {a};")),
                    _ => self.line(format!("mov.f32 {to}, {a};")),
                }
                self.round_to_half(to, scalar);
            }
            (false, true) => {
                self.line(format!("cvt.rn.{ty}.{of} {to}, {a};"));
                self.round_to_half(to, scalar);
            }
            (true, false) => {
                // Small types are reached through the numbers of 32 bits.
                let wide = if scalar.size() < 4 { "s32" } else { ty };
                let zero = if scalar.size() == 8 { "0U" } else { "0" };
                let (number, converted) = (self.register("p"), self.register(Self::class(scalar)));
                self.line(format!("cvt.rzi.{wide}.{of} {converted}, {a};"));
                self.line(format!("setp.num.{of} {number}, {a}, {a};"));
                self.line(format!("selp.{} {to}, {converted}, {zero}, {number};", Self::untyped(scalar)));
                if scalar.size() < 4 {
                    let (low, high) = if scalar.is_signed() {
                        (-(1i64 << (scalar.bits() - 1)), (1i64 << (scalar.bits() - 1)) - 1)
                    } else {
                        (0, (1i64 << scalar.bits()) - 1)
                    };
                    self.line(format!("max.s32 {to}, {to}, {low};"));
                    self.line(format!("min.s32 {to}, {to}, {high};"));
                }
            }
            (false, false) => match (from.size() == 8, scalar.size() == 8) {
                (false, true) if from.is_signed() => self.line(format!("cvt.s64.s32 {to}, {a};")),
                (false, true) => self.line(format!("cvt.u64.u32 {to}, {a};")),
                (true, true) => self.line(format!("mov.b64 {to}, {a};")),
                (true, false) => {
                    self.line(format!("cvt.u32.u64 {to}, {a};"));
                    self.wrap(to, scalar);
                }
                (false, false) => {
                    self.line(format!("mov.b32 {to}, {a};"));
                    self.wrap(to, scalar);
                }
            },
        }
    }

    fn round_to_half(&mut self, to: &str, scalar: Scalar) {
        if scalar == Scalar::F16 {
            let half = self.half(to);
            self.line(format!("cvt.f32.f16 {to}, {half};"));
        }
    }

    fn reinterpret(&mut self, to: &str, scalar: Scalar, a: ValueID) {
        let from = self.kernel.scalar(a);
        let a = self.value(a);
        match (from, scalar) {
            (Scalar::F16, Scalar::F16) => self.line(format!("mov.f32 {to}, {a};")),
            (Scalar::F16, _) => {
                let half = self.half(&a);
                self.line(format!("cvt.u32.u16 {to}, {half};"));
                self.wrap(to, scalar);
            }
            (_, Scalar::F16) => {
                let half = self.register("h");
                self.line(format!("cvt.u16.u32 {half}, {a};"));
                self.line(format!("cvt.f32.f16 {to}, {half};"));
            }
            _ => {
                self.line(format!("mov.{} {to}, {a};", Self::untyped(scalar)));
                self.wrap(to, scalar);
            }
        }
    }
}
