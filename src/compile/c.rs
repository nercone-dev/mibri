//! Source code in the Metal Shading Language and in HIP's C++, which differ in
//! names more than in structure.

use crate::ir::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    Metal,
    HIP,
}

/// Writes one kernel or shader.
pub struct CWriter<'a> {
    dialect: Dialect,
    kernel: &'a Kernel,
    constants: Vec<Option<Constant>>,
    out: String,
    indent: usize,
}

impl<'a> CWriter<'a> {
    /// The name every program's entry point has.
    pub const ENTRY: &'static str = "mibri_main";

    /// Definitions the written code uses.
    pub fn prelude(dialect: Dialect) -> &'static str {
        match dialect {
            Dialect::Metal => include_str!("prelude.metal"),
            Dialect::HIP => include_str!("prelude.hip"),
        }
    }

    /// Definitions for kernels with [tensors](Self::has_tensors), which come
    /// before the others.
    pub fn tensor_prelude() -> &'static str {
        include_str!("tensors.metal")
    }

    /// Whether the kernel uses matrix units that Metal calls tensor operations:
    /// all tiles but those of 8 x 8 elements, which are SIMD-group matrices.
    pub fn has_tensors(kernel: &Kernel) -> bool {
        kernel.tiles.iter().any(Self::is_tensor)
    }

    fn is_tensor(tile: &Tile) -> bool {
        [tile.shape.rows, tile.shape.inner, tile.shape.columns] != [8; 3]
    }

    /// The function with everything it needs. Shaders are named by their
    /// stage, so that both fit into one library.
    pub fn write(dialect: Dialect, kernel: &'a Kernel) -> String {
        let mut writer = Self { dialect, kernel, constants: kernel.constants(), out: String::new(), indent: 0 };
        match (dialect, kernel.stage) {
            (Dialect::HIP, _) => writer.hip_kernel(),
            (Dialect::Metal, Stage::Compute) => writer.metal_kernel(),
            (Dialect::Metal, Stage::Vertex) => writer.metal_vertex(),
            (Dialect::Metal, Stage::Fragment) => writer.metal_fragment(),
        }
        writer.out
    }

    fn line(&mut self, text: impl AsRef<str>) {
        for _ in 0..self.indent {
            self.out.push_str("  ");
        }
        self.out.push_str(text.as_ref());
        self.out.push('\n');
    }

    fn open(&mut self, text: impl AsRef<str>) {
        self.line(text);
        self.indent += 1;
    }

    fn close(&mut self, text: &str) {
        self.indent -= 1;
        self.line(text);
    }

    fn metal(&self) -> bool {
        self.dialect == Dialect::Metal
    }

    fn type_name(&self, scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool => "bool",
            Scalar::I8 if self.metal() => "char",
            Scalar::I8 => "signed char",
            Scalar::U8 => "uchar",
            Scalar::I16 => "short",
            Scalar::U16 => "ushort",
            Scalar::I32 => "int",
            Scalar::U32 => "uint",
            Scalar::I64 if self.metal() => "long",
            // (On Windows a `long` has 32 bits, also on the device.)
            Scalar::I64 => "mibri_long",
            Scalar::U64 if self.metal() => "ulong",
            Scalar::U64 => "mibri_ulong",
            Scalar::F16 if self.metal() => "half",
            Scalar::F16 => "mibri_half",
            Scalar::F32 => "float",
            Scalar::F64 => "double",
        }
    }

    fn literal(&self, constant: Constant) -> String {
        let name = self.type_name(constant.scalar);
        let long = if self.metal() { "l" } else { "ll" };
        if let Some(value) = constant.as_f64() {
            if value.is_finite() {
                return match constant.scalar {
                    Scalar::F32 => format!("{:?}f", f32::from_bits(constant.bits as u32)),
                    Scalar::F64 => format!("{value:?}"),
                    _ => format!("{name}({value:?}f)"),
                };
            }
            let bits = match constant.scalar {
                Scalar::F16 => format!("ushort({:#x})", constant.bits),
                Scalar::F32 => format!("{:#x}u", constant.bits),
                _ => format!("{:#x}u{long}", constant.bits),
            };
            return self.bitcast(constant.scalar, &bits);
        }
        match constant.scalar {
            Scalar::Bool => (constant.bits == 1).to_string(),
            Scalar::U32 => format!("{}u", constant.bits),
            Scalar::U64 => format!("{}u{long}", constant.bits),
            Scalar::I32 if constant.bits as i32 == i32::MIN => "(-2147483647 - 1)".to_owned(),
            Scalar::I32 => format!("({})", constant.bits as i32),
            Scalar::I64 if constant.bits as i64 == i64::MIN => format!("(-9223372036854775807{long} - 1{long})"),
            Scalar::I64 => format!("({}{long})", constant.bits as i64),
            _ => format!("(({name}){})", constant.bits as i64),
        }
    }

    fn bitcast(&self, to: Scalar, value: &str) -> String {
        let name = self.type_name(to);
        if self.metal() { format!("as_type<{name}>({value})") } else { format!("__builtin_bit_cast({name}, {value})") }
    }

    fn value(&self, id: ValueID) -> String {
        match self.constants[id.0 as usize] {
            Some(constant) => self.literal(constant),
            None => format!("v{}", id.0),
        }
    }

    fn device(&self) -> &'static str {
        if self.metal() { "device " } else { "" }
    }

    /// A pointer to the element an address names.
    fn pointer(&self, address: &Address, scalar: Scalar) -> String {
        self.pointer_to(address, self.value(address.index), scalar)
    }

    /// A pointer to the element `index` in place of the address's own.
    fn pointer_to(&self, address: &Address, index: String, scalar: Scalar) -> String {
        let (space, name, wide) = (self.device(), self.type_name(scalar), self.type_name(Scalar::U64));
        let root = match address.root {
            Root::Parameter(index) => format!("p{index}"),
            Root::Pointer(pointer) => format!("({space}uchar*){}", self.value(pointer)),
        };
        // The start of a part is added first: it is mostly the same in all lanes,
        // and the hardware can add an index of 32 bits by itself.
        let root = match address.base {
            Some(base) => format!("(({space}uchar*)({root}) + {} * {})", self.value(base), address.stride),
            None => root,
        };
        if address.stride == scalar.size() && address.offset == 0 {
            return format!("(({space}{name}*)({root}) + {index})");
        }
        if address.stride.is_multiple_of(scalar.size()) && address.offset.is_multiple_of(scalar.size()) {
            let (stride, offset) = (address.stride / scalar.size(), address.offset / scalar.size());
            return format!("(({space}{name}*)({root}) + (({wide}){index} * {stride} + {offset}))");
        }
        format!("({space}{name}*)(({root}) + (({wide}){index} * {} + {}))", address.stride, address.offset)
    }

    fn inside(&self, address: &Address) -> Option<String> {
        address.bound.map(|bound| format!("{} < {}", self.value(address.index), self.value(bound)))
    }

    fn argument(&self, offset: u32, scalar: Scalar) -> String {
        let name = self.type_name(scalar);
        if self.metal() {
            format!("*(constant {name}*)(args + {offset})")
        } else {
            format!("*(const {name}*)(args.bytes + {offset})")
        }
    }

    /// Declares what the body refers to.
    fn declarations(&mut self) {
        for (index, parameter) in self.kernel.parameters.iter().enumerate() {
            if let Parameter::Buffer { offset, .. } = parameter {
                if self.metal() {
                    self.line(format!("device uchar* p{index} = *(device uchar* constant*)(args + {offset});"));
                } else {
                    self.line(format!("uchar* p{index} = *(uchar* const*)(args.bytes + {offset});"));
                }
            }
        }
        for (index, local) in self.kernel.locals.iter().enumerate() {
            let name = self.type_name(local.scalar);
            match local.length {
                Some(length) => self.line(format!("{name} l{index}[{length}];")),
                None => self.line(format!("{name} l{index} = 0;")),
            }
        }
        for (index, shared) in self.kernel.shared.iter().enumerate() {
            let space = if self.metal() { "threadgroup" } else { "__shared__" };
            let align = if self.metal() { "" } else { " __attribute__((aligned(16)))" };
            // Memory that nobody wrote to may hold what is no `bool`.
            let held = if shared.scalar == Scalar::Bool { Scalar::U8 } else { shared.scalar };
            let (name, length) = (self.type_name(held), shared.length);
            self.line(format!("{space} {name} s{index}[{length}]{align};"));
        }
        for (index, tile) in self.kernel.tiles.iter().enumerate() {
            let name = self.tile_type(tile);
            if self.metal() && Self::is_tensor(tile) {
                let part = match tile.role {
                    TileUse::A => "Left",
                    TileUse::B => "Right",
                    TileUse::Accumulator => "Sum",
                };
                self.line(format!("{name}::{part} t{index};"));
                continue;
            }
            self.line(format!("{name} t{index};"));
        }
    }

    fn tile_type(&self, tile: &Tile) -> String {
        if self.metal() && Self::is_tensor(tile) {
            let TileShape { rows, inner, columns, a, b, accumulator } = tile.shape;
            // `char` is a type of its own beside the signed one.
            let name = |scalar| if scalar == Scalar::I8 { "int8_t" } else { self.type_name(scalar) };
            let [a, b] = [a, b].map(name);
            // Sums of integers wrap around, so their sign is of no matter.
            let sum = if accumulator == Scalar::U32 { "int" } else { self.type_name(accumulator) };
            format!("mibri_product<{a}, {b}, {sum}, {rows}, {inner}, {columns}>")
        } else if self.metal() {
            format!("simdgroup_{}{}x{}", self.type_name(tile.scalar()), tile.columns(), tile.rows())
        } else {
            let name = if tile.role == TileUse::Accumulator { "mibri_accumulator" } else { "mibri_tile" };
            format!("{name}<{}>", self.type_name(tile.scalar()))
        }
    }

    fn body(&mut self) {
        let kernel = self.kernel;
        self.block(&kernel.body);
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
            Statement::Texture(ids, op) => self.texture(ids, op),
            Statement::StoreTexture { texture, at, value } => {
                let [x, y] = at.map(|v| self.value(v));
                let [r, g, b, a] = value.map(|v| self.value(v));
                let texture = self.value(*texture);
                let texture = format!("mibri_find<MibriStorage>(textures, {texture}).texture");
                self.line(format!("{texture}.write(float4({r}, {g}, {b}, {a}), uint2({x}, {y}));"));
            }
            Statement::Store { address, value } => {
                let pointer = self.pointer(address, self.kernel.scalar(*value));
                let store = format!("*{pointer} = {};", self.value(*value));
                match self.inside(address) {
                    Some(inside) => self.line(format!("if ({inside}) {store}")),
                    None => self.line(store),
                }
            }
            Statement::StoreLocal { id, index, value } => {
                let value = self.value(*value);
                match index {
                    Some(index) => self.line(format!("l{}[{}] = {value};", id.0, self.value(*index))),
                    None => self.line(format!("l{} = {value};", id.0)),
                }
            }
            Statement::StoreShared { id, index, value } => {
                self.line(format!("s{}[{}] = {};", id.0, self.value(*index), self.value(*value)));
            }
            Statement::If { condition, then, otherwise } => {
                self.open(format!("if ({}) {{", self.value(*condition)));
                self.block(then);
                if !otherwise.is_empty() {
                    self.close("} else {");
                    self.indent += 1;
                    self.block(otherwise);
                }
                self.close("}");
            }
            Statement::For { index, start, end, body } => {
                let (name, i) = (self.type_name(self.kernel.scalar(*index)), self.value(*index));
                let (start, end) = (self.value(*start), self.value(*end));
                self.open(format!("for ({name} {i} = {start}; {i} < {end}; ++{i}) {{"));
                self.block(body);
                self.close("}");
            }
            Statement::While { head, condition, body } => {
                self.open("while (true) {");
                // C++ lets compilers believe that loops end, and take what ends
                // them for true: also that an index is inside of its buffer. It
                // makes an exception for loops with atomic operations and
                // fences. This one orders nothing. (HIP's compiler is told not
                // to believe it.)
                if self.metal() {
                    self.line("atomic_thread_fence(mem_flags::mem_none, memory_order_relaxed, thread_scope_thread);");
                }
                self.block(head);
                if self.constants[condition.0 as usize].is_none_or(|c| c.bits == 0) {
                    self.line(format!("if (!{}) break;", self.value(*condition)));
                }
                self.block(body);
                self.close("}");
            }
            Statement::Break => self.line("break;"),
            Statement::Continue => self.line("continue;"),
            Statement::Return => self.line("return;"),
            Statement::Discard => self.line("discard_fragment();"),
            Statement::Barrier if self.metal() => self.line(
                "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device | mem_flags::mem_texture);",
            ),
            Statement::Barrier => self.line("__syncthreads();"),
            Statement::TileZero(id) => {
                let tile = self.kernel.tiles[id.0 as usize];
                if self.metal() && Self::is_tensor(&tile) {
                    self.line(format!("mibri_clear(t{});", id.0));
                } else if self.metal() {
                    let name = self.type_name(tile.scalar());
                    self.line(format!(
                        "t{} = make_filled_simdgroup_matrix<{name}, {}, {}>(0);",
                        id.0,
                        tile.columns(),
                        tile.rows()
                    ));
                } else {
                    self.line(format!("t{}.clear();", id.0));
                }
            }
            Statement::TileLoad { tile, place, stride, transposed } => {
                let name = if self.metal() { "simdgroup_load" } else { "load" };
                self.move_tile(name, *tile, place, *stride, *transposed);
            }
            Statement::TileStore { tile, place, stride, transposed } => {
                let name = if self.metal() { "simdgroup_store" } else { "store" };
                self.move_tile(name, *tile, place, *stride, *transposed);
            }
            Statement::TileMultiply { accumulator, a, b } => {
                let tile = self.kernel.tiles[accumulator.0 as usize];
                let (c, a, b) = (accumulator.0, a.0, b.0);
                if self.metal() && Self::is_tensor(&tile) {
                    self.line(format!("{}::add(t{a}, t{b}, t{c});", self.tile_type(&tile)));
                } else if self.metal() {
                    self.line(format!("simdgroup_multiply_accumulate(t{c}, t{a}, t{b}, t{c});"));
                } else {
                    self.line(format!("t{c}.add_product(t{a}, t{b});"));
                }
            }
        }
    }

    fn move_tile(&mut self, name: &str, id: TileID, place: &MemoryPlace, stride: ValueID, transposed: bool) {
        let tile = self.kernel.tiles[id.0 as usize];
        let pointer = match place {
            MemoryPlace::Buffer(address) => self.pointer(address, tile.scalar()),
            MemoryPlace::Shared { id, index } => format!("(s{} + {})", id.0, self.value(*index)),
        };
        let (id, stride) = (id.0, self.value(stride));
        if self.metal() && Self::is_tensor(&tile) {
            let name = name.trim_start_matches("simdgroup");
            self.line(format!("mibri{name}<{transposed}>(t{id}, {pointer}, {stride});"));
        } else if self.metal() {
            self.line(format!("{name}(t{id}, {pointer}, {stride}, ulong2(0), {transposed});"));
        } else {
            // The matrix unit holds rows of `a`, but columns of the others.
            let along = (tile.role == TileUse::A) != transposed;
            self.line(format!("t{id}.{name}<{along}>({pointer}, {stride});"));
        }
    }

    fn assign(&mut self, id: ValueID, op: &Op) {
        let scalar = self.kernel.scalar(id);
        let name = self.type_name(scalar);
        match op {
            Op::Atomic { op, place, value } => {
                let operation = self.atomic(*op, place, scalar, *value);
                self.guarded_atomic(id, scalar, place, &operation);
            }
            Op::CompareExchange { place, expected, value } => {
                let (space, pointer) = self.atomic_pointer(place, scalar);
                let (expected, value) = (self.value(*expected), self.value(*value));
                let operation = if self.metal() {
                    format!("mibri_compare_exchange(({space} atomic_{name}*){pointer}, {expected}, {value})")
                } else {
                    format!("mibri_compare_exchange({pointer}, {expected}, {value})")
                };
                self.guarded_atomic(id, scalar, place, &operation);
            }
            Op::Load(address) => {
                match self.inside(address) {
                    // Without a branch, so that loads need not wait for each
                    // other: outside, element 0 is read and not used.
                    Some(inside) => {
                        let (id, index) = (id.0, self.value(address.index));
                        self.line(format!("const bool i{id} = {inside};"));
                        let pointer = self.pointer_to(address, format!("(i{id} ? {index} : 0u)"), scalar);
                        self.line(format!("const {name} x{id} = *{pointer};"));
                        self.line(format!("const {name} v{id} = i{id} ? x{id} : ({name})0;"));
                    }
                    None => {
                        let pointer = self.pointer(address, scalar);
                        self.line(format!("const {name} v{} = *{pointer};", id.0));
                    }
                }
            }
            _ => {
                let expression = self.expression(scalar, op);
                self.line(format!("const {name} v{} = {expression};", id.0));
            }
        }
    }

    fn guarded_atomic(&mut self, id: ValueID, scalar: Scalar, place: &MemoryPlace, operation: &str) {
        let name = self.type_name(scalar);
        let inside = match place {
            MemoryPlace::Buffer(address) => self.inside(address),
            MemoryPlace::Shared { .. } => None,
        };
        match inside {
            Some(inside) => {
                self.line(format!("{name} v{} = 0;", id.0));
                self.line(format!("if ({inside}) v{} = {operation};", id.0));
            }
            None => self.line(format!("const {name} v{} = {operation};", id.0)),
        }
    }

    fn atomic_pointer(&self, place: &MemoryPlace, scalar: Scalar) -> (&'static str, String) {
        match place {
            MemoryPlace::Buffer(address) => ("device", self.pointer(address, scalar)),
            MemoryPlace::Shared { id, index } => ("threadgroup", format!("(s{} + {})", id.0, self.value(*index))),
        }
    }

    fn atomic(&self, op: AtomicOp, place: &MemoryPlace, scalar: Scalar, value: ValueID) -> String {
        let (space, pointer) = self.atomic_pointer(place, scalar);
        let value = self.value(value);
        let name = match op {
            AtomicOp::Load => "load",
            AtomicOp::Store => "store",
            AtomicOp::Add => "fetch_add",
            AtomicOp::Sub => "fetch_sub",
            AtomicOp::Min => "fetch_min",
            AtomicOp::Max => "fetch_max",
            AtomicOp::And => "fetch_and",
            AtomicOp::Or => "fetch_or",
            AtomicOp::Xor => "fetch_xor",
            AtomicOp::Exchange => "exchange",
        };
        if self.metal() {
            let pointer = format!("({space} atomic_{}*){pointer}", self.type_name(scalar));
            return match op {
                AtomicOp::Load => format!("atomic_load_explicit({pointer}, memory_order_relaxed)"),
                AtomicOp::Store => {
                    format!("(atomic_store_explicit({pointer}, {value}, memory_order_relaxed), {value})")
                }
                _ => format!("atomic_{name}_explicit({pointer}, {value}, memory_order_relaxed)"),
            };
        }
        let order = "__ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT";
        match op {
            AtomicOp::Load => format!("__hip_atomic_load({pointer}, {order})"),
            AtomicOp::Store => format!("(__hip_atomic_store({pointer}, {value}, {order}), {value})"),
            _ => format!("__hip_atomic_{name}({pointer}, {value}, {order})"),
        }
    }

    /// Calls a function of the standard library, in `float` for `half`, which
    /// HIP's library does not take.
    fn function(&self, scalar: Scalar, name: &str, arguments: &[String]) -> String {
        if self.metal() {
            return format!("{name}({})", arguments.join(", "));
        }
        let name = match name {
            "rsqrt" if scalar != Scalar::F64 => "rsqrtf".to_owned(),
            name if scalar == Scalar::F64 => name.to_owned(),
            name => format!("{name}f"),
        };
        if scalar == Scalar::F16 {
            let arguments: Vec<_> = arguments.iter().map(|a| format!("(float){a}")).collect();
            return format!("(mibri_half){name}({})", arguments.join(", "));
        }
        format!("{name}({})", arguments.join(", "))
    }

    fn expression(&self, scalar: Scalar, op: &Op) -> String {
        let name = self.type_name(scalar);
        match op {
            Op::Constant(constant) => self.literal(*constant),
            Op::Builtin(builtin) => self.builtin(*builtin).to_owned(),
            Op::Argument(offset) => self.argument(*offset, scalar),
            Op::AddressOf(index) => format!("({})p{index}", self.type_name(Scalar::U64)),
            Op::Unary(op, a) => self.unary(scalar, *op, &self.value(*a)),
            Op::Binary(op, a, b) => self.binary(scalar, *op, &self.value(*a), &self.value(*b)),
            Op::Compare(op, a, b) => {
                let symbol = match op {
                    CompareOp::Eq => "==",
                    CompareOp::Ne => "!=",
                    CompareOp::Lt => "<",
                    CompareOp::Le => "<=",
                    CompareOp::Gt => ">",
                    CompareOp::Ge => ">=",
                };
                format!("{} {symbol} {}", self.value(*a), self.value(*b))
            }
            Op::Select(c, a, b) => format!("{} ? {} : {}", self.value(*c), self.value(*a), self.value(*b)),
            Op::Fma(a, b, c) => {
                let (a, b, c) = (self.value(*a), self.value(*b), self.value(*c));
                let function = match (self.dialect, scalar) {
                    (Dialect::Metal, _) => "fma",
                    (_, Scalar::F16) => "__builtin_fmaf16",
                    (_, Scalar::F64) => "__builtin_fma",
                    _ => "__builtin_fmaf",
                };
                format!("{function}({a}, {b}, {c})")
            }
            Op::Cast(a) => {
                let from = self.kernel.scalar(*a);
                if from.is_float() && scalar.is_integer() {
                    format!("mibri_saturate<{name}>({})", self.value(*a))
                } else if self.metal() && from == Scalar::F32 && scalar == Scalar::F16 {
                    format!("mibri_narrow({})", self.value(*a))
                } else {
                    format!("({name}){}", self.value(*a))
                }
            }
            Op::Bitcast(a) => self.bitcast(scalar, &self.value(*a)),
            Op::Dot4 { signed, a, b } => {
                let function = if *signed { "mibri_dot4_signed" } else { "mibri_dot4_unsigned" };
                format!("{function}({}, {})", self.value(*a), self.value(*b))
            }
            Op::LoadLocal { id, index: None } => format!("l{}", id.0),
            Op::LoadLocal { id, index: Some(index) } => format!("l{}[{}]", id.0, self.value(*index)),
            Op::LoadShared { id, index } if scalar == Scalar::Bool => {
                format!("s{}[{}] != 0", id.0, self.value(*index))
            }
            Op::LoadShared { id, index } => format!("s{}[{}]", id.0, self.value(*index)),
            Op::Subgroup(op, a) => {
                let function = match op {
                    SubgroupOp::Add => "simd_sum",
                    SubgroupOp::Mul => "simd_product",
                    SubgroupOp::Min => "simd_min",
                    SubgroupOp::Max => "simd_max",
                    SubgroupOp::And => "simd_and",
                    SubgroupOp::Or => "simd_or",
                    SubgroupOp::Xor => "simd_xor",
                    SubgroupOp::ExclusiveAdd => "simd_prefix_exclusive_sum",
                    SubgroupOp::InclusiveAdd => "simd_prefix_inclusive_sum",
                };
                // The empty sum of the first lane is zero, not its negative.
                let zero = if *op == SubgroupOp::ExclusiveAdd && scalar.is_float() { " + 0" } else { "" };
                format!("{function}({}){zero}", self.value(*a))
            }
            Op::Shuffle(a, lane) if self.metal() => {
                format!("simd_shuffle({}, (ushort){})", self.value(*a), self.value(*lane))
            }
            // One lane for all, which the hardware reads at once. The other way
            // goes through the memory of the workgroup.
            Op::Shuffle(a, lane) if self.constants[lane.0 as usize].is_some() => {
                let word = self.bitcast(Scalar::I32, &self.value(*a));
                self.bitcast(scalar, &format!("__builtin_amdgcn_readlane({word}, {} % MIBRI_LANES)", self.value(*lane)))
            }
            Op::Shuffle(a, lane) => {
                let word = self.bitcast(Scalar::I32, &self.value(*a));
                self.bitcast(scalar, &format!("__shfl({word}, (int){})", self.value(*lane)))
            }
            Op::Any(a) if self.metal() => format!("simd_any({})", self.value(*a)),
            Op::All(a) if self.metal() => format!("simd_all({})", self.value(*a)),
            Op::Any(a) => format!("__ballot({}) != 0", self.value(*a)),
            Op::All(a) => format!("__ballot(!{}) == 0", self.value(*a)),
            Op::Load(_) | Op::Atomic { .. } | Op::CompareExchange { .. } => {
                unreachable!("these are statements of their own")
            }
        }
    }

    fn builtin(&self, builtin: Builtin) -> &'static str {
        if self.metal() {
            return match builtin {
                Builtin::LocalID(0) => "local_id.x",
                Builtin::LocalID(1) => "local_id.y",
                Builtin::LocalID(_) => "local_id.z",
                Builtin::GroupID(0) => "group_id.x",
                Builtin::GroupID(1) => "group_id.y",
                Builtin::GroupID(_) => "group_id.z",
                Builtin::GroupCount(0) => "group_count.x",
                Builtin::GroupCount(1) => "group_count.y",
                Builtin::GroupCount(_) => "group_count.z",
                Builtin::Lane => "lane",
                Builtin::SubgroupSize => "subgroup_size",
                Builtin::SubgroupID => "subgroup_id",
                Builtin::SubgroupCount => "subgroup_count",
                Builtin::VertexIndex => "vertex_index",
                Builtin::InstanceIndex => "instance_index",
            };
        }
        match builtin {
            Builtin::LocalID(0) => "threadIdx.x",
            Builtin::LocalID(1) => "threadIdx.y",
            Builtin::LocalID(_) => "threadIdx.z",
            Builtin::GroupID(0) => "blockIdx.x",
            Builtin::GroupID(1) => "blockIdx.y",
            Builtin::GroupID(_) => "blockIdx.z",
            Builtin::GroupCount(0) => "gridDim.x",
            Builtin::GroupCount(1) => "gridDim.y",
            Builtin::GroupCount(_) => "gridDim.z",
            Builtin::Lane => "mibri_lane()",
            Builtin::SubgroupSize => "MIBRI_LANES",
            Builtin::SubgroupID => "mibri_local_index() / MIBRI_LANES",
            Builtin::SubgroupCount => "(blockDim.x * blockDim.y * blockDim.z + MIBRI_LANES - 1) / MIBRI_LANES",
            Builtin::VertexIndex | Builtin::InstanceIndex => "0",
        }
    }

    fn unary(&self, scalar: Scalar, op: UnaryOp, a: &str) -> String {
        let name = self.type_name(scalar);
        let call = |function: &str| self.function(scalar, function, &[a.to_owned()]);
        match op {
            UnaryOp::Neg if scalar.is_integer() => {
                format!("({name})(({})0 - ({0}){a})", self.type_name(scalar.unsigned()))
            }
            UnaryOp::Neg => format!("-({a})"),
            UnaryOp::Not if scalar == Scalar::Bool => format!("!{a}"),
            UnaryOp::Not => format!("({name})~{a}"),
            UnaryOp::Abs if scalar.is_signed() => {
                let negative = self.unary(scalar, UnaryOp::Neg, a);
                format!("{a} < 0 ? {negative} : {a}")
            }
            UnaryOp::Abs if scalar.is_integer() => a.to_owned(),
            UnaryOp::Abs => call("fabs"),
            UnaryOp::Floor => call("floor"),
            UnaryOp::Ceil => call("ceil"),
            UnaryOp::Round => call("rint"),
            UnaryOp::Trunc => call("trunc"),
            UnaryOp::Sqrt => call("sqrt"),
            UnaryOp::Rsqrt => call("rsqrt"),
            UnaryOp::Exp => call("exp"),
            UnaryOp::Exp2 => call("exp2"),
            UnaryOp::Ln => call("log"),
            UnaryOp::Log2 => call("log2"),
            UnaryOp::Sin => call("sin"),
            UnaryOp::Cos => call("cos"),
            UnaryOp::Tanh => call("tanh"),
            UnaryOp::CountOnes => format!("mibri_count_ones({a})"),
            UnaryOp::LeadingZeros => format!("mibri_leading_zeros({a})"),
            UnaryOp::TrailingZeros => format!("mibri_trailing_zeros({a})"),
            UnaryOp::ReverseBits => format!("mibri_reverse_bits({a})"),
            UnaryOp::DerivativeX => format!("dfdx({a})"),
            UnaryOp::DerivativeY => format!("dfdy({a})"),
        }
    }

    fn binary(&self, scalar: Scalar, op: BinaryOp, a: &str, b: &str) -> String {
        let name = self.type_name(scalar);
        // Signed overflow is undefined in C; ours wraps, as unsigned does.
        let wrapping = |symbol: &str| {
            let unsigned = self.type_name(scalar.unsigned());
            format!("({name})(({unsigned}){a} {symbol} ({unsigned}){b})")
        };
        let plain = |symbol: &str| match scalar.size() {
            // C computes with small integers as `int`.
            1 | 2 if scalar.is_integer() => format!("({name})({a} {symbol} {b})"),
            _ => format!("{a} {symbol} {b}"),
        };
        let call = |function: &str| self.function(scalar, function, &[a.to_owned(), b.to_owned()]);
        match op {
            BinaryOp::Add if scalar.is_integer() => wrapping("+"),
            BinaryOp::Sub if scalar.is_integer() => wrapping("-"),
            // Two large `ushort` overflow the `int` they become.
            BinaryOp::Mul if scalar.is_integer() && scalar.size() < 4 => format!("({name})((uint){a} * (uint){b})"),
            BinaryOp::Mul if scalar.is_integer() => wrapping("*"),
            BinaryOp::Add => plain("+"),
            BinaryOp::Sub => plain("-"),
            BinaryOp::Mul => plain("*"),
            // Apple's compiler divides numbers from 2^32 - 128 on wrongly if it
            // knows them, also when it finds that out by itself. By a literal it
            // divides in another way.
            BinaryOp::Div | BinaryOp::Rem
                if self.metal()
                    && matches!(scalar, Scalar::U32 | Scalar::U64 | Scalar::I64)
                    && !b.starts_with(|first: char| first.is_ascii_digit()) =>
            {
                format!("mibri_{}({a}, {b})", if op == BinaryOp::Div { "divide" } else { "remainder" })
            }
            BinaryOp::Div => plain("/"),
            BinaryOp::Rem if scalar.is_float() => call("fmod"),
            BinaryOp::Rem => plain("%"),
            BinaryOp::Min if scalar.is_float() => call("fmin"),
            BinaryOp::Max if scalar.is_float() => call("fmax"),
            BinaryOp::Min => format!("{b} < {a} ? {b} : {a}"),
            BinaryOp::Max => format!("{a} < {b} ? {b} : {a}"),
            BinaryOp::And if scalar == Scalar::Bool => format!("{a} && {b}"),
            BinaryOp::Or if scalar == Scalar::Bool => format!("{a} || {b}"),
            BinaryOp::Xor if scalar == Scalar::Bool => format!("{a} != {b}"),
            BinaryOp::And => plain("&"),
            BinaryOp::Or => plain("|"),
            BinaryOp::Xor => plain("^"),
            BinaryOp::Shl => wrapping("<<"),
            BinaryOp::Shr => plain(">>"),
            BinaryOp::Pow => call("pow"),
            BinaryOp::Atan2 => call("atan2"),
            BinaryOp::MulHigh if self.metal() => format!("mulhi({a}, {b})"),
            BinaryOp::MulHigh if scalar.is_signed() => format!("(int)(((mibri_long){a} * (mibri_long){b}) >> 32)"),
            BinaryOp::MulHigh => format!("(uint)(((mibri_ulong){a} * (mibri_ulong){b}) >> 32)"),
        }
    }

    fn texture(&mut self, ids: &[ValueID; 4], op: &TextureOp) {
        let shape_name = |shape: TextureShape| match shape {
            TextureShape::D2 => "MibriTexture2D",
            TextureShape::D2Array => "MibriTexture2DArray",
            TextureShape::D3 => "MibriTexture3D",
            TextureShape::Cube => "MibriTextureCube",
        };
        let handle = |shape: TextureShape, v: ValueID| {
            format!("mibri_find<{}>(textures, {}).texture", shape_name(shape), self.value(v))
        };
        let result = format!("r{}", ids[0].0);
        let (kind, expression) = match op {
            TextureOp::Sample { texture, sampler, shape, at, layer, level } => {
                let texture = handle(*shape, *texture);
                let sampler = format!("mibri_find<MibriSampler>(samplers, {}).sampler", self.value(*sampler));
                let [x, y, z] = at.map(|v| self.value(v));
                let place = match shape.coordinates() {
                    2 => format!("float2({x}, {y})"),
                    _ => format!("float3({x}, {y}, {z})"),
                };
                let layer = if shape.is_array() { format!(", {}", self.value(*layer)) } else { String::new() };
                let level = match level {
                    LevelOfDetail::Automatic => String::new(),
                    LevelOfDetail::Level(level) => format!(", level({})", self.value(*level)),
                };
                ("float4", format!("{texture}.sample({sampler}, {place}{layer}{level})"))
            }
            TextureOp::Load { texture, shape, at, level } => {
                let texture = handle(*shape, *texture);
                let [x, y, z] = at.map(|v| self.value(v));
                let level = self.value(*level);
                let place = match shape {
                    TextureShape::D3 => format!("uint3({x}, {y}, {z})"),
                    TextureShape::D2 => format!("uint2({x}, {y})"),
                    TextureShape::D2Array | TextureShape::Cube => format!("uint2({x}, {y}), {z}"),
                };
                ("float4", format!("{texture}.read({place}, {level})"))
            }
            TextureOp::Size { texture, shape } => {
                let t = handle(*shape, *texture);
                let depth = match shape {
                    TextureShape::D2 => "1u".to_owned(),
                    TextureShape::Cube => "6u".to_owned(),
                    TextureShape::D2Array => format!("{t}.get_array_size()"),
                    TextureShape::D3 => format!("{t}.get_depth()"),
                };
                ("uint4", format!("uint4({t}.get_width(), {t}.get_height(), {depth}, {t}.get_num_mip_levels())"))
            }
            TextureOp::LoadStorage { texture, at } => {
                let [x, y] = at.map(|v| self.value(v));
                let texture = self.value(*texture);
                ("float4", format!("mibri_find<MibriStorage>(textures, {texture}).texture.read(uint2({x}, {y}))"))
            }
            TextureOp::StorageSize { texture } => {
                let t = format!("mibri_find<MibriStorage>(textures, {}).texture", self.value(*texture));
                ("uint4", format!("uint4({t}.get_width(), {t}.get_height(), 1u, 1u)"))
            }
        };
        self.line(format!("const {kind} {result} = {expression};"));
        for (id, component) in ids.iter().zip(["x", "y", "z", "w"]) {
            let name = self.type_name(self.kernel.scalar(*id));
            self.line(format!("const {name} v{} = {result}.{component};", id.0));
        }
    }

    fn hip_kernel(&mut self) {
        let size = self.kernel.argument_size;
        let invocations = self.kernel.workgroup.iter().product::<u32>();
        self.line(format!("struct alignas(16) MibriArguments {{ uchar bytes[{size}]; }};"));
        self.open(format!(
            "extern \"C\" __global__ __launch_bounds__({invocations}) void {}(MibriArguments args) {{",
            Self::ENTRY
        ));
        self.declarations();
        self.body();
        self.close("}");
    }

    /// The arguments, and where textures and samplers are found by number.
    const METAL_BUFFERS: &'static str = "constant uchar* args [[buffer(0)]], \
        constant MibriTexture* textures [[buffer(1)]], constant MibriSampler* samplers [[buffer(2)]]";

    fn metal_kernel(&mut self) {
        let tables = Self::METAL_BUFFERS;
        let invocations = self.kernel.workgroup.iter().product::<u32>();
        self.line(format!("[[max_total_threads_per_threadgroup({invocations})]]"));
        self.open(format!(
            "kernel void {}({tables}, uint3 local_id [[thread_position_in_threadgroup]], \
             uint3 group_id [[threadgroup_position_in_grid]], uint3 group_count [[threadgroups_per_grid]], \
             uint lane [[thread_index_in_simdgroup]], uint subgroup_size [[threads_per_simdgroup]], \
             uint subgroup_id [[simdgroup_index_in_threadgroup]], \
             uint subgroup_count [[simdgroups_per_threadgroup]]) {{",
            Self::ENTRY
        ));
        self.declarations();
        self.body();
        self.close("}");
    }

    /// The structure that goes from the vertex to the fragment shader: four
    /// numbers at a time, floats apart from the rest.
    fn metal_varyings(&mut self) {
        let floats = self.kernel.interface.varyings.iter().filter(|(_, v)| v.scalar.is_float()).count();
        let others = self.kernel.interface.varyings.len() - floats;
        self.open("struct MibriVaryings {");
        self.line("float4 position [[position, invariant]];");
        for i in 0..floats.div_ceil(4) {
            self.line(format!("float4 f{i} [[user(f{i})]];"));
        }
        for i in 0..others.div_ceil(4) {
            self.line(format!("uint4 u{i} [[user(u{i}), flat]];"));
        }
        self.close("};");
    }

    /// Each varying's variable, its type and its place in `MibriVaryings`.
    fn metal_varying_places(&self) -> Vec<(LocalID, Scalar, String)> {
        let (mut floats, mut others) = (0, 0);
        let varyings = self.kernel.interface.varyings.iter();
        varyings
            .map(|(id, varying)| {
                let (letter, count) = if varying.scalar.is_float() { ("f", &mut floats) } else { ("u", &mut others) };
                let place = format!("{letter}{}[{}]", *count / 4, *count % 4);
                *count += 1;
                (*id, varying.scalar, place)
            })
            .collect()
    }

    fn metal_vertex(&mut self) {
        let tables = Self::METAL_BUFFERS;
        self.metal_varyings();
        self.open(format!(
            "vertex MibriVaryings mibri_vertex({tables}, \
             uint vertex_index [[vertex_id]], uint instance_index [[instance_id]]) {{"
        ));
        self.declarations();
        self.body();
        self.line("MibriVaryings out = {};");
        if let Some(position) = self.kernel.interface.position {
            let [x, y, z, w] = position.map(|id| format!("l{}", id.0));
            self.line(format!("out.position = float4({x}, {y}, {z}, {w});"));
        }
        for (id, scalar, place) in self.metal_varying_places() {
            let value = format!("l{}", id.0);
            let value = if scalar.is_float() { value } else { self.bitcast(Scalar::U32, &value) };
            self.line(format!("out.{place} = {value};"));
        }
        self.line("return out;");
        self.close("}");
    }

    fn metal_fragment(&mut self) {
        let tables = Self::METAL_BUFFERS;
        self.metal_varyings();
        let interface = &self.kernel.interface;
        let (colors, depth) = (interface.colors.clone(), interface.depth);
        self.open("struct MibriColors {");
        for i in 0..colors.len() {
            self.line(format!("float4 c{i} [[color({i})]];"));
        }
        if depth.is_some() {
            self.line("float depth [[depth(any)]];");
        }
        self.close("};");
        let result = if colors.is_empty() && depth.is_none() { "void" } else { "MibriColors" };
        self.open(format!(
            "fragment {result} mibri_fragment(MibriVaryings in [[stage_in]], \
             {tables}, bool front [[front_facing]]) {{"
        ));
        self.declarations();
        for (id, scalar, place) in self.metal_varying_places() {
            let value = format!("in.{place}");
            let value = if scalar.is_float() { value } else { self.bitcast(scalar, &value) };
            self.line(format!("l{} = {value};", id.0));
        }
        if let Some(position) = self.kernel.interface.fragment_position {
            for (id, component) in position.iter().zip(["x", "y", "z", "w"]) {
                self.line(format!("l{} = in.position.{component};", id.0));
            }
        }
        if let Some(id) = self.kernel.interface.front_facing {
            self.line(format!("l{} = front;", id.0));
        }
        self.body();
        if result != "void" {
            self.line("MibriColors out;");
            for (i, color) in colors.iter().enumerate() {
                let [r, g, b, a] = color.map(|id| format!("l{}", id.0));
                self.line(format!("out.c{i} = float4({r}, {g}, {b}, {a});"));
            }
            if let Some(id) = depth {
                self.line(format!("out.depth = l{};", id.0));
            }
            self.line("return out;");
        }
        self.close("}");
        self.out.push('\n');
    }
}
