//! Checks kernels.

use super::*;

/// Checks that a kernel is well-formed: every value is assigned before it is
/// used and where it can be seen, types agree, and statements stand where they
/// mean something. A backend may rely on it.
pub struct Validator<'a> {
    kernel: &'a Kernel,
    visible: Vec<bool>,
    /// The operands of the current statement; kept for its memory.
    operands: Vec<ValueID>,
}

impl<'a> Validator<'a> {
    pub fn check(kernel: &'a Kernel) -> Result<(), String> {
        if kernel.workgroup.contains(&0) {
            return Err(format!("{}: a workgroup size cannot be zero", kernel.name));
        }
        if let Some(shared) = kernel.shared.iter().find(|s| s.length == 0) {
            return Err(format!("{}: a shared array of {:?} has no elements", kernel.name, shared.scalar));
        }
        if kernel.locals.iter().any(|l| l.length == Some(0)) {
            return Err(format!("{}: a private array has no elements", kernel.name));
        }
        let mut validator = Self { kernel, visible: vec![false; kernel.values.len()], operands: Vec::new() };
        let checked = validator.interface().and_then(|()| validator.block(&kernel.body, false));
        checked.map_err(|e| format!("{}: {e}", kernel.name))
    }

    fn used(&self, value: ValueID) -> Result<Scalar, String> {
        match self.visible.get(value.0 as usize) {
            Some(true) => Ok(self.kernel.scalar(value)),
            _ => Err("a value is used outside of the block (or the kernel) it was computed in; \
                      declare a `let mut` variable before the block and assign to it"
                .to_owned()),
        }
    }

    fn expect(&self, value: ValueID, scalar: Scalar) -> Result<(), String> {
        let found = self.used(value)?;
        if found == scalar { Ok(()) } else { Err(format!("expected a {scalar:?} but found a {found:?}")) }
    }

    fn block(&mut self, block: &Block, in_loop: bool) -> Result<(), String> {
        let mut defined = Vec::new();
        for statement in block {
            self.statement(statement, in_loop, &mut defined)?;
        }
        for id in defined {
            self.visible[id as usize] = false;
        }
        Ok(())
    }

    fn define(&mut self, id: ValueID, defined: &mut Vec<u32>) -> Result<(), String> {
        match self.visible.get_mut(id.0 as usize) {
            Some(visible) if !*visible => {
                *visible = true;
                defined.push(id.0);
                Ok(())
            }
            _ => Err("a value is assigned twice".to_owned()),
        }
    }

    fn statement(&mut self, statement: &Statement, in_loop: bool, defined: &mut Vec<u32>) -> Result<(), String> {
        self.operands.clear();
        statement.collect_operands(&mut self.operands);
        self.operands.iter().try_for_each(|v| self.used(*v).map(|_| ()))?;
        let compute = self.kernel.stage == Stage::Compute;
        match statement {
            Statement::Let(_, Op::Atomic { .. } | Op::CompareExchange { .. }) if !compute => {
                return Err("shaders cannot use atomic operations".to_owned());
            }
            Statement::Let(id, op) => {
                self.op(*id, op)?;
                self.define(*id, defined)?;
            }
            Statement::Texture(ids, op) => {
                self.texture(op)?;
                let is_size = matches!(op, TextureOp::Size { .. } | TextureOp::StorageSize { .. });
                for id in ids {
                    Self::gives(self.type_of(*id)?, if is_size { Scalar::U32 } else { Scalar::F32 })?;
                    self.define(*id, defined)?;
                }
            }
            Statement::Store { address, value } => {
                self.address(address)?;
                self.writable(address)?;
                if !compute {
                    return Err("shaders cannot write to buffers".to_owned());
                }
                if self.kernel.scalar(*value) == Scalar::Bool {
                    return Err("a bool cannot be stored in a buffer".to_owned());
                }
            }
            Statement::StoreTexture { .. } if !compute => {
                return Err("shaders cannot write to storage textures".to_owned());
            }
            Statement::StoreTexture { texture, at, value } => {
                self.expect(*texture, Scalar::U64)?;
                self.all(at, Scalar::U32)?;
                self.all(value, Scalar::F32)?;
            }
            Statement::StoreLocal { id, index, value } => self.local(*id, *index, self.kernel.scalar(*value))?,
            Statement::StoreShared { id, index, value } => self.shared(*id, *index, self.kernel.scalar(*value))?,
            Statement::If { condition, then, otherwise } => {
                self.expect(*condition, Scalar::Bool)?;
                self.block(then, in_loop)?;
                self.block(otherwise, in_loop)?;
            }
            Statement::For { index, start, end, body } => {
                let scalar = self.type_of(*index)?;
                self.expect(*start, scalar)?;
                self.expect(*end, scalar)?;
                if !scalar.is_integer() {
                    return Err("a loop can only count integers".to_owned());
                }
                let mut inner = Vec::new();
                self.define(*index, &mut inner)?;
                self.block(body, true)?;
                self.visible[index.0 as usize] = false;
            }
            Statement::While { head, condition, body } => {
                // The head's values are visible to the condition only.
                let mut inner = Vec::new();
                for statement in head {
                    if statement.contains(&|s| matches!(s, Statement::Barrier)) {
                        return Err("a barrier cannot stand in the condition of a loop".to_owned());
                    }
                    self.statement(statement, false, &mut inner)?;
                }
                self.expect(*condition, Scalar::Bool)?;
                for id in inner {
                    self.visible[id as usize] = false;
                }
                self.block(body, true)?;
            }
            Statement::Break | Statement::Continue if !in_loop => {
                return Err("`break` or `continue` outside of a loop of the kernel".to_owned());
            }
            Statement::Return if self.kernel.stage != Stage::Compute => {
                return Err("a shader cannot stop before its end: see `Builder::contain_exits`".to_owned());
            }
            Statement::Discard if self.kernel.stage != Stage::Fragment => {
                return Err("only a fragment shader can discard".to_owned());
            }
            Statement::Barrier
            | Statement::TileZero(_)
            | Statement::TileLoad { .. }
            | Statement::TileStore { .. }
            | Statement::TileMultiply { .. }
                if !compute =>
            {
                return Err("shaders have no workgroup".to_owned());
            }
            Statement::TileZero(tile) => {
                self.tile(tile)?;
            }
            Statement::TileLoad { tile, place, stride, .. } | Statement::TileStore { tile, place, stride, .. } => {
                let scalar = self.tile(tile)?.scalar();
                self.expect(*stride, Scalar::U32)?;
                self.place(place, scalar)?;
                if let (Statement::TileStore { .. }, MemoryPlace::Buffer(address)) = (statement, place) {
                    self.writable(address)?;
                }
            }
            Statement::TileMultiply { accumulator, a, b } => {
                let (c, a, b) = (self.tile(accumulator)?, self.tile(a)?, self.tile(b)?);
                let roles = (c.role, a.role, b.role) == (TileUse::Accumulator, TileUse::A, TileUse::B);
                if !roles || a.shape != c.shape || b.shape != c.shape {
                    return Err("the tiles of a product do not fit together".to_owned());
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn all(&self, values: &[ValueID], scalar: Scalar) -> Result<(), String> {
        values.iter().try_for_each(|value| self.expect(*value, scalar))
    }

    fn tile(&self, id: &TileID) -> Result<Tile, String> {
        self.kernel.tiles.get(id.0 as usize).copied().ok_or_else(|| "unknown tile".to_owned())
    }

    /// Checks a load or store of a variable, or of an array if there is an
    /// index.
    fn local(&self, id: LocalID, index: Option<ValueID>, scalar: Scalar) -> Result<(), String> {
        let local = self.kernel.locals.get(id.0 as usize).ok_or("unknown variable")?;
        if local.scalar != scalar {
            return Err(format!("a variable of {:?} is used as {scalar:?}", local.scalar));
        }
        match (index, local.length) {
            (Some(index), Some(_)) => self.expect(index, Scalar::U32),
            (None, None) => Ok(()),
            _ => Err("only arrays have an index, and they need one".to_owned()),
        }
    }

    fn shared(&self, id: SharedID, index: ValueID, scalar: Scalar) -> Result<(), String> {
        let shared = self.kernel.shared.get(id.0 as usize).ok_or("unknown shared array")?;
        if shared.scalar != scalar {
            return Err(format!("a shared array of {:?} is used as {scalar:?}", shared.scalar));
        }
        self.expect(index, Scalar::U32)
    }

    fn texture(&self, op: &TextureOp) -> Result<(), String> {
        match op {
            TextureOp::Sample { texture, sampler, at, layer, level, .. } => {
                self.all(&[*texture, *sampler], Scalar::U64)?;
                self.all(at, Scalar::F32)?;
                self.expect(*layer, Scalar::U32)?;
                match level {
                    LevelOfDetail::Level(level) => self.expect(*level, Scalar::F32),
                    LevelOfDetail::Automatic if self.kernel.stage != Stage::Fragment => {
                        Err("only a fragment shader can choose a mip level by itself".to_owned())
                    }
                    LevelOfDetail::Automatic => Ok(()),
                }
            }
            TextureOp::Load { texture, at, level, .. } => {
                self.expect(*texture, Scalar::U64)?;
                self.all(at, Scalar::U32)?;
                self.expect(*level, Scalar::U32)
            }
            TextureOp::LoadStorage { texture, at } => {
                self.expect(*texture, Scalar::U64)?;
                self.all(at, Scalar::U32)
            }
            TextureOp::Size { texture, .. } | TextureOp::StorageSize { texture } => self.expect(*texture, Scalar::U64),
        }
    }

    fn place(&self, place: &MemoryPlace, scalar: Scalar) -> Result<(), String> {
        match place {
            MemoryPlace::Buffer(address) => self.address(address),
            MemoryPlace::Shared { id, index } => self.shared(*id, *index, scalar),
        }
    }

    /// Checks that a buffer may be written to. Whoever runs the kernel waits
    /// only for work that says it writes.
    fn writable(&self, address: &Address) -> Result<(), String> {
        let Root::Parameter(index) = address.root else { return Ok(()) };
        match self.kernel.parameters.get(index as usize) {
            Some(Parameter::Buffer { access: Access::Read, .. }) => {
                Err("what a kernel writes to, or uses atomically, it has to take as `&mut [T]`, not as `&[T]`"
                    .to_owned())
            }
            _ => Ok(()),
        }
    }

    fn address(&self, address: &Address) -> Result<(), String> {
        self.expect(address.index, Scalar::U32)?;
        if let Some(base) = address.base {
            self.expect(base, Scalar::U64)?;
        }
        if let Some(bound) = address.bound {
            self.expect(bound, Scalar::U32)?;
        }
        match address.root {
            Root::Pointer(pointer) => self.expect(pointer, Scalar::U64),
            Root::Parameter(index) => match self.kernel.parameters.get(index as usize) {
                Some(Parameter::Buffer { .. }) => Ok(()),
                _ => Err("an address names a parameter that is not a buffer".to_owned()),
            },
        }
    }

    /// The type of a value, which may have a number that the kernel does not know.
    fn type_of(&self, value: ValueID) -> Result<Scalar, String> {
        self.kernel.values.get(value.0 as usize).copied().ok_or_else(|| "unknown value".to_owned())
    }

    /// The type of what an operation gives, where it is always the same.
    fn gives(found: Scalar, expected: Scalar) -> Result<(), String> {
        if found == expected { Ok(()) } else { Err(format!("a {expected:?} is taken for a {found:?}")) }
    }

    fn builtin(&self, builtin: &Builtin) -> Result<(), String> {
        let stage = match builtin {
            Builtin::VertexIndex | Builtin::InstanceIndex => Stage::Vertex,
            Builtin::LocalID(axis) | Builtin::GroupID(axis) | Builtin::GroupCount(axis) if *axis > 2 => {
                return Err("there are three axes".to_owned());
            }
            _ => Stage::Compute,
        };
        match stage {
            _ if self.kernel.stage == stage => Ok(()),
            Stage::Vertex => Err("only a vertex shader has vertices".to_owned()),
            _ => Err("shaders have no workgroup, no subgroup and no global index".to_owned()),
        }
    }

    fn op(&self, id: ValueID, op: &Op) -> Result<(), String> {
        let result = self.type_of(id)?;
        let accepts = |accepts: bool, op: &dyn std::fmt::Debug| {
            if accepts { Ok(()) } else { Err(format!("{op:?} means nothing for {result:?}")) }
        };
        if matches!(op, Op::Subgroup(..) | Op::Shuffle(..) | Op::Any(_) | Op::All(_))
            && self.kernel.stage != Stage::Compute
        {
            return Err("shaders have no workgroup, no subgroup and no global index".to_owned());
        }
        match op {
            Op::Constant(constant) if constant.scalar != result => Err("a constant has the wrong type".to_owned()),
            Op::Constant(_) => Ok(()),
            Op::Builtin(builtin) => self.builtin(builtin).and_then(|()| Self::gives(result, Scalar::U32)),
            Op::Argument(offset) if offset.saturating_add(result.size()) > self.kernel.argument_size => {
                Err("an argument lies beyond the end of the arguments".to_owned())
            }
            Op::Argument(offset) if !offset.is_multiple_of(result.size()) => {
                Err("an argument lies at no multiple of its size".to_owned())
            }
            Op::Argument(_) => Ok(()),
            Op::Unary(op, a) => accepts(op.accepts(result), op).and_then(|()| self.expect(*a, result)),
            Op::Binary(op, a, b) => {
                accepts(op.accepts(result), op)?;
                self.all(&[*a, *b], result)
            }
            Op::Compare(_, a, b) => {
                Self::gives(result, Scalar::Bool)?;
                self.expect(*b, self.type_of(*a)?)
            }
            Op::Select(c, a, b) => self.expect(*c, Scalar::Bool).and_then(|()| self.all(&[*a, *b], result)),
            Op::Fma(a, b, c) => accepts(result.is_float(), &"Fma").and_then(|()| self.all(&[*a, *b, *c], result)),
            Op::Cast(_) if result == Scalar::Bool => Err("numbers are compared with zero, not converted".to_owned()),
            Op::Cast(_) => Ok(()),
            Op::Bitcast(a) => match self.type_of(*a)? {
                _ if result == Scalar::Bool => Err("a bool has no bits".to_owned()),
                Scalar::Bool => Err("a bool has no bits".to_owned()),
                from if from.size() != result.size() => {
                    Err("only types of the same size have the same bits".to_owned())
                }
                _ => Ok(()),
            },
            Op::Dot4 { signed, a, b } => {
                Self::gives(result, if *signed { Scalar::I32 } else { Scalar::U32 })?;
                self.all(&[*a, *b], Scalar::U32)
            }
            Op::Load(_) if result == Scalar::Bool => Err("a bool cannot be loaded from a buffer".to_owned()),
            Op::Load(address) => self.address(address),
            Op::LoadLocal { id, index } => self.local(*id, *index, result),
            Op::LoadShared { id, index } => self.shared(*id, *index, result),
            Op::Subgroup(op, a) => accepts(op.accepts(result), op).and_then(|()| self.expect(*a, result)),
            Op::Shuffle(a, lane) => {
                accepts(result.size() == 4 && result != Scalar::Bool, &"Shuffle")?;
                self.expect(*a, result).and_then(|()| self.expect(*lane, Scalar::U32))
            }
            Op::Any(a) | Op::All(a) => {
                Self::gives(result, Scalar::Bool)?;
                self.expect(*a, Scalar::Bool)
            }
            Op::Atomic { place, value, .. } | Op::CompareExchange { place, value, .. } => {
                if self.kernel.stage != Stage::Compute {
                    return Err("shaders cannot write to buffers".to_owned());
                }
                match op {
                    Op::Atomic { op, .. } => accepts(op.accepts(result), op)?,
                    // (Floats are exchanged as their bits.)
                    _ => accepts(matches!(result.size(), 4 | 8) && !result.is_float(), &"CompareExchange")?,
                }
                self.expect(*value, result)?;
                if let Op::CompareExchange { expected, .. } = op {
                    self.expect(*expected, result)?;
                }
                match place {
                    MemoryPlace::Buffer(address) => self.address(address).and_then(|()| self.writable(address)),
                    MemoryPlace::Shared { id, .. } => {
                        // A float can be exchanged as its bits.
                        let held = self.kernel.shared.get(id.0 as usize).map(|shared| shared.scalar);
                        let same_bits = held == Some(Scalar::F32) && result == Scalar::U32;
                        self.place(place, if same_bits { Scalar::F32 } else { result })
                    }
                }
            }
        }
    }

    /// Checks the variables that a shader has its inputs and results in.
    fn interface(&self) -> Result<(), String> {
        let Interface { position, varyings, fragment_position, front_facing, colors, depth } = &self.kernel.interface;
        let floats = position.iter().chain(fragment_position).chain(colors).flatten().chain(depth);
        floats.into_iter().try_for_each(|id| self.local(*id, None, Scalar::F32))?;
        varyings.iter().try_for_each(|(id, varying)| self.local(*id, None, varying.scalar))?;
        front_facing.iter().try_for_each(|id| self.local(*id, None, Scalar::Bool))
    }
}
