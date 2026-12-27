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
        validator.block(&kernel.body, false).map_err(|e| format!("{}: {e}", kernel.name))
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
                for id in ids {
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
                let scalar = self.kernel.scalar(*index);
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
                Err("a kernel writes to a buffer it takes as `&[T]`; take it as `&mut [T]`".to_owned())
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

    fn op(&self, id: ValueID, op: &Op) -> Result<(), String> {
        let result = self.kernel.scalar(id);
        match op {
            Op::Builtin(Builtin::VertexIndex | Builtin::InstanceIndex) if self.kernel.stage != Stage::Vertex => {
                Err("only a vertex shader has vertices".to_owned())
            }
            Op::Builtin(Builtin::VertexIndex | Builtin::InstanceIndex) => Ok(()),
            Op::Builtin(_) | Op::Subgroup(..) | Op::Shuffle(..) | Op::Any(_) | Op::All(_)
                if self.kernel.stage != Stage::Compute =>
            {
                Err("shaders have no workgroup, no subgroup and no global index".to_owned())
            }
            Op::Constant(constant) if constant.scalar != result => Err("a constant has the wrong type".to_owned()),
            Op::Unary(op, _) if !op.accepts(result) => Err(format!("{op:?} means nothing for {result:?}")),
            Op::Binary(op, ..) if !op.accepts(result) => Err(format!("{op:?} means nothing for {result:?}")),
            Op::Subgroup(op, _) if !op.accepts(result) => Err(format!("{op:?} means nothing for {result:?}")),
            Op::Cast(_) if result == Scalar::Bool => Err("numbers are compared with zero, not converted".to_owned()),
            Op::Unary(_, a) | Op::Subgroup(_, a) => self.expect(*a, result),
            Op::Binary(_, a, b) => self.expect(*a, result).and_then(|()| self.expect(*b, result)),
            Op::Compare(_, a, b) => self.expect(*b, self.kernel.scalar(*a)),
            Op::Select(c, a, b) => {
                self.expect(*c, Scalar::Bool)?;
                self.expect(*a, result)?;
                self.expect(*b, result)
            }
            Op::Fma(a, b, c) => [a, b, c].into_iter().try_for_each(|v| self.expect(*v, result)),
            Op::Bitcast(a) if self.kernel.scalar(*a).size() != result.size() => {
                Err("only types of the same size have the same bits".to_owned())
            }
            Op::Dot4 { a, b, .. } => self.expect(*a, Scalar::U32).and_then(|()| self.expect(*b, Scalar::U32)),
            Op::Load(address) => self.address(address),
            Op::Argument(offset) if offset.saturating_add(result.size()) > self.kernel.argument_size => {
                Err("an argument lies beyond the end of the arguments".to_owned())
            }
            Op::AddressOf(index) => match self.kernel.parameters.get(*index as usize) {
                Some(Parameter::Buffer { .. }) => Ok(()),
                _ => Err("only a buffer has an address".to_owned()),
            },
            Op::LoadLocal { id, index } => self.local(*id, *index, result),
            Op::LoadShared { id, index } => self.shared(*id, *index, result),
            Op::Shuffle(a, lane) => self.expect(*a, result).and_then(|()| self.expect(*lane, Scalar::U32)),
            Op::Atomic { place, value, .. } | Op::CompareExchange { place, value, .. } => {
                if self.kernel.stage != Stage::Compute {
                    return Err("shaders cannot write to buffers".to_owned());
                }
                if matches!(op, Op::Atomic { op, .. } if !op.accepts(result)) {
                    return Err(format!("{op:?} of {result:?}"));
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
            _ => Ok(()),
        }
    }
}
