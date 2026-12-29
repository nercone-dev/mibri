//! Checks kernels: here statements and where values are visible, operations and what they reach
//! in memory in the parts.

mod memory;
mod operations;

use super::*;

/// Checks that a kernel is well-formed: every value is assigned before it is
/// used and where it can be seen, types agree, and statements stand where they
/// mean something. A backend may rely on it.
pub struct Validator<'a> {
    kernel: &'a Kernel,
    visible: Vec<bool>,
    /// The values that were assigned so far, also those that cannot be seen any more.
    assigned: Vec<bool>,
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
        let (visible, assigned) = (vec![false; kernel.values.len()], vec![false; kernel.values.len()]);
        let mut validator = Self { kernel, visible, assigned, operands: Vec::new() };
        let checked = validator.interface().and_then(|()| validator.block(&kernel.body, false));
        checked.map_err(|e| format!("{}: {e}", kernel.name))
    }

    /// The type of a value that is visible here.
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

    fn expect_all(&self, values: &[ValueID], scalar: Scalar) -> Result<(), String> {
        values.iter().try_for_each(|value| self.expect(*value, scalar))
    }

    /// The type of a value, which may have a number that the kernel does not know.
    fn type_of(&self, value: ValueID) -> Result<Scalar, String> {
        self.kernel.values.get(value.0 as usize).copied().ok_or_else(|| "unknown value".to_owned())
    }

    /// The type of what an operation gives, where it is always the same.
    fn gives(found: Scalar, expected: Scalar) -> Result<(), String> {
        if found == expected { Ok(()) } else { Err(format!("a {expected:?} is taken for a {found:?}")) }
    }

    fn block(&mut self, block: &Block, in_loop: bool) -> Result<(), String> {
        let mut defined = Vec::new();
        for statement in block {
            self.statement(statement, in_loop, &mut defined)?;
        }
        self.hide(defined);
        Ok(())
    }

    /// Ends the block (or loop) that these values are visible in.
    fn hide(&mut self, defined: Vec<u32>) {
        for id in defined {
            self.visible[id as usize] = false;
        }
    }

    fn define(&mut self, id: ValueID, defined: &mut Vec<u32>) -> Result<(), String> {
        match self.assigned.get_mut(id.0 as usize) {
            Some(assigned) if !*assigned => {
                *assigned = true;
                self.visible[id.0 as usize] = true;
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
        self.stage(statement)?;
        match statement {
            Statement::Let(id, op) => {
                self.operation(*id, op)?;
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
                if self.kernel.stage != Stage::Compute {
                    return Err("shaders cannot write to buffers".to_owned());
                }
                if self.kernel.scalar(*value) == Scalar::Bool {
                    return Err("a bool cannot be stored in a buffer".to_owned());
                }
            }
            Statement::StoreTexture { texture, at, value } => {
                self.expect(*texture, Scalar::U64)?;
                self.expect_all(at, Scalar::U32)?;
                self.expect_all(value, Scalar::F32)?;
            }
            Statement::StoreLocal { id, index, value } => self.local(*id, *index, self.kernel.scalar(*value))?,
            Statement::StoreShared { id, index, value } => self.shared(*id, *index, self.kernel.scalar(*value))?,
            Statement::If { condition, then, otherwise } => {
                self.expect(*condition, Scalar::Bool)?;
                self.block(then, in_loop)?;
                self.block(otherwise, in_loop)?;
            }
            Statement::For { index, start, end, body } => self.for_loop(*index, [*start, *end], body)?,
            Statement::While { head, condition, body } => self.while_loop(head, *condition, body)?,
            Statement::Break | Statement::Continue if !in_loop => {
                return Err("`break` or `continue` outside of a loop of the kernel".to_owned());
            }
            Statement::Break | Statement::Continue | Statement::Return | Statement::Discard | Statement::Barrier => {}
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
            Statement::TileMultiply { accumulator, a, b } => self.product(accumulator, a, b)?,
        }
        Ok(())
    }

    /// Checks that a statement means something in this stage. (Whether a buffer may be written
    /// to at all is asked before the stage of a `Store`, so that one is not here.)
    fn stage(&self, statement: &Statement) -> Result<(), String> {
        let stage = self.kernel.stage;
        let message = match statement {
            Statement::Discard if stage != Stage::Fragment => "only a fragment shader can discard",
            Statement::Let(_, Op::Unary(UnaryOp::DerivativeX | UnaryOp::DerivativeY, _))
                if stage != Stage::Fragment =>
            {
                "only a fragment shader has pixels beside it"
            }
            _ if stage == Stage::Compute => return Ok(()),
            Statement::Let(_, Op::Atomic { .. } | Op::CompareExchange { .. }) => "shaders cannot use atomic operations",
            Statement::Let(_, op) if op.is_collective() => "shaders have no workgroup, no subgroup and no global index",
            Statement::StoreTexture { .. } => "shaders cannot write to storage textures",
            Statement::Return => "a shader cannot stop before its end: see `Builder::contain_exits`",
            Statement::Barrier => "shaders have no workgroup",
            other if other.is_collective() => "shaders have no workgroup",
            _ => return Ok(()),
        };
        Err(message.to_owned())
    }

    fn for_loop(&mut self, index: ValueID, ends: [ValueID; 2], body: &Block) -> Result<(), String> {
        let scalar = self.type_of(index)?;
        self.expect_all(&ends, scalar)?;
        if !scalar.is_integer() {
            return Err("a loop can only count integers".to_owned());
        }
        let mut defined = Vec::new();
        self.define(index, &mut defined)?;
        self.block(body, true)?;
        self.hide(defined);
        Ok(())
    }

    fn while_loop(&mut self, head: &Block, condition: ValueID, body: &Block) -> Result<(), String> {
        // The head's values are visible to the condition only.
        let mut defined = Vec::new();
        for statement in head {
            if statement.contains(&|s| matches!(s, Statement::Barrier)) {
                return Err("a barrier cannot stand in the condition of a loop".to_owned());
            }
            self.statement(statement, false, &mut defined)?;
        }
        self.expect(condition, Scalar::Bool)?;
        self.hide(defined);
        self.block(body, true)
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
