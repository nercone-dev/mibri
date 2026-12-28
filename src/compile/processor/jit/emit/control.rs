//! Statements, and the ways that lanes take through them.

use super::host::Host;
use super::{Data, Emitter, Loop, Next};
use crate::compile::processor::analysis::{Analysis, Shape};
use crate::compile::processor::tile::ProcessorTile;
use crate::ir::*;
use cranelift_codegen::ir::{Block as Label, InstBuilder, types};
use cranelift_frontend::Variable;

impl<'a, 'b> Emitter<'a, 'b> {
    /// Emits a block, and tells whether its end is reached.
    pub(super) fn block(&mut self, block: &Block) -> bool {
        let scope = self.scope.len();
        let mut reached = true;
        for statement in block {
            if self.is_too_large() {
                break;
            }
            match self.statement(statement) {
                Next::Statement => {}
                Next::End => break,
                Next::Elsewhere => {
                    reached = false;
                    break;
                }
            }
        }
        self.leave_scope(scope);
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
            Statement::Barrier => self.barrier(self.uses.barrier(statement)),
            Statement::Texture(..) | Statement::StoreTexture { .. } | Statement::Discard => {
                unreachable!("textures are memory for this backend, and shaders are parts of kernels")
            }
            Statement::TileZero(tile) => {
                let kind = &self.kernel.tiles[tile.0 as usize];
                let elements = self.b.ins().iconst(types::I64, (kind.rows() * kind.columns()) as i64);
                let tile = self.tile(*tile);
                self.call_host(ProcessorTile::clear as *const () as usize, &[tile, elements], types::I64);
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
                self.call_host(ProcessorTile::multiply(shape) as *const () as usize, &tiles, types::I64);
            }
        }
        Next::Statement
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
        let Some(staying) = staying.filter(|_| Analysis::leaves(statement, false)) else { return Next::Statement };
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
        self.leave_scope(scope);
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
        if let Some((slot, bound, byte)) = self.analysis.byte_fill(index, body) {
            let base = self.parameters[slot as usize].expect("the parameter is a buffer");
            let active = self.active_mask();
            let [start, end, bound, byte] = [start, end, bound, byte].map(|id| self.varying(id));
            // Inactive lanes get an empty range, even if their other inputs
            // are undefined. Narrow integers are held in 32-bit lanes.
            let end = self.both(&active, &end);
            for lane in 0..self.lanes {
                let [start, end, bound, byte] = [&start, &end, &bound, &byte].map(|row| {
                    let value = self.lane(Scalar::U32, row, lane);
                    self.b.ins().uextend(types::I64, value)
                });
                self.call_host(Host::fill as *const () as usize, &[base, start, end, bound, byte], types::I64);
            }
            return;
        }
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
        self.leave_scope(scope);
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
        self.leave_scope(scope);
        self.b.switch_to_block(exit);
    }

    /// Leaves the function and lets it be entered again here, at a position of the
    /// kernel. Only what is read after it goes through the context.
    fn barrier(&mut self, position: u32) {
        let (mut places, mut untouched) = (Vec::new(), Vec::new());
        for variable in self.scope.clone() {
            let ty = self.types[&variable.as_u32()];
            match self.spans.get(&variable.as_u32()) {
                Some(span) if span.last < position => continue,
                Some(span) if span.first > position => {
                    untouched.push((variable, ty));
                    continue;
                }
                _ => {}
            }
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
        // What nobody wrote yet is zero.
        for (variable, ty) in untouched {
            let zero = self.zero(ty);
            self.b.def_var(variable, zero);
        }
    }
}
