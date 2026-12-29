//! Statements, and the ways that lanes take through them.

use super::library::Library;
use super::{CraneliftWriter, Data, Loop};
use crate::compile::processor::analysis::{ByteFill, Divergence, Shape};
use crate::compile::processor::machine::Next;
use crate::ir::*;
use cranelift_codegen::ir::{Block as Label, InstBuilder, Value, types};
use cranelift_frontend::Variable;
use std::array::from_fn;

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    /// Writes a block, and tells whether its end is reached.
    pub(super) fn block(&mut self, block: &Block) -> bool {
        let scope = self.scope.len();
        let next = self.statements(block);
        self.leave_scope(scope);
        next != Next::Elsewhere
    }

    fn statements(&mut self, block: &Block) -> Next {
        for statement in block {
            if self.is_too_large() {
                break;
            }
            let has_blocks = statement.blocks()[0].is_some();
            let next = self.statement(statement);
            let next = if has_blocks { self.after(statement, next) } else { next };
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
                self.store_local(*id, *index, *value, self.divergence.is_whole_store(statement));
            }
            Statement::StoreShared { id, index, value } => self.store_shared(*id, *index, *value),
            Statement::If { condition, then, otherwise } => return self.branch(*condition, then, otherwise),
            Statement::For { index, start, end, body } => self.count(statement, *index, [*start, *end], body),
            Statement::While { head, condition, body } => self.repeat(statement, head, *condition, body),
            Statement::Break => return self.leave_loop(true),
            Statement::Continue => return self.leave_loop(false),
            Statement::Return => return self.leave_kernel(),
            Statement::Barrier => self.barrier(self.uses.barrier(statement)),
            Statement::TileZero(tile) => self.clear_tile(*tile),
            Statement::TileLoad { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, true);
            }
            Statement::TileStore { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, false);
            }
            Statement::TileMultiply { accumulator, a, b } => self.multiply_tiles(*accumulator, *a, *b),
            Statement::Texture(..) | Statement::StoreTexture { .. } | Statement::Discard => {
                unreachable!("textures are memory for this backend, and shaders are parts of kernels")
            }
        }
        Next::Statement
    }

    fn leave_loop(&mut self, is_break: bool) -> Next {
        let Some(Loop { next, exit, masks }) = self.loops.last().cloned() else { return Next::Statement };
        let Some([running, round]) = masks else {
            self.b.ins().jump(if is_break { exit } else { next }, &[]);
            return Next::Elsewhere;
        };
        self.retire(&round);
        if is_break {
            self.retire(&running);
        }
        Next::End
    }

    fn leave_kernel(&mut self) -> Next {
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
    fn after(&mut self, statement: &Statement, next: Next) -> Next {
        if next == Next::Elsewhere {
            return next;
        }
        let staying = match self.loops.last() {
            Some(innermost) => innermost.masks.as_ref().map(|[_, round]| round.clone()),
            None => self.alive.clone(),
        };
        let Some(staying) = staying.filter(|_| Divergence::leaves_block(statement)) else { return Next::Statement };
        let mask = self.read(&staying);
        let mask = self.active_of(&mask);
        self.active = Some(self.new_variables(&mask));
        let any = self.any(&mask);
        let rest = self.b.create_block();
        let end = self.ends.last().copied().unwrap_or(self.end);
        self.branch_to(any, rest, end);
        self.enter(rest);
        Next::Statement
    }

    fn branch_to(&mut self, condition: Value, yes: Label, no: Label) {
        self.b.ins().brif(condition, yes, &[], no, &[]);
    }

    /// Goes on writing at a block that nothing will jump to any more.
    fn enter(&mut self, label: Label) {
        self.b.seal_block(label);
        self.b.switch_to_block(label);
    }

    /// Writes a block for the lanes in `active`, and then goes to `end`. Tells whether its end is
    /// reached.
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

    fn branch(&mut self, condition: ValueID, then: &Block, otherwise: &Block) -> Next {
        let scope = self.scope.len();
        let merge = self.b.create_block();
        let next = match self.uniform(condition) {
            Some(condition) => self.branch_together(condition, then, otherwise, merge),
            None => {
                let condition = self.row(condition);
                self.branch_apart(&condition, then, otherwise, merge);
                Next::Statement
            }
        };
        self.leave_scope(scope);
        self.enter(merge);
        next
    }

    /// A branch where all lanes go the same way.
    fn branch_together(&mut self, condition: Value, then: &Block, otherwise: &Block, merge: Label) -> Next {
        let (first, second) = (self.b.create_block(), self.b.create_block());
        self.branch_to(condition, first, second);
        self.b.seal_block(first);
        self.b.seal_block(second);
        self.b.switch_to_block(first);
        let then = self.nested(then, self.active.clone(), merge);
        self.b.switch_to_block(second);
        let otherwise = self.nested(otherwise, self.active.clone(), merge);
        if then || otherwise { Next::Statement } else { Next::Elsewhere }
    }

    /// A branch where some lanes may go one way and some the other: both are gone, one after
    /// the other, each with a mask.
    fn branch_apart(&mut self, condition: &[Value], then: &Block, otherwise: &Block, merge: Label) {
        let yes = self.active_of(condition);
        let no = (!otherwise.is_empty()).then(|| {
            let active = self.active_mask();
            let no = self.without(&active, condition);
            self.new_variables(&no)
        });
        let yes_variables = self.new_variables(&yes);
        let any = self.any(&yes);
        let (first, second) = (self.b.create_block(), self.b.create_block());
        self.branch_to(any, first, second);
        self.enter(first);
        self.nested(then, Some(yes_variables), second);
        self.enter(second);
        let Some(no) = no else {
            self.b.ins().jump(merge, &[]);
            return;
        };
        let mask = self.read(&no);
        let any = self.any(&mask);
        let third = self.b.create_block();
        self.branch_to(any, third, merge);
        self.enter(third);
        self.nested(otherwise, Some(no), merge);
    }

    /// Masks for the lanes of a loop that they leave one by one.
    fn loop_masks(&mut self, statement: &Statement) -> Option<[Vec<Variable>; 2]> {
        self.divergence.is_divergent(statement).then(|| {
            let mask = self.active_mask();
            [self.new_variables(&mask), self.new_variables(&mask)]
        })
    }

    /// Writes a `for`.
    fn count(&mut self, statement: &Statement, index: ValueID, [start, end]: [ValueID; 2], body: &Block) {
        if let Some(fill) = ByteFill::find(self.kernel, index, body) {
            return self.fill_bytes(&fill, [start, end]);
        }
        let scope = self.scope.len();
        let shape = self.divergence.shape(index);
        let first = if shape == Shape::Varying { self.row(start) } else { vec![self.leading(start)] };
        let counter = self.new_variables(&first);
        self.values[index.0 as usize] = Some(Data::Kept(shape, counter.clone()));
        let masks = self.loop_masks(statement);
        let [head, round, next, exit] = from_fn(|_| self.b.create_block());
        self.b.ins().jump(head, &[]);
        self.b.switch_to_block(head);
        let (go_on, active) = self.count_head(index, end, masks.as_ref());
        self.branch_to(go_on, round, exit);
        self.enter(round);
        self.loops.push(Loop { next, exit, masks });
        self.nested(body, active, next);
        self.loops.pop();
        self.enter(next);
        self.increase(&counter);
        self.b.ins().jump(head, &[]);
        self.b.seal_block(head);
        self.b.seal_block(exit);
        self.leave_scope(scope);
        self.b.switch_to_block(exit);
    }

    /// Writes the head of each round of a `for`. Gives whether there is another one, and the
    /// lanes that take part in it.
    fn count_head(
        &mut self,
        index: ValueID,
        end: ValueID,
        masks: Option<&[Vec<Variable>; 2]>,
    ) -> (Value, Option<Vec<Variable>>) {
        let scalar = self.kernel.scalar(index);
        let Some([running, round]) = masks else {
            let (index, end) = (self.leading(index), self.leading(end));
            return (self.compare_scalars(scalar, CompareOp::Lt, index, end), self.active.clone());
        };
        let (index, end) = (self.row(index), self.row(end));
        let below = self.compare_rows(scalar, CompareOp::Lt, &index, &end);
        let old = self.read(running);
        let mask = self.both(&old, &below);
        self.assign(running, &mask);
        self.assign(round, &mask);
        let active = self.new_variables(&mask);
        (self.any(&mask), Some(active))
    }

    /// Adds one to a counter.
    fn increase(&mut self, counter: &[Variable]) {
        for variable in counter {
            let value = self.b.use_var(*variable);
            let ty = self.b.func.dfg.value_type(value);
            let raised = if ty.is_vector() {
                let one = self.b.ins().iconst(ty.lane_type(), 1);
                let ones = self.b.ins().splat(ty, one);
                self.b.ins().iadd(value, ones)
            } else {
                self.b.ins().iadd_imm_s(value, 1)
            };
            self.b.def_var(*variable, raised);
        }
    }

    /// A loop that only fills bytes is a call for each lane, or one if all do the same. (Some lane is
    /// active, or nobody would come here.)
    fn fill_bytes(&mut self, fill: &ByteFill, [start, end]: [ValueID; 2]) {
        let base = self.buffer(fill.parameter);
        if let [Some(start), Some(end), Some(bound), Some(byte)] =
            [start, end, fill.bound, fill.byte].map(|id| self.uniform(id))
        {
            let [start, end, bound, byte] =
                [start, end, bound, byte].map(|value| self.b.ins().uextend(types::I64, value));
            self.call(Library::fill as *const (), &[base, start, end, bound, byte], types::I64);
            return;
        }
        let active = self.active_mask();
        let [start, end, bound, byte] = [start, end, fill.bound, fill.byte].map(|id| self.row(id));
        // Lanes that are not active get an empty range, even if their other inputs
        // are undefined. Narrow integers are held in 32 bits.
        let end = self.both(&active, &end);
        for lane in 0..self.lanes {
            let [start, end, bound, byte] = [&start, &end, &bound, &byte].map(|row| {
                let value = self.lane(Scalar::U32, row, lane);
                self.b.ins().uextend(types::I64, value)
            });
            self.call(Library::fill as *const (), &[base, start, end, bound, byte], types::I64);
        }
    }

    /// Writes a `while`.
    fn repeat(&mut self, statement: &Statement, head: &Block, condition: ValueID, body: &Block) {
        let scope = self.scope.len();
        let masks = self.loop_masks(statement);
        let [start, inside, next, exit] = from_fn(|_| self.b.create_block());
        self.b.ins().jump(start, &[]);
        self.b.switch_to_block(start);
        let before = self.active.clone();
        self.round(head, condition, inside, body, Loop { next, exit, masks });
        self.active = before;
        self.b.switch_to_block(next);
        self.b.ins().jump(start, &[]);
        self.b.seal_block(start);
        self.b.seal_block(exit);
        self.b.seal_block(next);
        self.leave_scope(scope);
        self.b.switch_to_block(exit);
    }

    /// One round of a `while`, which ends at `next`. The body starts at `inside`.
    fn round(&mut self, head: &Block, condition: ValueID, inside: Label, body: &Block, around: Loop) {
        let Loop { next, exit, masks } = around.clone();
        if let Some([running, round]) = &masks {
            let mask = self.read(running);
            self.assign(round, &mask);
            self.active = Some(self.new_variables(&mask));
            let any = self.any(&mask);
            let some = self.b.create_block();
            self.branch_to(any, some, exit);
            self.b.switch_to_block(some);
        }
        self.loops.push(around);
        self.ends.push(next);
        // The body sees the values of the head, so both are one scope.
        match self.statements(head) {
            Next::Statement => {
                match self.data(condition) {
                    Data::Uniform(condition) => self.branch_to(condition, inside, exit),
                    _ => {
                        let condition = self.row(condition);
                        let staying = self.leave_unless(&condition, masks.as_ref());
                        self.branch_to(staying, inside, next);
                    }
                }
                self.b.switch_to_block(inside);
                self.nested(body, self.active.clone(), next);
            }
            Next::End => {
                self.b.ins().jump(next, &[]);
            }
            Next::Elsewhere => {}
        }
        self.ends.pop();
        self.loops.pop();
    }

    /// Lets the lanes leave a loop where the condition is false. Gives whether any are left.
    fn leave_unless(&mut self, condition: &[Value], masks: Option<&[Vec<Variable>; 2]>) -> Value {
        let active = self.active_mask();
        let leaving = self.without(&active, condition);
        let staying = self.both(&active, condition);
        for mask in masks.into_iter().flatten() {
            let old = self.read(mask);
            let new = self.without(&old, &leaving);
            self.assign(mask, &new);
        }
        self.active = Some(self.new_variables(&staying));
        self.any(&staying)
    }
}
