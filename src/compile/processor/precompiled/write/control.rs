//! Statements, and the ways that lanes take through them.

use super::code::Label;
use super::variables::Variable;
use super::{Data, Loop, RustWriter};
use crate::compile::processor::analysis::{ByteFill, Divergence, Shape};
use crate::compile::processor::machine::Next;
use crate::ir::*;

impl<'a> RustWriter<'a> {
    /// Writes a block, and tells whether its end is reached.
    pub(super) fn block(&mut self, block: &Block) -> bool {
        let scope = self.scope.len();
        let next = self.statements(block);
        self.leave_scope(scope);
        next != Next::Elsewhere
    }

    fn statements(&mut self, block: &Block) -> Next {
        for statement in block {
            let has_blocks = statement.blocks()[0].is_some();
            let next = if has_blocks { self.statement_with_blocks(statement) } else { self.statement(statement) };
            if next != Next::Statement {
                return next;
            }
        }
        Next::Statement
    }

    fn statement_with_blocks(&mut self, statement: &Statement) -> Next {
        let was_machine = self.code.is_machine();
        // What has no barrier inside is a piece of the current part.
        if !statement.contains(&|inner| matches!(inner, Statement::Barrier)) {
            self.code.leave_machine();
        }
        let next = self.statement(statement);
        self.code.return_to(was_machine);
        self.after(statement, next)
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
                unreachable!("kernels with these are refused")
            }
        }
        Next::Statement
    }

    fn leave_loop(&mut self, is_break: bool) -> Next {
        let Some(Loop { next, exit, masks }) = self.loops.last().cloned() else { return Next::Statement };
        let Some([running, round]) = masks else {
            self.code.jump(if is_break { exit } else { next });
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
            self.code.jump(Label::End);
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
        let mask = self.new_mask(&self.active_of(&staying.name));
        let end = self.ends.last().copied().unwrap_or(Label::End);
        self.code.jump_if(&format!("!V::any({})", mask.name), end);
        self.active = Some(mask);
        Next::Statement
    }

    /// Writes something inside of braces that `label` stands behind.
    fn braces(&mut self, start: &str, label: Label, keyword: &str, body: impl FnOnce(&mut Self)) {
        let before = self.code.open();
        body(self);
        self.code.close(before, start, label, keyword);
    }

    /// Writes a block for the lanes in `active`, and then goes to `end`. Tells whether its end is
    /// reached.
    fn nested(&mut self, block: &Block, active: Option<Variable>, end: Label) -> bool {
        let before = std::mem::replace(&mut self.active, active);
        self.ends.push(end);
        let reached = self.block(block);
        if reached {
            self.code.fall_through(end);
        }
        self.ends.pop();
        self.active = before;
        reached
    }

    fn branch(&mut self, condition: ValueID, then: &Block, otherwise: &Block) -> Next {
        let scope = self.scope.len();
        let next = match self.uniform(condition) {
            Some(condition) => self.branch_together(&condition, then, otherwise),
            None => {
                self.branch_apart(&self.row(condition), then, otherwise);
                Next::Statement
            }
        };
        self.leave_scope(scope);
        next
    }

    /// A branch where all lanes go the same way.
    fn branch_together(&mut self, condition: &str, then: &Block, otherwise: &Block) -> Next {
        let [then, otherwise] = if self.code.is_machine() {
            let [first, second, merge] = [(); 3].map(|()| self.code.new_part());
            self.code.jump_if(condition, first);
            self.code.jump(second);
            self.code.place(first);
            let then = self.nested(then, self.active.clone(), merge);
            self.code.place(second);
            let otherwise = self.nested(otherwise, self.active.clone(), merge);
            self.code.place(merge);
            [then, otherwise]
        } else {
            let then = self.optional_block(&format!("if {condition}"), then, self.active.clone());
            let otherwise = otherwise.is_empty() || self.optional_block("else", otherwise, self.active.clone());
            [then, otherwise]
        };
        if then || otherwise { Next::Statement } else { Next::Elsewhere }
    }

    /// Writes a block behind an `if` or `else`. Tells whether its end is reached.
    fn optional_block(&mut self, start: &str, block: &Block, active: Option<Variable>) -> bool {
        let end = self.code.new_target();
        let mut reached = false;
        self.braces(&format!("{start} {{ "), end, "", |this| reached = this.nested(block, active, end));
        self.code.line("}");
        reached
    }

    /// A branch where some lanes may go one way and some the other: both are gone, one after
    /// the other, each with a mask.
    fn branch_apart(&mut self, condition: &str, then: &Block, otherwise: &Block) {
        let yes = self.active_of(condition);
        let no = format!("V::without({}, {condition})", self.active_mask());
        let yes = self.new_mask(&yes);
        let no = (!otherwise.is_empty()).then(|| self.new_mask(&no));
        self.masked(then, yes);
        if let Some(no) = no {
            self.masked(otherwise, no);
        }
    }

    /// Writes a block that is left out if no lane of the mask is set.
    fn masked(&mut self, block: &Block, mask: Variable) {
        let any = format!("V::any({})", mask.name);
        if self.code.is_machine() {
            let (first, merge) = (self.code.new_part(), self.code.new_part());
            self.code.jump_if(&any, first);
            self.code.jump(merge);
            self.code.place(first);
            self.nested(block, Some(mask), merge);
            self.code.place(merge);
        } else {
            self.optional_block(&format!("if {any}"), block, Some(mask));
        }
    }

    /// Masks for the lanes of a loop that they leave one by one.
    fn loop_masks(&mut self, statement: &Statement) -> Option<[Variable; 2]> {
        self.divergence.is_divergent(statement).then(|| {
            let mask = self.active_mask();
            [self.new_mask(&mask), self.new_mask(&mask)]
        })
    }

    /// Writes a `for`.
    fn count(&mut self, statement: &Statement, index: ValueID, [start, end]: [ValueID; 2], body: &Block) {
        if let Some(fill) = ByteFill::find(self.kernel, index, body) {
            return self.fill_bytes(&fill, [start, end]);
        }
        let scope = self.scope.len();
        let shape = self.divergence.shape(index);
        let is_row = shape == Shape::Varying;
        let counter = self.new_variable(self.kernel.scalar(index), is_row, &self.operand(is_row, start), None);
        self.values[index.0 as usize] = Some(match shape {
            Shape::Uniform => Data::Uniform(counter.name.clone()),
            Shape::Linear(step) => Data::Linear(counter.name.clone(), step),
            Shape::Varying => Data::Varying(counter.name.clone()),
        });
        let masks = self.loop_masks(statement);
        if self.code.is_machine() {
            let [head, next, exit] = [(); 3].map(|()| self.code.new_part());
            self.code.jump(head);
            self.code.place(head);
            let active = self.count_head(index, end, masks.as_ref(), exit);
            self.loops.push(Loop { next, exit, masks });
            self.nested(body, active, next);
            self.loops.pop();
            self.code.place(next);
            self.increase(&counter);
            self.code.jump(head);
            self.code.place(exit);
        } else {
            let (next, exit) = (self.code.new_target(), self.code.new_target());
            self.braces("", exit, "loop ", |this| {
                let active = this.count_head(index, end, masks.as_ref(), exit);
                this.loops.push(Loop { next, exit, masks });
                this.braces("", next, "", |this| {
                    this.nested(body, active, next);
                });
                this.loops.pop();
                this.increase(&counter);
            });
        }
        self.leave_scope(scope);
    }

    /// Writes the head of each round of a `for`, which goes to `exit` if there is none left.
    /// Gives the lanes that take part in it.
    fn count_head(
        &mut self,
        index: ValueID,
        end: ValueID,
        masks: Option<&[Variable; 2]>,
        exit: Label,
    ) -> Option<Variable> {
        let ty = Self::lane_type(self.kernel.scalar(index));
        let Some([running, round]) = masks else {
            let (index, end) = (self.leading(index), self.leading(end));
            self.code.jump_if(&format!("!<{ty} as Number>::lt({index}, {end})"), exit);
            return self.active.clone();
        };
        let (index, end) = (self.row(index), self.row(end));
        let mask = format!("V::and({}, <{ty} as NumberRows<V>>::lt_row({index}, {end}))", running.name);
        self.assign(running, &mask);
        self.assign(round, &running.name);
        self.code.jump_if(&format!("!V::any({})", running.name), exit);
        Some(self.new_mask(&round.name))
    }

    /// Adds one to a counter.
    fn increase(&mut self, counter: &Variable) {
        let (ty, name) = (Self::lane_type(counter.scalar), &counter.name);
        let raised = if counter.is_row {
            format!("<{ty} as NumberRows<V>>::add_row({name}, Lanes::splat(1))")
        } else {
            format!("<{ty} as Number>::add({name}, 1)")
        };
        self.assign(counter, &raised);
    }

    /// A loop that only fills bytes is one call. (Some lane is active, or nobody would come here.)
    fn fill_bytes(&mut self, fill: &ByteFill, [start, end]: [ValueID; 2]) {
        let (parameter, mask) = (fill.parameter, self.active_mask());
        if let [Some(start), Some(end), Some(bound), Some(byte)] =
            [start, end, fill.bound, fill.byte].map(|id| self.uniform(id))
        {
            self.code.line(format!("Memory::fill_range(p{parameter}, {start}, {end}, {bound}, {byte});"));
            return;
        }
        let [start, end, bound, byte] = [start, end, fill.bound, fill.byte].map(|id| self.row(id));
        self.code.line(format!("Memory::fill_bytes(p{parameter}, {mask}, {start}, {end}, {bound}, {byte});"));
    }

    /// Writes a `while`.
    fn repeat(&mut self, statement: &Statement, head: &Block, condition: ValueID, body: &Block) {
        let scope = self.scope.len();
        let masks = self.loop_masks(statement);
        let before = self.active.clone();
        if self.code.is_machine() {
            let [start, next, exit] = [(); 3].map(|()| self.code.new_part());
            self.code.jump(start);
            self.code.place(start);
            self.round(head, condition, body, Loop { next, exit, masks });
            self.code.place(next);
            self.code.jump(start);
            self.code.place(exit);
        } else {
            let (next, exit) = (self.code.new_target(), self.code.new_target());
            self.braces("", exit, "loop ", |this| {
                this.braces("", next, "", |this| this.round(head, condition, body, Loop { next, exit, masks }));
            });
        }
        self.active = before;
        self.leave_scope(scope);
    }

    /// One round of a `while`, which ends at `next`.
    fn round(&mut self, head: &Block, condition: ValueID, body: &Block, around: Loop) {
        let Loop { next, exit, masks } = around.clone();
        if let Some([running, round]) = &masks {
            self.assign(round, &running.name);
            self.code.jump_if(&format!("!V::any({})", running.name), exit);
            self.active = Some(self.new_mask(&round.name));
        }
        self.loops.push(around);
        self.ends.push(next);
        // The body sees the values of the head, so both are one scope.
        match self.statements(head) {
            Next::Statement => {
                match self.uniform(condition) {
                    Some(condition) => self.code.jump_if(&format!("!{condition}"), exit),
                    None => {
                        let staying = self.leave_unless(&self.row(condition), masks.as_ref());
                        self.code.jump_if(&format!("!V::any({})", staying.name), next);
                        self.active = Some(staying);
                    }
                }
                self.nested(body, self.active.clone(), next);
            }
            Next::End => self.code.fall_through(next),
            Next::Elsewhere => {}
        }
        self.ends.pop();
        self.loops.pop();
    }

    /// Lets the lanes leave a loop where the condition is false. Gives those that are left.
    fn leave_unless(&mut self, condition: &str, masks: Option<&[Variable; 2]>) -> Variable {
        let leaving = self.code.bind(&format!("V::without({}, {condition})", self.active_mask()));
        let staying = self.new_mask(&self.active_of(condition));
        for mask in masks.into_iter().flatten() {
            self.assign(mask, &format!("V::without({}, {leaving})", mask.name));
        }
        staying
    }
}
