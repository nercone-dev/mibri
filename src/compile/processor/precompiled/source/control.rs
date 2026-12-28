//! Statements, and the ways that lanes take through them.

use super::{Data, Held, Label, Loop, Next, RustWriter, Variable};
use crate::compile::processor::analysis::{Analysis, Shape};
use crate::ir::*;

impl<'a> RustWriter<'a> {
    /// Writes a block, and tells whether its end is reached.
    pub(super) fn block(&mut self, block: &Block) -> bool {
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
            Statement::Barrier => self.barrier(self.uses.barrier(statement)),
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
    pub(super) fn nested(&mut self, block: &Block, active: Option<Variable>, end: Label) -> bool {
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

    pub(super) fn count(&mut self, statement: &Statement, index: ValueID, start: ValueID, end: ValueID, body: &Block) {
        if let Some((slot, bound, byte)) = self.analysis.byte_fill(index, body) {
            let mask = self.active_mask();
            let [start, end, bound, byte] = [start, end, bound, byte].map(|id| self.row(id));
            self.line(format!("Memory::fill_bytes(p{slot}, {mask}, {start}, {end}, {bound}, {byte});"));
            return;
        }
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
    pub(super) fn round(&mut self, head: &Block, condition: ValueID, body: &Block, around: Loop) {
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

    /// Leaves the function and lets it be entered again here, at a position of the kernel.
    /// Only what is read after it goes through the context.
    fn barrier(&mut self, position: u32) {
        let mut recalled = Vec::new();
        for Variable { name, held } in self.scope.clone() {
            // (What nobody wrote yet is zero, as is every variable when the function is entered.)
            if self.spans.get(&name).is_some_and(|span| span.last < position || span.first > position) {
                continue;
            }
            let known = self.kept.iter().find(|(kept, _)| *kept == name).map(|(_, offset)| *offset);
            let offset = known.unwrap_or_else(|| {
                let size = if held.is_row { Self::lane_size(held.scalar) * self.lanes } else { 8 };
                let offset = self.context_size.next_multiple_of(size.min(64));
                self.context_size = offset + size;
                self.kept.push((name.clone(), offset));
                offset
            });
            self.line(format!("Memory::keep(context.add({offset}), {name});"));
            recalled.push(format!("{name} = Memory::recall(context.add({offset}));"));
        }
        let resume = self.new_part();
        if let Label::Part(part) = resume {
            self.line(format!("return {part};"));
        }
        self.place(resume);
        recalled.into_iter().for_each(|line| self.line(line));
    }
}
