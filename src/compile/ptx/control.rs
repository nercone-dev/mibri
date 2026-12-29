//! Statements, and the ways through them.

use super::{Loop, PTXWriter};
use crate::ir::*;

impl<'a> PTXWriter<'a> {
    fn new_label(&mut self) -> u32 {
        self.labels += 1;
        self.labels
    }

    fn label(&mut self, label: u32) {
        self.out += &format!("L{label}:\n");
    }

    fn jump(&mut self, to: u32) {
        self.line(format!("bra L{to};"));
    }

    pub(super) fn block(&mut self, block: &Block) {
        for statement in block {
            self.statement(statement);
        }
    }

    fn statement(&mut self, statement: &Statement) {
        match statement {
            Statement::Let(id, op) => self.assign(*id, op),
            Statement::Store { address, value } => self.store(address, *value),
            Statement::StoreLocal { id, index, value } => self.store_local(*id, *index, *value),
            Statement::StoreShared { id, index, value } => self.store_shared(*id, *index, *value),
            Statement::If { condition, then, otherwise } => self.branch(*condition, then, otherwise),
            Statement::For { index, start, end, body } => self.count(*index, *start, *end, body),
            Statement::While { head, condition, body } => self.repeat(head, *condition, body),
            Statement::Break => self.leave_loop(true),
            Statement::Continue => self.leave_loop(false),
            Statement::Return => self.line("ret;"),
            Statement::Barrier => self.line("bar.sync 0;"),
            Statement::TileZero(id) => self.clear_tile(*id),
            Statement::TileLoad { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, true);
            }
            Statement::TileStore { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, false);
            }
            Statement::TileMultiply { accumulator, a, b } => self.multiply_tiles(*accumulator, *a, *b),
            Statement::Texture(..) | Statement::StoreTexture { .. } | Statement::Discard => {
                unreachable!("textures are memory for this target, and shaders are parts of kernels")
            }
        }
    }

    fn branch(&mut self, condition: ValueID, then: &Block, otherwise: &Block) {
        let condition = self.operand(condition);
        let (second, end) = (self.new_label(), self.new_label());
        self.line(format!("@!{condition} bra L{second};"));
        self.block(then);
        if !otherwise.is_empty() {
            self.jump(end);
        }
        self.label(second);
        self.block(otherwise);
        self.label(end);
    }

    fn count(&mut self, index: ValueID, start: ValueID, end: ValueID, body: &Block) {
        let scalar = self.kernel.scalar(index);
        let (ty, i) = (Self::type_name(scalar), format!("%v{}", index.0));
        let (start, end) = (self.operand(start), self.value(end));
        let (head, next, exit) = (self.new_label(), self.new_label(), self.new_label());
        let done = self.register("p");
        self.line(format!("mov.{} {i}, {start};", Self::untyped(scalar)));
        self.label(head);
        self.line(format!("setp.ge.{ty} {done}, {i}, {end};"));
        self.line(format!("@{done} bra L{exit};"));
        self.loops.push(Loop { exit, next });
        self.block(body);
        self.loops.pop();
        self.label(next);
        self.line(format!("add.{ty} {i}, {i}, 1;"));
        self.jump(head);
        self.label(exit);
    }

    fn repeat(&mut self, head: &Block, condition: ValueID, body: &Block) {
        let (start, exit) = (self.new_label(), self.new_label());
        self.label(start);
        self.loops.push(Loop { exit, next: start });
        self.block(head);
        let condition = self.operand(condition);
        self.line(format!("@!{condition} bra L{exit};"));
        self.block(body);
        self.loops.pop();
        self.jump(start);
        self.label(exit);
    }

    fn leave_loop(&mut self, is_break: bool) {
        if let Some(Loop { exit, next }) = self.loops.last().copied() {
            self.jump(if is_break { exit } else { next });
        }
    }
}
