//! Statements, and the ways through them.

use super::PTXWriter;
use crate::ir::*;
use std::fmt::Write;

impl<'a> PTXWriter<'a> {
    fn label(&mut self) -> u32 {
        self.labels += 1;
        self.labels
    }

    fn mark(&mut self, label: u32) {
        // Writing to a string cannot fail.
        let _ = writeln!(self.out, "L{label}:");
    }

    pub(super) fn block(&mut self, block: &Block) {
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
            Statement::TileZero(id) => self.clear_tile(*id),
            Statement::TileLoad { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, true);
            }
            Statement::TileStore { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, false);
            }
            Statement::TileMultiply { accumulator, a, b } => self.multiply_tiles(*accumulator, *a, *b),
        }
    }
}
