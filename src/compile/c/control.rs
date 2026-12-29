//! Statements, and the ways through them.

use super::{CWriter, Dialect};
use crate::ir::*;

impl<'a> CWriter<'a> {
    pub(super) fn block(&mut self, block: &Block) {
        for statement in block {
            self.statement(statement);
        }
    }

    fn statement(&mut self, statement: &Statement) {
        match statement {
            Statement::Let(id, op) => self.assign(*id, op),
            Statement::Texture(ids, op) => self.texture(ids, op),
            Statement::StoreTexture { texture, at, value } => self.store_texture(*texture, at, value),
            Statement::Store { address, value } => self.store(address, *value),
            Statement::StoreLocal { id, index, value } => self.store_local(*id, *index, *value),
            Statement::StoreShared { id, index, value } => self.store_shared(*id, *index, *value),
            Statement::If { condition, then, otherwise } => self.branch(*condition, then, otherwise),
            Statement::For { index, start, end, body } => self.count(*index, *start, *end, body),
            Statement::While { head, condition, body } => self.repeat(head, *condition, body),
            Statement::Break => self.line("break;"),
            Statement::Continue => self.line("continue;"),
            Statement::Return => self.line("return;"),
            Statement::Discard => self.line("discard_fragment();"),
            Statement::Barrier => self.line(self.dialect.barrier()),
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

    fn branch(&mut self, condition: ValueID, then: &Block, otherwise: &Block) {
        self.open(format!("if ({}) {{", self.value(condition)));
        self.block(then);
        if !otherwise.is_empty() {
            self.close("} else {");
            self.indent += 1;
            self.block(otherwise);
        }
        self.close("}");
    }

    fn count(&mut self, index: ValueID, start: ValueID, end: ValueID, body: &Block) {
        let (name, i) = (self.type_name(self.kernel.scalar(index)), self.value(index));
        let (start, end) = (self.value(start), self.value(end));
        self.open(format!("for ({name} {i} = {start}; {i} < {end}; ++{i}) {{"));
        self.block(body);
        self.close("}");
    }

    fn repeat(&mut self, head: &Block, condition: ValueID, body: &Block) {
        self.open("while (true) {");
        // C++ lets compilers assume that loops end, and conclude from that what
        // is not true, such as that an index is inside of its buffer. Loops with
        // atomic operations or fences are excepted, so this has a fence, which
        // orders nothing. (HIP's compiler has an option against the assumption.)
        if self.dialect == Dialect::Metal {
            self.line("atomic_thread_fence(mem_flags::mem_none, memory_order_relaxed, thread_scope_thread);");
        }
        self.block(head);
        if self.constants[condition.0 as usize].is_none_or(|c| c.bits == 0) {
            self.line(format!("if (!{}) break;", self.value(condition)));
        }
        self.block(body);
        self.close("}");
    }
}
