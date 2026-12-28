//! Statements.

use super::CWriter;
use crate::ir::*;

impl<'a> CWriter<'a> {
    pub(super) fn block(&mut self, block: &Block) {
        for statement in block {
            self.statement(statement);
        }
    }

    fn statement(&mut self, statement: &Statement) {
        match statement {
            Statement::Let(_, Op::Constant(_)) => {}
            Statement::Let(id, op) => self.assign(*id, op),
            Statement::Texture(ids, op) => self.texture(ids, op),
            Statement::StoreTexture { texture, at, value } => self.store_texture(*texture, at, value),
            Statement::Store { address, value } => self.store(address, *value),
            Statement::StoreLocal { id, index, value } => {
                let value = self.value(*value);
                match index {
                    Some(index) => self.line(format!("l{}[{}] = {value};", id.0, self.value(*index))),
                    None => self.line(format!("l{} = {value};", id.0)),
                }
            }
            Statement::StoreShared { id, index, value } => {
                self.line(format!("s{}[{}] = {};", id.0, self.value(*index), self.value(*value)));
            }
            Statement::If { condition, then, otherwise } => {
                self.open(format!("if ({}) {{", self.value(*condition)));
                self.block(then);
                if !otherwise.is_empty() {
                    self.close("} else {");
                    self.indent += 1;
                    self.block(otherwise);
                }
                self.close("}");
            }
            Statement::For { index, start, end, body } => {
                let (name, i) = (self.type_name(self.kernel.scalar(*index)), self.value(*index));
                let (start, end) = (self.value(*start), self.value(*end));
                self.open(format!("for ({name} {i} = {start}; {i} < {end}; ++{i}) {{"));
                self.block(body);
                self.close("}");
            }
            Statement::While { head, condition, body } => {
                self.open("while (true) {");
                // C++ lets compilers believe that loops end, and take what ends
                // them for true: also that an index is inside of its buffer. It
                // makes an exception for loops with atomic operations and
                // fences. This one orders nothing. (HIP's compiler is told not
                // to believe it.)
                if self.metal() {
                    self.line("atomic_thread_fence(mem_flags::mem_none, memory_order_relaxed, thread_scope_thread);");
                }
                self.block(head);
                if self.constants[condition.0 as usize].is_none_or(|c| c.bits == 0) {
                    self.line(format!("if (!{}) break;", self.value(*condition)));
                }
                self.block(body);
                self.close("}");
            }
            Statement::Break => self.line("break;"),
            Statement::Continue => self.line("continue;"),
            Statement::Return => self.line("return;"),
            Statement::Discard => self.line("discard_fragment();"),
            Statement::Barrier if self.metal() => self.line(
                "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device | mem_flags::mem_texture);",
            ),
            Statement::Barrier => self.line("__syncthreads();"),
            Statement::TileZero(id) => self.clear_tile(*id),
            Statement::TileLoad { tile, place, stride, transposed } => {
                self.move_tile("load", *tile, place, *stride, *transposed);
            }
            Statement::TileStore { tile, place, stride, transposed } => {
                self.move_tile("store", *tile, place, *stride, *transposed);
            }
            Statement::TileMultiply { accumulator, a, b } => self.multiply_tiles(*accumulator, *a, *b),
        }
    }
}
