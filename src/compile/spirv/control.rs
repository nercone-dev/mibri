//! Statements, and the ways through them.

use super::grammar::{Capability, MemorySemantics as S, Op as Code, Scope};
use super::{ID, Loop, SPIRVWriter};
use crate::ir::*;

impl<'a> SPIRVWriter<'a> {
    pub(super) fn label(&mut self, id: ID) {
        self.act(Code::Label, &[id]);
    }

    pub(super) fn jump(&mut self, to: ID) {
        self.act(Code::Branch, &[to]);
    }

    /// Writes a block, and tells whether its end is reached.
    pub(super) fn block(&mut self, block: &Block) -> bool {
        block.iter().all(|statement| self.statement(statement))
    }

    /// Writes a statement, and tells whether the next one is reached.
    fn statement(&mut self, statement: &Statement) -> bool {
        match statement {
            Statement::Let(id, op) => self.assign(*id, op),
            Statement::Texture(ids, op) => self.texture(ids, op),
            Statement::StoreTexture { texture, at, value } => self.store_texture(*texture, at, value),
            Statement::Store { address, value } => self.store(address, *value),
            Statement::StoreLocal { id, index, value } => self.store_local(*id, *index, *value),
            Statement::StoreShared { id, index, value } => self.store_shared(*id, *index, *value),
            Statement::If { condition, then, otherwise } => return self.branch(*condition, then, otherwise),
            Statement::For { index, start, end, body } => self.count(*index, *start, *end, body),
            Statement::While { head, condition, body } => self.repeat(head, *condition, body),
            Statement::Break => return self.leave_loop(true),
            Statement::Continue => return self.leave_loop(false),
            Statement::Return => {
                self.act(Code::Return, &[]);
                return false;
            }
            Statement::Discard => self.discard(),
            Statement::Barrier => self.barrier(),
            Statement::TileZero(id) => self.clear_tile(*id),
            Statement::TileLoad { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, true);
            }
            Statement::TileStore { tile, place, stride, transposed } => {
                self.move_tile(*tile, place, *stride, *transposed, false);
            }
            Statement::TileMultiply { accumulator, a, b } => self.multiply_tiles(*accumulator, *a, *b),
        }
        true
    }

    /// Writes both ways of a branch, and tells whether its end is reached.
    fn branch(&mut self, condition: ValueID, then: &Block, otherwise: &Block) -> bool {
        let (first, second, merge) = (self.id(), self.id(), self.id());
        let condition = self.value(condition);
        let second_or_merge = if otherwise.is_empty() { merge } else { second };
        self.act(Code::SelectionMerge, &[merge, 0]);
        self.act(Code::BranchConditional, &[condition, first, second_or_merge]);
        self.label(first);
        let mut reached = self.block(then);
        if reached {
            self.jump(merge);
        }
        if otherwise.is_empty() {
            reached = true;
        } else {
            self.label(second);
            if self.block(otherwise) {
                self.jump(merge);
                reached = true;
            }
        }
        self.label(merge);
        if !reached {
            self.act(Code::Unreachable, &[]);
        }
        reached
    }

    fn count(&mut self, index: ValueID, start: ValueID, end: ValueID, body: &Block) {
        let scalar = self.kernel.scalar(index);
        let (ty, bool) = (self.scalar_type(scalar), self.scalar_type(Scalar::Bool));
        let variable = self.variable(ty);
        self.act(Code::Store, &[variable, self.value(start)]);
        let end = self.value(end);
        let [head, check, inside, next, exit] = std::array::from_fn(|_| self.id());
        self.jump(head);
        self.label(head);
        self.act(Code::LoopMerge, &[exit, next, 0]);
        self.jump(check);
        self.label(check);
        let i = self.result(Code::Load, ty, &[variable]);
        let less = if scalar.is_signed() { Code::SLessThan } else { Code::ULessThan };
        let more = self.result(less, bool, &[i, end]);
        self.act(Code::BranchConditional, &[more, inside, exit]);
        self.label(inside);
        self.values[index.0 as usize] = Some(i);
        self.loops.push(Loop { exit, next });
        if self.block(body) {
            self.jump(next);
        }
        self.loops.pop();
        self.label(next);
        let one = self.integer(scalar, 1);
        let i = self.result(Code::Load, ty, &[variable]);
        let raised = self.result(Code::IAdd, ty, &[i, one]);
        self.act(Code::Store, &[variable, raised]);
        self.jump(head);
        self.label(exit);
    }

    fn repeat(&mut self, head: &Block, condition: ValueID, body: &Block) {
        let [start, first, inside, next, exit] = std::array::from_fn(|_| self.id());
        self.jump(start);
        self.label(start);
        self.act(Code::LoopMerge, &[exit, next, 0]);
        self.jump(first);
        self.label(first);
        self.loops.push(Loop { exit, next });
        if self.block(head) {
            self.act(Code::BranchConditional, &[self.value(condition), inside, exit]);
            self.label(inside);
            if self.block(body) {
                self.jump(next);
            }
        }
        self.loops.pop();
        self.label(next);
        self.jump(start);
        self.label(exit);
    }

    /// Writes a jump out of a round, and tells whether the next statement is
    /// reached.
    fn leave_loop(&mut self, is_break: bool) -> bool {
        let Some(Loop { exit, next }) = self.loops.last().copied() else { return true };
        self.jump(if is_break { exit } else { next });
        false
    }

    /// Does something only if the condition holds.
    pub(super) fn only_if(&mut self, condition: ID, f: impl FnOnce(&mut Self)) {
        let (then, merge) = (self.id(), self.id());
        self.act(Code::SelectionMerge, &[merge, 0]);
        self.act(Code::BranchConditional, &[condition, then, merge]);
        self.label(then);
        f(self);
        self.jump(merge);
        self.label(merge);
    }

    /// Keeps the pixel from being written.
    pub(super) fn discard(&mut self) {
        self.capability(Capability::DemoteToHelperInvocation);
        self.before_1_6("SPV_EXT_demote_to_helper_invocation");
        self.act(Code::DemoteToHelperInvocation, &[]);
    }

    fn barrier(&mut self) {
        let mut semantics = S::ACQUIRE_RELEASE | S::UNIFORM_MEMORY | S::WORKGROUP_MEMORY | S::IMAGE_MEMORY;
        if self.vulkan_memory() {
            semantics |= S::MAKE_AVAILABLE | S::MAKE_VISIBLE;
        }
        let scope = self.word(Scope::Workgroup as u32);
        let semantics = self.word(semantics);
        self.act(Code::ControlBarrier, &[scope, scope, semantics]);
    }
}
