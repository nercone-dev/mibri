//! Shaders without `return`.

use super::Builder;
use crate::ir::*;

impl Builder {
    /// Turns every `Return` in `block` into leaving the block: it becomes the body of a loop with
    /// a single round.
    pub fn contain_exits(&mut self, block: Block) -> Block {
        if !Self::returns(&block) {
            return block;
        }
        // Says to the loops around a `Return` that they have to end, too.
        let done = self.local(Scalar::Bool, None);
        self.open();
        let no = self.constant(Constant::bool(false));
        self.push(Statement::StoreLocal { id: done, index: None, value: no });
        self.open();
        let condition = self.constant(Constant::bool(true));
        let head = self.close();
        self.open();
        self.replace_returns(block, done);
        self.push(Statement::Break);
        let body = self.close();
        self.push(Statement::While { head, condition, body });
        self.close()
    }

    fn returns(block: &Block) -> bool {
        block.iter().any(|s| s.contains(&|s| matches!(s, Statement::Return)))
    }

    fn replace_returns(&mut self, block: Block, done: LocalID) {
        for mut statement in block {
            if matches!(statement, Statement::Return) {
                let yes = self.constant(Constant::bool(true));
                self.push(Statement::StoreLocal { id: done, index: None, value: yes });
                self.push(Statement::Break);
                continue;
            }
            if let Statement::While { head, .. } = &statement
                && Self::returns(head)
            {
                self.error("`return` cannot stand in the condition of a loop");
            }
            let is_loop = matches!(statement, Statement::For { .. } | Statement::While { .. });
            let mut leaves = false;
            for inner in statement.blocks_mut().into_iter().flatten().filter(|block| Self::returns(block)) {
                leaves = true;
                self.open();
                self.replace_returns(std::mem::take(inner), done);
                *inner = self.close();
            }
            self.push(statement);
            if is_loop && leaves {
                let condition = self.emit(Scalar::Bool, Op::LoadLocal { id: done, index: None });
                self.push(Statement::If { condition, then: vec![Statement::Break], otherwise: Vec::new() });
            }
        }
    }
}
