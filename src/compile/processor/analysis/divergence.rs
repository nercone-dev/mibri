//! What differs between the lanes of a subgroup.

use super::StatementKey;
use crate::ir::*;
use std::collections::{HashMap, HashSet};

/// How a value differs between the lanes of a subgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// The same in all lanes.
    Uniform,
    /// More by this number from each lane to the next, wrapping.
    Linear(u32),
    Varying,
}

/// What differs between the lanes of a subgroup: values, and the ways that lanes take.
pub struct Divergence<'a> {
    kernel: &'a Kernel,
    lanes: u32,
    constants: Vec<Option<Constant>>,
    shapes: Vec<Shape>,
    varying_locals: Vec<bool>,
    /// Loops that lanes leave at different times.
    divergent_loops: HashSet<StatementKey>,
    /// Whether lanes return at different times.
    divergent_return: bool,
    /// Writes to variables that may change them for all lanes: the others
    /// write them before they read them.
    whole_stores: HashSet<StatementKey>,
    /// The kernel and the loops around the statement being looked at.
    around: Vec<Enclosing>,
    /// How many branches and loops around that statement only some lanes may be in.
    splits: u32,
    /// Variables that live in one block, see [`homes`](Self::homes).
    homes: HashMap<StatementKey, Vec<LocalID>>,
    /// The `splits` around the home of each variable, or none if it has no home.
    splits_around_home: Vec<u32>,
}

/// A loop or, at the bottom, the kernel around a statement.
struct Enclosing {
    key: StatementKey,
    /// Whether lanes may take different ways between it and the next one.
    is_split: bool,
}

impl<'a> Divergence<'a> {
    pub fn of(kernel: &'a Kernel, lanes: u32) -> Self {
        let mut divergence = Self {
            kernel,
            lanes,
            constants: kernel.constants(),
            shapes: vec![Shape::Uniform; kernel.values.len()],
            varying_locals: kernel.locals.iter().map(|local| local.length.is_some() && lanes > 1).collect(),
            divergent_loops: HashSet::new(),
            divergent_return: false,
            whole_stores: HashSet::new(),
            around: vec![Enclosing { key: StatementKey::KERNEL, is_split: false }],
            splits: 0,
            homes: Self::homes(&kernel.body),
            splits_around_home: vec![0; kernel.locals.len()],
        };
        // Everything is uniform until shown otherwise; what is shown for one
        // statement may matter for those before it.
        loop {
            let known = divergence.facts();
            divergence.block(&kernel.body);
            if known == divergence.facts() {
                break;
            }
        }
        divergence.find_whole_stores(&kernel.body);
        divergence
    }

    /// Variables that only live in one block, which writes them first, by the first statement of
    /// that block. Lanes that are not in the block cannot see what they hold.
    pub fn homes(body: &Block) -> HashMap<StatementKey, Vec<LocalID>> {
        let (mut all, mut homes) = (HashMap::new(), HashMap::new());
        Self::count_accesses(body, &mut all);
        Self::find_homes(body, &all, &mut homes);
        homes
    }

    pub fn shape(&self, value: ValueID) -> Shape {
        self.shapes[value.0 as usize]
    }

    pub fn is_uniform(&self, value: ValueID) -> bool {
        self.shape(value) == Shape::Uniform
    }

    pub fn is_local_varying(&self, local: LocalID) -> bool {
        self.varying_locals[local.0 as usize]
    }

    /// Whether lanes leave a loop at different times.
    pub fn is_divergent(&self, statement: &Statement) -> bool {
        self.divergent_loops.contains(&StatementKey::of(statement))
    }

    /// Whether lanes return at different times.
    pub fn returns_diverge(&self) -> bool {
        self.divergent_return
    }

    /// Whether a write to a variable needs not keep what it holds for lanes
    /// that are not active.
    pub fn is_whole_store(&self, statement: &Statement) -> bool {
        self.whole_stores.contains(&StatementKey::of(statement))
    }

    /// Whether lanes can leave the block around `statement` inside of it.
    pub fn leaves_block(statement: &Statement) -> bool {
        fn leaves(statement: &Statement, in_loop: bool) -> bool {
            match statement {
                Statement::Return => true,
                Statement::Break | Statement::Continue => !in_loop,
                _ => {
                    let in_loop = in_loop || matches!(statement, Statement::For { .. } | Statement::While { .. });
                    statement.blocks().into_iter().flatten().flatten().any(|s| leaves(s, in_loop))
                }
            }
        }
        leaves(statement, false)
    }

    /// How much is known to differ. It only ever becomes more.
    fn facts(&self) -> (usize, usize, bool) {
        let locals = self.varying_locals.iter().filter(|varying| **varying).count();
        (locals, self.divergent_loops.len(), self.divergent_return)
    }

    fn block(&mut self, block: &Block) {
        if let Some(own) = block.first().and_then(|first| self.homes.get(&StatementKey::of(first))) {
            own.iter().for_each(|id| self.splits_around_home[id.0 as usize] = self.splits);
        }
        for statement in block {
            self.statement(statement);
        }
    }

    fn statement(&mut self, statement: &Statement) {
        match statement {
            Statement::Let(id, op) => self.shapes[id.0 as usize] = self.shape_of(*id, op),
            Statement::StoreLocal { id, index: None, value } => {
                // (Who is not in the home of the variable does not see that others change it.)
                let is_split = self.splits > self.splits_around_home[id.0 as usize];
                self.varying_locals[id.0 as usize] |= is_split || !self.is_uniform(*value);
            }
            Statement::If { condition, then, otherwise } => {
                self.inside(!self.is_uniform(*condition), |this| {
                    this.block(then);
                    this.block(otherwise);
                });
            }
            Statement::For { index, start, end, body } => {
                self.shapes[index.0 as usize] = self.shape(*start);
                if !self.is_uniform(*start) || !self.is_uniform(*end) {
                    self.divergent_loops.insert(StatementKey::of(statement));
                }
                self.inside_loop(statement, |this| this.block(body));
            }
            Statement::While { head, condition, body } => self.inside_loop(statement, |this| {
                this.block(head);
                if !this.is_uniform(*condition) {
                    this.divergent_loops.insert(StatementKey::of(statement));
                }
                this.block(body);
            }),
            Statement::Break | Statement::Continue => self.leave_loop(),
            Statement::Return => self.leave_kernel(),
            _ => {}
        }
    }

    /// Goes through a part of the kernel that only some of the lanes may be in, if `is_split`.
    fn inside(&mut self, is_split: bool, body: impl FnOnce(&mut Self)) {
        let innermost = self.around.len() - 1;
        let before = self.around[innermost].is_split;
        self.around[innermost].is_split |= is_split;
        self.splits += is_split as u32;
        body(self);
        self.splits -= is_split as u32;
        self.around[innermost].is_split = before;
    }

    fn inside_loop(&mut self, statement: &Statement, body: impl FnOnce(&mut Self)) {
        let key = StatementKey::of(statement);
        self.inside(self.divergent_loops.contains(&key), |this| {
            this.around.push(Enclosing { key, is_split: false });
            body(this);
            this.around.pop();
        });
    }

    /// Notes a `break` or `continue`.
    fn leave_loop(&mut self) {
        if let Some(innermost) = self.around.last()
            && innermost.is_split
        {
            self.divergent_loops.insert(innermost.key);
        }
    }

    /// Notes a `return`. If lanes return at different times, they also leave
    /// all the loops around at different times.
    fn leave_kernel(&mut self) {
        let [kernel, loops @ ..] = self.around.as_slice() else { return };
        if self.divergent_return
            || kernel.is_split
            || loops.iter().any(|l| l.is_split || self.divergent_loops.contains(&l.key))
        {
            self.divergent_return = true;
            self.divergent_loops.extend(loops.iter().map(|l| l.key));
        }
    }

    fn shape_of(&self, id: ValueID, op: &Op) -> Shape {
        if self.lanes == 1 {
            return Shape::Uniform;
        }
        let uniform_if = |is_uniform: bool| if is_uniform { Shape::Uniform } else { Shape::Varying };
        match *op {
            Op::Builtin(Builtin::Lane) => Shape::Linear(1),
            Op::Builtin(Builtin::LocalID(axis)) => self.shape_of_position(axis as usize),
            Op::Atomic { .. } | Op::CompareExchange { .. } => Shape::Varying,
            Op::Subgroup(SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd, _) => Shape::Varying,
            Op::Subgroup(..) | Op::Any(_) | Op::All(_) => Shape::Uniform,
            Op::Shuffle(a, lane) => uniform_if(self.is_uniform(a) || self.is_uniform(lane)),
            Op::LoadLocal { id, index: None } => uniform_if(!self.is_local_varying(id)),
            Op::LoadLocal { index: Some(_), .. } => Shape::Varying,
            mut op => self.linear_shape(id, &op).unwrap_or_else(|| {
                let mut is_uniform = true;
                op.operands(&mut |operand| is_uniform &= self.is_uniform(*operand));
                uniform_if(is_uniform)
            }),
        }
    }

    /// The shape of a position in the workgroup along an axis.
    fn shape_of_position(&self, axis: usize) -> Shape {
        let size = self.kernel.workgroup;
        // Invocations between two steps along the axis.
        let below: u32 = size[..axis].iter().product();
        if size[axis] == 1 || below.is_multiple_of(self.lanes) {
            Shape::Uniform
        } else if below == 1 && size[axis].is_multiple_of(self.lanes) {
            Shape::Linear(1)
        } else {
            Shape::Varying
        }
    }

    /// The shape of what is computed of numbers that are [`Shape::Linear`], as far as it is linear, too. Only
    /// for 32 bits.
    fn linear_shape(&self, id: ValueID, op: &Op) -> Option<Shape> {
        use Shape::{Linear, Uniform};
        let is_word = |id: ValueID| matches!(self.kernel.scalar(id), Scalar::U32 | Scalar::I32);
        if !is_word(id) {
            return None;
        }
        let constant = |id: ValueID| self.constants[id.0 as usize].map(|constant| constant.bits as u32);
        let shape = match *op {
            Op::Binary(BinaryOp::Add, a, b) => match (self.shape(a), self.shape(b)) {
                (Linear(a), Linear(b)) => Linear(a.wrapping_add(b)),
                (Linear(step), Uniform) | (Uniform, Linear(step)) => Linear(step),
                _ => return None,
            },
            Op::Binary(BinaryOp::Sub, a, b) => match (self.shape(a), self.shape(b)) {
                (Linear(a), Linear(b)) => Linear(a.wrapping_sub(b)),
                (Linear(step), Uniform) => Linear(step),
                (Uniform, Linear(step)) => Linear(step.wrapping_neg()),
                _ => return None,
            },
            Op::Binary(BinaryOp::Mul, a, b) => match (self.shape(a), constant(b), self.shape(b), constant(a)) {
                (Linear(step), Some(by), ..) | (.., Linear(step), Some(by)) => Linear(step.wrapping_mul(by)),
                _ => return None,
            },
            Op::Binary(BinaryOp::Shl, a, b) => match (self.shape(a), constant(b)) {
                (Linear(step), Some(by)) => Linear(step.wrapping_shl(by)),
                _ => return None,
            },
            Op::Cast(a) | Op::Bitcast(a) if is_word(a) => self.shape(a),
            _ => return None,
        };
        Some(if shape == Linear(0) { Uniform } else { shape })
    }

    /// How often statements read or write each variable.
    fn count_accesses(block: &[Statement], counts: &mut HashMap<LocalID, u32>) {
        for statement in block {
            if let Statement::StoreLocal { id, .. } | Statement::Let(_, Op::LoadLocal { id, .. }) = statement {
                *counts.entry(*id).or_default() += 1;
            }
            statement.blocks().into_iter().flatten().for_each(|block| Self::count_accesses(block, counts));
        }
    }

    fn find_homes(block: &Block, all: &HashMap<LocalID, u32>, homes: &mut HashMap<StatementKey, Vec<LocalID>>) {
        let Some(first) = block.first() else { return };
        let mut own = Vec::new();
        let mut counts = HashMap::new();
        Self::count_accesses(block, &mut counts);
        let mut seen = HashMap::new();
        for statement in block {
            if let Statement::StoreLocal { id, index: None, .. } = statement
                && !seen.contains_key(id)
                && counts.get(id) == all.get(id)
            {
                own.push(*id);
            }
            Self::count_accesses(std::slice::from_ref(statement), &mut seen);
        }
        if !own.is_empty() {
            homes.insert(StatementKey::of(first), own);
        }
        for statement in block {
            statement.blocks().into_iter().flatten().for_each(|block| Self::find_homes(block, all, homes));
        }
    }

    /// Finds the writes that need not keep anything for lanes that are not active.
    fn find_whole_stores(&mut self, block: &Block) {
        let own = block.first().and_then(|first| self.homes.get(&StatementKey::of(first)));
        if let Some(own) = own.map(|own| own.iter().copied().collect()) {
            self.mark_whole_stores(block, &own);
        }
        for statement in block {
            statement.blocks().into_iter().flatten().for_each(|block| self.find_whole_stores(block));
        }
    }

    /// Notes the writes that all lanes of the block do together.
    fn mark_whole_stores(&mut self, block: &Block, own: &HashSet<LocalID>) {
        for statement in block {
            let is_together = match statement {
                Statement::StoreLocal { id, index: None, .. } => {
                    if own.contains(id) {
                        self.whole_stores.insert(StatementKey::of(statement));
                    }
                    continue;
                }
                Statement::If { condition, .. } => self.is_uniform(*condition),
                Statement::For { .. } | Statement::While { .. } => !self.is_divergent(statement),
                _ => continue,
            };
            if is_together {
                statement.blocks().into_iter().flatten().for_each(|block| self.mark_whole_stores(block, own));
            }
        }
    }
}
