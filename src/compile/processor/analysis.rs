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

/// Finds out what differs between lanes, and what has to outlive a barrier.
pub struct Analysis<'a> {
    kernel: &'a Kernel,
    lanes: u32,
    constants: Vec<Option<Constant>>,
    shapes: Vec<Shape>,
    varying_locals: Vec<bool>,
    /// Loops that lanes leave at different times.
    divergent_loops: HashSet<usize>,
    /// Whether lanes return at different times.
    divergent_return: bool,
    /// Values used after a barrier that they were computed before.
    kept: Vec<bool>,
    /// Writes to variables that may change them for all lanes: the others
    /// write them before they read them.
    whole_stores: HashSet<usize>,
}

/// A loop or, at the bottom, the function around a statement.
struct Around {
    key: usize,
    /// Whether lanes may take different ways between it and the next one.
    varying: bool,
}

impl<'a> Analysis<'a> {
    pub fn new(kernel: &'a Kernel, lanes: u32) -> Self {
        let mut analysis = Self {
            kernel,
            lanes,
            constants: kernel.constants(),
            shapes: vec![Shape::Uniform; kernel.values.len()],
            varying_locals: kernel.locals.iter().map(|local| local.length.is_some()).collect(),
            divergent_loops: HashSet::new(),
            divergent_return: false,
            kept: vec![false; kernel.values.len()],
            whole_stores: HashSet::new(),
        };
        // Everything is uniform until shown otherwise; what is shown for one
        // statement may matter for those before it.
        loop {
            let known = analysis.facts();
            let mut around = vec![Around { key: 0, varying: false }];
            analysis.block(&kernel.body, &mut around);
            if known == analysis.facts() {
                break;
            }
        }
        let mut accesses = HashMap::new();
        Self::count_accesses(&kernel.body, &mut accesses);
        analysis.find_whole_stores(&kernel.body, &accesses);
        if kernel.contains(&|s| matches!(s, Statement::Barrier)) {
            Spans::find(kernel, &mut analysis.kept);
        }
        analysis
    }

    /// How much is known to differ. It only ever becomes more.
    fn facts(&self) -> (usize, usize, bool) {
        let locals = self.varying_locals.iter().filter(|varying| **varying).count();
        (locals, self.divergent_loops.len(), self.divergent_return)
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

    /// Finds variables that only live in one block, which writes them first:
    /// lanes that are not in the block cannot see what they hold.
    fn find_whole_stores(&mut self, block: &Block, all: &HashMap<LocalID, u32>) {
        let mut own = HashSet::new();
        let mut counts = HashMap::new();
        Self::count_accesses(block, &mut counts);
        let mut seen = HashMap::new();
        for statement in block {
            if let Statement::StoreLocal { id, index: None, .. } = statement
                && !seen.contains_key(id)
                && counts.get(id) == all.get(id)
            {
                own.insert(*id);
            }
            Self::count_accesses(std::slice::from_ref(statement), &mut seen);
        }
        if !own.is_empty() {
            self.mark_whole_stores(block, &own);
        }
        for statement in block {
            statement.blocks().into_iter().flatten().for_each(|block| self.find_whole_stores(block, all));
        }
    }

    /// Notes the writes that all lanes of the block do together.
    fn mark_whole_stores(&mut self, block: &Block, own: &HashSet<LocalID>) {
        for statement in block {
            let together = match statement {
                Statement::StoreLocal { id, index: None, .. } => {
                    if own.contains(id) {
                        self.whole_stores.insert(Self::key(statement));
                    }
                    continue;
                }
                Statement::If { condition, .. } => self.is_uniform(*condition),
                Statement::For { .. } | Statement::While { .. } => !self.is_divergent(statement),
                _ => continue,
            };
            if together {
                statement.blocks().into_iter().flatten().for_each(|block| self.mark_whole_stores(block, own));
            }
        }
    }

    /// Whether a write to a variable needs not keep what it holds for lanes
    /// that are not active.
    pub fn is_whole_store(&self, statement: &Statement) -> bool {
        self.whole_stores.contains(&Self::key(statement))
    }

    /// Whether lanes can leave the block around `statement` inside of it.
    pub fn leaves(statement: &Statement, in_loop: bool) -> bool {
        match statement {
            Statement::Return => true,
            Statement::Break | Statement::Continue => !in_loop,
            _ => {
                let in_loop = in_loop || matches!(statement, Statement::For { .. } | Statement::While { .. });
                statement.blocks().into_iter().flatten().flatten().any(|s| Self::leaves(s, in_loop))
            }
        }
    }

    pub fn key(statement: &Statement) -> usize {
        std::ptr::from_ref(statement) as usize
    }

    pub fn shape(&self, value: ValueID) -> Shape {
        self.shapes[value.0 as usize]
    }

    pub fn is_local_varying(&self, local: LocalID) -> bool {
        self.varying_locals[local.0 as usize]
    }

    pub fn is_divergent(&self, statement: &Statement) -> bool {
        self.divergent_loops.contains(&Self::key(statement))
    }

    pub fn returns_diverge(&self) -> bool {
        self.divergent_return
    }

    /// Whether the value must survive a barrier. (The interpreter keeps all of
    /// them.)
    #[allow(dead_code)]
    pub fn is_kept(&self, value: ValueID) -> bool {
        self.kept[value.0 as usize]
    }

    pub fn constant(&self, value: ValueID) -> Option<Constant> {
        self.constants[value.0 as usize]
    }

    fn is_uniform(&self, value: ValueID) -> bool {
        self.shape(value) == Shape::Uniform
    }

    fn block(&mut self, block: &Block, around: &mut Vec<Around>) {
        for statement in block {
            self.statement(statement, around);
        }
    }

    /// Notes a `break` or `continue`.
    fn leave_loop(&mut self, around: &[Around]) {
        if let Some(innermost) = around.last()
            && innermost.varying
        {
            self.divergent_loops.insert(innermost.key);
        }
    }

    /// Notes a `return`. If lanes return at different times, they also leave
    /// all the loops around at different times.
    fn leave_function(&mut self, around: &[Around]) {
        let [function, loops @ ..] = around else { return };
        if self.divergent_return
            || function.varying
            || loops.iter().any(|l| l.varying || self.divergent_loops.contains(&l.key))
        {
            self.divergent_return = true;
            self.divergent_loops.extend(loops.iter().map(|l| l.key));
        }
    }

    fn inside(&mut self, varying: bool, around: &mut Vec<Around>, body: impl FnOnce(&mut Self, &mut Vec<Around>)) {
        let before = around.last().is_some_and(|a| a.varying);
        if let Some(last) = around.last_mut() {
            last.varying |= varying;
        }
        body(self, around);
        if let Some(last) = around.last_mut() {
            last.varying = before;
        }
    }

    fn statement(&mut self, statement: &Statement, around: &mut Vec<Around>) {
        match statement {
            Statement::Let(id, op) => self.shapes[id.0 as usize] = self.operation(*id, op),
            Statement::StoreLocal { id, index: None, value } => {
                let varying = !self.is_uniform(*value)
                    || around.iter().any(|a| a.varying || self.divergent_loops.contains(&a.key));
                self.varying_locals[id.0 as usize] |= varying;
            }
            Statement::If { condition, then, otherwise } => {
                let varying = !self.is_uniform(*condition);
                self.inside(varying, around, |this, around| {
                    this.block(then, around);
                    this.block(otherwise, around);
                });
            }
            Statement::For { index, start, end, body } => {
                self.shapes[index.0 as usize] = self.shape(*start);
                let key = Self::key(statement);
                if !self.is_uniform(*start) || !self.is_uniform(*end) {
                    self.divergent_loops.insert(key);
                }
                let varying = self.divergent_loops.contains(&key);
                self.inside(varying, around, |this, around| {
                    around.push(Around { key, varying: false });
                    this.block(body, around);
                    around.pop();
                });
            }
            Statement::While { head, condition, body } => {
                let key = Self::key(statement);
                let varying = self.divergent_loops.contains(&key);
                self.inside(varying, around, |this, around| {
                    around.push(Around { key, varying: false });
                    this.block(head, around);
                    if !this.is_uniform(*condition) {
                        this.divergent_loops.insert(key);
                    }
                    this.block(body, around);
                    around.pop();
                });
            }
            Statement::Break | Statement::Continue => self.leave_loop(around),
            Statement::Return => self.leave_function(around),
            _ => {}
        }
    }

    fn operation(&self, id: ValueID, op: &Op) -> Shape {
        let constant = |v: ValueID| self.constant(v).map(|c| c.bits as u32);
        let mut op = *op;
        match op {
            Op::Builtin(Builtin::Lane) => return Shape::Linear(1),
            Op::Builtin(Builtin::LocalID(axis)) => {
                let size = self.kernel.workgroup;
                let below: u32 = size[..axis as usize].iter().product();
                return if size[axis as usize] == 1 || below.is_multiple_of(self.lanes) {
                    Shape::Uniform
                } else if below == 1 && size[axis as usize].is_multiple_of(self.lanes) {
                    Shape::Linear(1)
                } else {
                    Shape::Varying
                };
            }
            Op::Atomic { .. } | Op::CompareExchange { .. } => return Shape::Varying,
            Op::Subgroup(SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd, _) => return Shape::Varying,
            Op::Subgroup(..) | Op::Any(_) | Op::All(_) => return Shape::Uniform,
            Op::Shuffle(a, lane) => {
                return if self.is_uniform(a) || self.is_uniform(lane) { Shape::Uniform } else { Shape::Varying };
            }
            Op::LoadLocal { id, index: None } => {
                return if self.is_local_varying(id) { Shape::Varying } else { Shape::Uniform };
            }
            Op::LoadLocal { index: Some(_), .. } => return Shape::Varying,
            _ => {}
        }
        // Linear forms, of 32 bits.
        if matches!(self.kernel.scalar(id), Scalar::U32 | Scalar::I32) {
            let shape = match op {
                Op::Binary(BinaryOp::Add, a, b) => match (self.shape(a), self.shape(b)) {
                    (Shape::Linear(a), Shape::Linear(b)) => Some(Shape::Linear(a.wrapping_add(b))),
                    (Shape::Linear(a), Shape::Uniform) | (Shape::Uniform, Shape::Linear(a)) => Some(Shape::Linear(a)),
                    _ => None,
                },
                Op::Binary(BinaryOp::Sub, a, b) => match (self.shape(a), self.shape(b)) {
                    (Shape::Linear(a), Shape::Linear(b)) => Some(Shape::Linear(a.wrapping_sub(b))),
                    (Shape::Linear(a), Shape::Uniform) => Some(Shape::Linear(a)),
                    (Shape::Uniform, Shape::Linear(a)) => Some(Shape::Linear(a.wrapping_neg())),
                    _ => None,
                },
                Op::Binary(BinaryOp::Mul, a, b) => match (self.shape(a), constant(b), self.shape(b), constant(a)) {
                    (Shape::Linear(a), Some(by), ..) | (.., Shape::Linear(a), Some(by)) => {
                        Some(Shape::Linear(a.wrapping_mul(by)))
                    }
                    _ => None,
                },
                Op::Binary(BinaryOp::Shl, a, b) => match (self.shape(a), constant(b)) {
                    (Shape::Linear(a), Some(by)) => Some(Shape::Linear(a.wrapping_shl(by))),
                    _ => None,
                },
                Op::Cast(a) | Op::Bitcast(a) if matches!(self.kernel.scalar(a), Scalar::U32 | Scalar::I32) => {
                    Some(self.shape(a))
                }
                _ => None,
            };
            if let Some(shape) = shape {
                return if shape == Shape::Linear(0) { Shape::Uniform } else { shape };
            }
        }
        let mut uniform = true;
        op.operands(&mut |v| uniform &= self.is_uniform(*v));
        if uniform { Shape::Uniform } else { Shape::Varying }
    }
}

/// Finds the values that are used after a barrier they were computed before.
struct Spans {
    position: u32,
    /// Where each value was computed.
    defined: HashMap<ValueID, u32>,
    barriers: Vec<u32>,
    /// First and last position of the loops around the current statement; the
    /// last is not known yet.
    loops: Vec<u32>,
    /// Uses of values from outside of the loop that starts there.
    outer: Vec<(u32, ValueID)>,
}

impl Spans {
    fn find(kernel: &Kernel, kept: &mut [bool]) {
        let mut spans =
            Self { position: 0, defined: HashMap::new(), barriers: Vec::new(), loops: Vec::new(), outer: Vec::new() };
        spans.block(&kernel.body, kept);
    }

    fn used(&mut self, value: ValueID, kept: &mut [bool]) {
        let Some(defined) = self.defined.get(&value).copied() else { return };
        if self.barriers.last().is_some_and(|barrier| *barrier > defined) {
            kept[value.0 as usize] = true;
        }
        // In the next round the use comes after every barrier of the loop.
        for start in self.loops.iter().filter(|start| **start > defined) {
            self.outer.push((*start, value));
        }
    }

    fn block(&mut self, block: &Block, kept: &mut [bool]) {
        for statement in block {
            self.position += 1;
            let mut operands = Vec::new();
            statement.collect_operands(&mut operands);
            operands.into_iter().for_each(|v| self.used(v, kept));
            match statement {
                Statement::Let(id, _) => {
                    self.defined.insert(*id, self.position);
                }
                Statement::Barrier => self.barriers.push(self.position),
                Statement::If { then, otherwise, .. } => {
                    self.block(then, kept);
                    self.block(otherwise, kept);
                }
                Statement::For { index, end, body, .. } => {
                    self.repeated(kept, |this, kept| {
                        // The end is compared, and the index raised, in every
                        // round.
                        this.used(*end, kept);
                        this.defined.insert(*index, this.position);
                        this.position += 1;
                        this.block(body, kept);
                        this.used(*index, kept);
                    });
                }
                Statement::While { head, condition, body } => {
                    self.repeated(kept, |this, kept| {
                        this.block(head, kept);
                        this.used(*condition, kept);
                        this.block(body, kept);
                    });
                }
                _ => {}
            }
        }
    }

    fn repeated(&mut self, kept: &mut [bool], body: impl FnOnce(&mut Self, &mut [bool])) {
        self.position += 1;
        let start = self.position;
        self.loops.push(start);
        body(self, kept);
        self.loops.pop();
        let has_barrier = self.barriers.last().is_some_and(|barrier| *barrier > start);
        self.outer.retain(|(of, value)| {
            if *of == start && has_barrier {
                kept[value.0 as usize] = true;
            }
            *of != start
        });
    }
}
