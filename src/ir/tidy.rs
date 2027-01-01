use super::{Block, Blocks, Kernel, Local, Operation, Statement, Value};

/// Removes what recording leaves behind: variables that are stored to once, values
/// that nothing uses, and the gaps in the numbers of both.
pub struct Tidy {
    /// What stands for each value: itself, or the value that a variable always holds.
    alias: Vec<Value>,
    uses: Vec<u32>,
    /// The new number of each value and of each variable.
    values: Vec<Option<u32>>,
    locals: Vec<Option<u32>>,
}

impl Tidy {
    /// A kernel that uses values or variables before they exist stays as it is: the
    /// validator refuses it.
    pub fn run(kernel: &mut Kernel) {
        if !Self::is_ordered(kernel) {
            return;
        }
        let mut stores = vec![(0u32, Value::NONE); kernel.locals.len()];
        Blocks::each(&kernel.body, &mut |statement| {
            if let Statement::StoreLocal(local, value) = statement {
                let entry = &mut stores[local.0 as usize];
                *entry = (entry.0 + 1, *value);
            }
        });
        let early = Self::early(kernel);
        let single = |local: &Local| stores[local.0 as usize].0 == 1 && !early[local.0 as usize];
        let mut tidy = Self {
            alias: (0..kernel.types.len() as u32).map(Value).collect(),
            uses: vec![0; kernel.types.len()],
            values: vec![None; kernel.types.len()],
            locals: vec![None; kernel.locals.len()],
        };
        // A variable with one store was only read by the loop around it: its
        // loads are that value.
        Blocks::each(&kernel.body, &mut |statement| {
            if let Statement::Compute(value, Operation::LoadLocal(local)) = statement
                && single(local)
            {
                tidy.alias[value.index()] = stores[local.0 as usize].1;
            }
        });
        Blocks::edit(&mut kernel.body, &mut |statement| {
            let mut statement = statement;
            statement.operands_mut(|value| *value = tidy.resolve(*value));
            match &statement {
                Statement::StoreLocal(local, _) | Statement::Compute(_, Operation::LoadLocal(local))
                    if single(local) =>
                {
                    None
                }
                _ => Some(statement),
            }
        });
        tidy.drop_unused(&mut kernel.body);
        tidy.renumber(kernel);
    }

    /// Which variables may be read before anything was stored to them: such reads give
    /// zero. (A variable can be named that is stored to in every case.)
    pub(super) fn early(kernel: &Kernel) -> Vec<bool> {
        let mut early = vec![false; kernel.locals.len()];
        Self::stores(&kernel.body, &mut vec![false; kernel.locals.len()], &mut early);
        early
    }

    /// Goes through a block at whose start the variables in `stored` hold something.
    /// Gives the others that do at its end, and leaves `stored` as it was.
    fn stores(block: &Block, stored: &mut [bool], early: &mut [bool]) -> Vec<Local> {
        let mut new = Vec::new();
        for statement in block {
            match statement {
                Statement::StoreLocal(local, _) if !stored[local.0 as usize] => {
                    stored[local.0 as usize] = true;
                    new.push(*local);
                }
                Statement::Compute(_, Operation::LoadLocal(local)) => {
                    early[local.0 as usize] |= !stored[local.0 as usize];
                }
                Statement::If(_, then, otherwise) => {
                    let first = Self::stores(then, stored, early);
                    let second = Self::stores(otherwise, stored, early);
                    // (Nothing comes after a block that leaves.)
                    let both = match (Self::leaves(then), Self::leaves(otherwise)) {
                        (true, _) => second,
                        (_, true) => first,
                        _ => first.into_iter().filter(|local| second.contains(local)).collect(),
                    };
                    both.iter().for_each(|local| stored[local.0 as usize] = true);
                    new.extend(both);
                }
                _ => statement.blocks().for_each(|inner| drop(Self::stores(inner, stored, early))),
            }
        }
        new.iter().for_each(|local| stored[local.0 as usize] = false);
        new
    }

    fn leaves(block: &Block) -> bool {
        matches!(block.last(), Some(Statement::Break | Statement::Continue | Statement::Return))
    }

    /// Whether every value is defined once, before it is used, and every variable
    /// exists.
    fn is_ordered(kernel: &Kernel) -> bool {
        let mut defined = vec![false; kernel.types.len()];
        let mut ordered = true;
        Blocks::each(&kernel.body, &mut |statement| {
            statement.operands(|value| ordered &= defined.get(value.index()).copied().unwrap_or(false));
            if let Some(value) = statement.defines() {
                ordered &= defined.get_mut(value.index()).is_some_and(|defined| !std::mem::replace(defined, true));
            }
            if let Statement::StoreLocal(local, _) | Statement::Compute(_, Operation::LoadLocal(local)) = statement {
                ordered &= (local.0 as usize) < kernel.locals.len();
            }
        });
        ordered
    }

    fn resolve(&self, mut value: Value) -> Value {
        while value != Value::NONE && self.alias[value.index()] != value {
            value = self.alias[value.index()];
        }
        value
    }

    fn count(&mut self, block: &Block) {
        self.uses.fill(0);
        let uses = &mut self.uses;
        Blocks::each(block, &mut |statement| statement.operands(|value| uses[value.index()] += 1));
    }

    /// Goes backwards, so that a value is met after everything that uses it.
    fn drop_unused(&mut self, block: &mut Block) {
        self.count(block);
        Self::sweep(block, &mut self.uses);
    }

    fn sweep(block: &mut Block, uses: &mut [u32]) {
        let mut kept = Block::with_capacity(block.len());
        for mut statement in std::mem::take(block).into_iter().rev() {
            statement.blocks_mut().for_each(|inner| Self::sweep(inner, uses));
            let unused = match &statement {
                Statement::Compute(value, operation) => {
                    !matches!(operation, Operation::Atomic { .. } | Operation::CompareExchange { .. })
                        && uses[value.index()] == 0
                }
                Statement::If(_, then, otherwise) => then.is_empty() && otherwise.is_empty(),
                _ => false,
            };
            match unused {
                true => statement.operands(|value| uses[value.index()] -= 1),
                false => kept.push(statement),
            }
        }
        kept.reverse();
        *block = kept;
    }

    fn renumber(&mut self, kernel: &mut Kernel) {
        let (mut types, mut locals) = (Vec::new(), Vec::new());
        Blocks::each(&kernel.body, &mut |statement| {
            let defined = match statement {
                Statement::Compute(value, _) => Some(*value),
                Statement::For { counter, .. } => Some(*counter),
                _ => None,
            };
            if let Some(value) = defined {
                self.values[value.index()] = Some(types.len() as u32);
                types.push(kernel.types[value.index()]);
            }
            if let Statement::StoreLocal(local, _) | Statement::Compute(_, Operation::LoadLocal(local)) = statement {
                let number = &mut self.locals[local.0 as usize];
                if number.is_none() {
                    *number = Some(locals.len() as u32);
                    locals.push(kernel.locals[local.0 as usize]);
                }
            }
        });
        let value =
            |value: &mut Value| *value = Value(self.values[value.index()].expect("a value is defined before its use"));
        let local = |local: &mut Local| *local = Local(self.locals[local.0 as usize].expect("counted above"));
        Blocks::edit(&mut kernel.body, &mut |mut statement| {
            statement.operands_mut(value);
            match &mut statement {
                Statement::Compute(result, operation) => {
                    value(result);
                    if let Operation::LoadLocal(loaded) = operation {
                        local(loaded);
                    }
                }
                Statement::For { counter, .. } => value(counter),
                Statement::StoreLocal(stored, _) => local(stored),
                _ => {}
            }
            Some(statement)
        });
        (kernel.types, kernel.locals) = (types, locals);
    }
}
