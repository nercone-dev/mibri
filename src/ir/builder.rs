//! Records kernels.
//!
//! The kernel language runs a kernel's Rust function once, and each of its operations calls the
//! builder of the thread (`current`), which adds a statement to the innermost open block. On the
//! way it computes what is constant (`values`), and finds out how large indices can be, so that
//! many need no check (`limits`).

mod arguments;
mod current;
mod exits;
mod lanes;
mod limits;
mod values;

use super::*;
use crate::system::{AtomicU64, FloatMode};
use arguments::ArgumentTable;
use std::collections::HashMap;
use std::sync::atomic::Ordering;

/// Collects the statements of the kernel under construction. The kernel
/// language ([`mod@crate::kernel`]) works on the builder of the current thread.
#[derive(Debug)]
pub struct Builder {
    kernel: Kernel,
    target: Target,
    /// The blocks around the next statement, the outermost first.
    open: Vec<OpenBlock>,
    /// Blocks that were opened so far.
    opened: u32,
    /// The pure operation each value is the result of.
    definitions: Vec<Option<Op>>,
    /// Known maximums of values, from the bounds of loops.
    limits: HashMap<ValueID, u32>,
    /// Whether products and sums stay two operations.
    precise: bool,
    /// Whether sums of floats may be added up in any order.
    any_order: bool,
    /// Whether indices are compared to lengths.
    checked: bool,
    /// Where arguments come from, if not from the argument block.
    table: Option<ArgumentTable>,
    /// What `Global::size` gives inside of a shader that is a part of a kernel.
    size: Option<[ValueID; 3]>,
    errors: Vec<String>,
    /// No other builder has the same.
    serial: u64,
}

/// A block that is not complete.
#[derive(Debug, Default)]
struct OpenBlock {
    /// No other block of the kernel has the same, and later ones have larger ones.
    number: u32,
    statements: Block,
}

impl Builder {
    /// Runs `body`, which describes a kernel with the kernel language, and
    /// gives the kernel, optimized, or what is wrong with it.
    pub fn build(
        name: &str,
        stage: Stage,
        workgroup: [u32; 3],
        target: &Target,
        body: impl FnOnce(),
    ) -> Result<Kernel, String> {
        if workgroup.contains(&0) {
            return Err(format!("{name}: a workgroup size cannot be zero"));
        }
        // Constants are computed here, for every thread that uses the kernel later.
        let _mode = FloatMode::usual();
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        let builder = Self {
            serial: SERIAL.fetch_add(1, Ordering::Relaxed),
            kernel: Kernel {
                name: name.to_owned(),
                stage,
                workgroup,
                parameters: Vec::new(),
                argument_size: Kernel::HEADER,
                values: Vec::new(),
                locals: Vec::new(),
                shared: Vec::new(),
                tiles: Vec::new(),
                interface: Interface::default(),
                collective: false,
                body: Vec::new(),
            },
            target: target.clone(),
            open: vec![OpenBlock::default()],
            opened: 0,
            definitions: Vec::new(),
            limits: HashMap::new(),
            precise: false,
            any_order: false,
            checked: target.checked,
            table: None,
            size: None,
            errors: Vec::new(),
        };
        let Some(mut builder) = builder.run(body) else {
            return Err("the kernel's builder vanished while it was running".to_owned());
        };
        if builder.open.len() > 1 {
            return Err(format!("{name}: a panic in a branch or loop was caught, which is not complete"));
        }
        builder.kernel.body = builder.close();
        builder.kernel.argument_size = builder.kernel.argument_size.next_multiple_of(16);
        if let Some(error) = builder.errors.first() {
            return Err(format!("{name}: {error}"));
        }
        Validator::check(&builder.kernel)?;
        Optimizer::run(&mut builder.kernel);
        debug_assert_eq!(Validator::check(&builder.kernel), Ok(()));
        Ok(builder.kernel)
    }

    pub fn target(&self) -> &Target {
        &self.target
    }

    pub fn kernel(&self) -> &Kernel {
        &self.kernel
    }

    pub fn interface(&mut self) -> &mut Interface {
        &mut self.kernel.interface
    }

    /// Reports a mistake in the kernel; building it fails with the first one.
    pub fn error(&mut self, message: impl Into<String>) {
        self.errors.push(message.into());
    }

    /// Tells this kernel from all others, also from the same one built again.
    pub(crate) fn serial(&self) -> u64 {
        self.serial
    }

    /// Reports the use of something that was made in the kernel `serial`, if
    /// it is not this one. Its values mean something else here.
    pub(crate) fn expect_own(&mut self, serial: u64) {
        if serial != self.serial {
            self.error("something of another kernel is used, which it was carried out of");
        }
    }

    pub fn scalar(&self, value: ValueID) -> Scalar {
        self.kernel.values.get(value.0 as usize).copied().unwrap_or(Scalar::U32)
    }

    pub fn constant_of(&self, value: ValueID) -> Option<Constant> {
        match self.definition(value) {
            Some(Op::Constant(constant)) => Some(constant),
            _ => None,
        }
    }

    fn definition(&self, value: ValueID) -> Option<Op> {
        self.definitions.get(value.0 as usize).copied().flatten()
    }

    /// Whether accesses keep to their buffers and arrays by themselves.
    pub fn is_checked(&self) -> bool {
        self.checked
    }

    /// Says whether the kernel only runs in whole workgroups.
    pub fn set_collective(&mut self, collective: bool) {
        self.kernel.collective = collective;
    }

    pub fn push(&mut self, statement: Statement) {
        if let Some(block) = self.open.last_mut() {
            block.statements.push(statement);
        }
    }

    pub fn new_value(&mut self, scalar: Scalar) -> ValueID {
        self.kernel.values.push(scalar);
        self.definitions.push(None);
        ValueID(self.kernel.values.len() as u32 - 1)
    }

    /// Adds an operation as it is.
    pub fn emit(&mut self, scalar: Scalar, op: Op) -> ValueID {
        let id = self.new_value(scalar);
        if op.is_pure() {
            self.definitions[id.0 as usize] = Some(op);
        }
        self.push(Statement::Let(id, op));
        id
    }

    pub fn local(&mut self, scalar: Scalar, length: Option<u32>) -> LocalID {
        self.kernel.locals.push(Local { length, ..Local::variable(scalar) });
        LocalID(self.kernel.locals.len() as u32 - 1)
    }

    /// Notes that a variable is assigned to: whether its sums have an order depends on where.
    pub(crate) fn note_assignment(&mut self, id: LocalID) {
        if self.any_order
            && let Some(local) = self.kernel.locals.get_mut(id.0 as usize)
        {
            local.any_order = local.scalar.is_float() && local.length.is_none();
        }
    }

    pub fn shared(&mut self, scalar: Scalar, length: u32) -> SharedID {
        self.kernel.shared.push(Shared { scalar, length });
        SharedID(self.kernel.shared.len() as u32 - 1)
    }

    pub fn tile(&mut self, tile: Tile) -> TileID {
        self.kernel.tiles.push(tile);
        TileID(self.kernel.tiles.len() as u32 - 1)
    }

    /// Starts a block inside of the current one: what is added next belongs to it.
    pub fn open(&mut self) {
        if self.open.len() > self.target.deepest as usize {
            self.error("branches and loops lie too deep inside of each other");
        }
        self.opened += 1;
        self.open.push(OpenBlock { number: self.opened, statements: Block::new() });
    }

    /// Ends the innermost block and gives its statements.
    pub fn close(&mut self) -> Block {
        self.open.pop().unwrap_or_default().statements
    }

    /// The number of the block that statements are added to.
    pub(crate) fn innermost(&self) -> u32 {
        self.open.last().map_or(0, |block| block.number)
    }

    /// Reports the use of a variable that was declared in `block`, if that is
    /// not around the current statement. What it holds may never have been
    /// written, which matters for handles.
    pub(crate) fn expect_open(&mut self, block: u32) {
        if self.open.binary_search_by_key(&block, |open| open.number).is_err() {
            self.error("a variable is used outside of the block it was declared in");
        }
    }
}
