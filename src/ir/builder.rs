//! Records kernels.

mod target;
mod values;

pub use target::{HalfCast, Target, TextureModel, TileShape};

use super::*;
use crate::system::{AtomicU64, FloatMode};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::Ordering;

/// Collects the statements of the kernel under construction. The kernel
/// language ([`mod@crate::kernel`]) works on the builder of the current thread.
#[derive(Debug)]
pub struct Builder {
    kernel: Kernel,
    target: Target,
    blocks: Vec<Block>,
    /// A number for each of them, which no other block of the kernel has.
    open: Vec<u32>,
    /// The last of these numbers.
    opened: u32,
    /// The pure operation each value is the result of.
    definitions: Vec<Option<Op>>,
    /// Known maximums of values, from the bounds of loops.
    limits: HashMap<ValueID, u32>,
    /// Whether products and sums stay two operations.
    precise: bool,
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

/// An argument block in memory, for a program that is a part of a kernel and
/// has other arguments each time.
#[derive(Clone, Debug)]
pub(crate) struct ArgumentTable {
    /// The address of the block, a `U64` value.
    address: ValueID,
    /// Bytes of it that parameters have taken.
    end: u32,
    parameters: Vec<Parameter>,
}

thread_local! {
    static CURRENT: RefCell<Option<Builder>> = const { RefCell::new(None) };
}

/// Puts back the builder that was active before, also when a kernel panics.
struct Restore(Option<Builder>);

impl Drop for Restore {
    fn drop(&mut self) {
        let previous = self.0.take();
        CURRENT.with(|current| *current.borrow_mut() = previous);
    }
}

/// Puts a setting of the current builder back when it is dropped, also when a kernel
/// panics and its caller goes on: what follows must not lose its checks.
struct Reset<F: FnMut(&mut Builder)>(F);

impl<F: FnMut(&mut Builder)> Drop for Reset<F> {
    fn drop(&mut self) {
        CURRENT.with(|current| {
            if let Ok(mut current) = current.try_borrow_mut()
                && let Some(builder) = current.as_mut()
            {
                (self.0)(builder);
            }
        });
    }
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
            blocks: vec![Vec::new()],
            open: vec![0],
            opened: 0,
            definitions: Vec::new(),
            limits: HashMap::new(),
            precise: false,
            checked: target.checked,
            table: None,
            size: None,
            errors: Vec::new(),
        };
        let restore = Restore(CURRENT.with(|current| current.borrow_mut().replace(builder)));
        body();
        let Some(mut builder) = CURRENT.with(|current| current.borrow_mut().take()) else {
            return Err("the kernel's builder vanished while it was running".to_owned());
        };
        drop(restore);
        if builder.blocks.len() > 1 {
            return Err(format!("{name}: a panic in a branch or loop was caught, which is not complete"));
        }
        builder.kernel.body = builder.blocks.pop().unwrap_or_default();
        builder.kernel.argument_size = builder.kernel.argument_size.next_multiple_of(16);
        if let Some(error) = builder.errors.first() {
            return Err(format!("{name}: {error}"));
        }
        Validator::check(&builder.kernel)?;
        Optimizer::run(&mut builder.kernel);
        debug_assert_eq!(Validator::check(&builder.kernel), Ok(()));
        Ok(builder.kernel)
    }

    /// Gives `f` the builder of the kernel being built on this thread, to add
    /// statements the kernel language does not have.
    ///
    /// # Safety
    ///
    /// The builder checks that a kernel is well-formed, but takes addresses,
    /// bounds and limits as they are given: accesses must stay inside of the
    /// buffers and arrays of the kernel.
    ///
    /// # Panics
    ///
    /// Outside of a kernel: the kernel language has no meaning there.
    #[track_caller]
    pub unsafe fn access<R>(f: impl FnOnce(&mut Self) -> R) -> R {
        Self::with(f)
    }

    /// [`access`](Self::access) for the kernel language itself.
    #[track_caller]
    pub(crate) fn with<R>(f: impl FnOnce(&mut Self) -> R) -> R {
        CURRENT.with(|current| {
            f(current.borrow_mut().as_mut().expect("the kernel language can only be used inside a kernel"))
        })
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

    /// Runs `describe`, whose accesses are not checked.
    ///
    /// # Safety
    ///
    /// They must stay inside of the buffers and arrays.
    pub(crate) unsafe fn unchecked<R>(describe: impl FnOnce() -> R) -> R {
        let before = Self::with(|b| std::mem::replace(&mut b.checked, false));
        let _reset = Reset(move |b| b.checked = before);
        describe()
    }

    /// Says whether the kernel only runs in whole workgroups.
    pub fn set_collective(&mut self, collective: bool) {
        self.kernel.collective = collective;
    }

    /// Runs `describe`, where `a * b + c` is rounded twice.
    pub(crate) fn precisely<R>(describe: impl FnOnce() -> R) -> R {
        let before = Self::with(|b| std::mem::replace(&mut b.precise, true));
        let _reset = Reset(move |b| b.precise = before);
        describe()
    }

    pub fn push(&mut self, statement: Statement) {
        if let Some(block) = self.blocks.last_mut() {
            block.push(statement);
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
        self.kernel.locals.push(Local { scalar, length });
        LocalID(self.kernel.locals.len() as u32 - 1)
    }

    pub fn shared(&mut self, scalar: Scalar, length: u32) -> SharedID {
        self.kernel.shared.push(Shared { scalar, length });
        SharedID(self.kernel.shared.len() as u32 - 1)
    }

    pub fn tile(&mut self, tile: Tile) -> TileID {
        self.kernel.tiles.push(tile);
        TileID(self.kernel.tiles.len() as u32 - 1)
    }

    /// Runs `describe` with parameters that are read from the argument block at
    /// this address instead of the kernel's own.
    ///
    /// # Safety
    ///
    /// There has to be a block for the parameters in `expected`, with the header,
    /// and what it names has to be alive when the kernel runs. Whether `describe`
    /// takes just these is checked.
    pub(crate) unsafe fn with_arguments_at<R>(
        address: ValueID,
        expected: &[Parameter],
        describe: impl FnOnce() -> R,
    ) -> R {
        let table = ArgumentTable { address, end: Kernel::HEADER, parameters: Vec::new() };
        let mut before = Self::with(|b| b.table.replace(table));
        let _reset = Reset(move |b| b.table = before.take());
        let result = describe();
        Self::with(|b| {
            if b.table.as_ref().is_none_or(|table| table.parameters != expected) {
                b.error("a shader takes other parameters than it was given arguments");
            }
        });
        result
    }

    /// Runs `describe` as if this were the size of the dispatch.
    pub(crate) fn with_size<R>(size: [ValueID; 3], describe: impl FnOnce() -> R) -> R {
        let before = Self::with(|b| b.size.replace(size));
        let _reset = Reset(move |b| b.size = before);
        describe()
    }

    /// The invocations of the dispatch along an axis, or the size of the target.
    pub fn dispatch_size(&mut self, axis: u8) -> ValueID {
        match self.size {
            Some(size) => size[axis as usize],
            None => self.emit(Scalar::U32, Op::Argument(axis as u32 * 4)),
        }
    }

    /// Adds a parameter behind the others, whatever its offset is, and gives
    /// the offset it gets.
    fn parameter(&mut self, parameter: Parameter) -> u32 {
        if let Some(table) = &mut self.table {
            let parameter = parameter.after(table.end);
            table.end = parameter.offset() + parameter.size();
            table.parameters.push(parameter);
            return parameter.offset();
        }
        let parameter = parameter.after(self.kernel.argument_size);
        self.kernel.argument_size = parameter.offset() + parameter.size();
        self.kernel.parameters.push(parameter);
        parameter.offset()
    }

    /// Adds a buffer of elements of this size and alignment to the parameters
    /// and gives where its elements are and its offset.
    pub fn buffer_parameter(&mut self, element: u32, align: u32, access: Access) -> (Root, u32) {
        let offset = self.parameter(Parameter::Buffer { offset: 0, element, align, access });
        let root = match self.table {
            Some(_) => Root::Pointer(self.argument(Scalar::U64, offset)),
            None => Root::Parameter(self.kernel.parameters.len() as u32 - 1),
        };
        (root, offset)
    }

    /// Reads a scalar of a parameter, at this byte offset.
    pub fn argument(&mut self, scalar: Scalar, offset: u32) -> ValueID {
        let Some(root) = self.table.as_ref().map(|table| Root::Pointer(table.address)) else {
            return self.emit(scalar, Op::Argument(offset));
        };
        let index = self.u32(0);
        self.emit(scalar, Op::Load(Address { root, base: None, index, stride: scalar.size(), offset, bound: None }))
    }

    /// Adds plain data to the parameters and gives its offset.
    pub fn data_parameter(&mut self, size: u32, align: u32) -> u32 {
        self.parameter(Parameter::Data { offset: 0, size, align })
    }

    /// Adds a texture or sampler and gives its handle.
    pub fn handle_parameter(&mut self, kind: HandleKind) -> ValueID {
        let offset = self.parameter(Parameter::Handle { offset: 0, kind });
        self.argument(Scalar::U64, offset)
    }

    pub fn open(&mut self) {
        if self.blocks.len() > self.target.deepest as usize {
            self.error("branches and loops lie too deep inside of each other");
        }
        self.blocks.push(Vec::new());
        self.opened += 1;
        self.open.push(self.opened);
    }

    /// The number of the block that statements are added to.
    pub(crate) fn innermost(&self) -> u32 {
        self.open.last().copied().unwrap_or_default()
    }

    /// Reports the use of a variable that was declared in `block`, if that is
    /// not around the current statement. What it holds may never have been
    /// written, which matters for handles.
    pub(crate) fn expect_open(&mut self, block: u32) {
        // (Later blocks have larger numbers.)
        if self.open.binary_search(&block).is_err() {
            self.error("a variable is used outside of the block it was declared in");
        }
    }

    /// Turns every `Return` in `block` into leaving the block.
    pub fn contain_exits(&mut self, block: Block) -> Block {
        let exits = |s: &Statement| matches!(s, Statement::Return);
        if !block.iter().any(|s| s.contains(&exits)) {
            return block;
        }
        let done = self.local(Scalar::Bool, None);
        self.open();
        let no = self.constant(Constant::bool(false));
        self.push(Statement::StoreLocal { id: done, index: None, value: no });
        self.open();
        let condition = self.constant(Constant::bool(true));
        let head = self.close();
        self.open();
        self.contain(block, done);
        self.push(Statement::Break);
        let body = self.close();
        self.push(Statement::While { head, condition, body });
        self.close()
    }

    fn contain(&mut self, block: Block, done: LocalID) {
        for statement in block {
            let leaves = statement.contains(&|s| matches!(s, Statement::Return));
            match statement {
                Statement::Return => {
                    let yes = self.constant(Constant::bool(true));
                    self.push(Statement::StoreLocal { id: done, index: None, value: yes });
                    self.push(Statement::Break);
                }
                Statement::If { condition, then, otherwise } if leaves => {
                    self.open();
                    self.contain(then, done);
                    let then = self.close();
                    self.open();
                    self.contain(otherwise, done);
                    let otherwise = self.close();
                    self.push(Statement::If { condition, then, otherwise });
                }
                Statement::For { .. } | Statement::While { .. } if leaves => {
                    let statement = match statement {
                        Statement::For { index, start, end, body } => {
                            self.open();
                            self.contain(body, done);
                            Statement::For { index, start, end, body: self.close() }
                        }
                        Statement::While { head, condition, body } => {
                            if head.iter().any(|s| s.contains(&|s| matches!(s, Statement::Return))) {
                                self.error("`return` cannot stand in the condition of a loop");
                            }
                            self.open();
                            self.contain(body, done);
                            Statement::While { head, condition, body: self.close() }
                        }
                        other => other,
                    };
                    self.push(statement);
                    let condition = self.emit(Scalar::Bool, Op::LoadLocal { id: done, index: None });
                    self.push(Statement::If { condition, then: vec![Statement::Break], otherwise: Vec::new() });
                }
                statement => self.push(statement),
            }
        }
    }

    pub fn close(&mut self) -> Block {
        self.open.pop();
        self.blocks.pop().unwrap_or_default()
    }
}
