use super::*;
use crate::atomic::AtomicU64;
use crate::device::BackendKind;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::Ordering;

/// How kernels reach textures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureModel {
    /// The target samples textures itself.
    Hardware,
    /// Textures are plain memory, which kernels decode and filter.
    Memory,
}

/// What a kernel is being built for. A kernel may look at it to choose between
/// algorithms; the portable parts of the kernel language already do.
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    pub backend: BackendKind,
    /// Out-of-bounds loads give zero and stores do nothing. Without it they
    /// are undefined behaviour.
    pub checked: bool,
    pub subgroup_size: u32,
    pub textures: TextureModel,
    /// Whether `exp`, `sin` and the like are computed by Mibri's own
    /// approximations instead of the target's.
    pub own_math: bool,
    /// Whether a fused multiply-add is one instruction, so that products and
    /// sums are fused where the kernel does not ask for precision.
    pub fma: bool,
    /// Whether that is sure to round only once.
    pub exact_fma: bool,
    /// The types whose values the lanes of a subgroup can put together at
    /// once. Others are made of shuffles.
    pub reductions: &'static [Scalar],
    /// Whether 32-bit float atomic addition exists; otherwise it is a loop of
    /// compare-exchanges.
    pub float_atomics: bool,
    /// Whether one invocation that goes through a long piece of memory is as good
    /// as many that share it.
    pub long_loops: bool,
    /// Matrix tile products the target has instructions for.
    pub tiles: Vec<TileShape>,
    /// What the address of a tile in a buffer and the bytes from row to row (or
    /// column to column) must be multiples of.
    pub tile_alignment: u32,
    /// Most workgroups along each axis that the device starts at once. Larger
    /// dispatches are split. All of them if it is `u32::MAX`, and then
    /// `max_invocations` has to be `None`.
    pub max_groups: [u32; 3],
    /// Most invocations along an axis that the device starts at once, if it
    /// matters how large the workgroups are.
    pub max_invocations: Option<u32>,
}

impl Target {
    /// The types of 32 bits, which most GPUs have [`reductions`](Self::reductions)
    /// for.
    pub const WORDS: &[Scalar] = &[Scalar::I32, Scalar::U32, Scalar::F32];

    /// Most workgroups of a size that the device starts at once.
    pub fn groups_at_once(&self, workgroup: [u32; 3]) -> [u32; 3] {
        std::array::from_fn(|axis| {
            let most = self.max_invocations.map_or(u32::MAX, |most| most / workgroup[axis].max(1));
            self.max_groups[axis].min(most).max(1)
        })
    }
}

/// A matrix product `accumulator (rows x columns) += a (rows x inner) * b
/// (inner x columns)` a target computes with one instruction or a few.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileShape {
    pub rows: u32,
    pub inner: u32,
    pub columns: u32,
    pub a: Scalar,
    pub b: Scalar,
    pub accumulator: Scalar,
}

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

    /// Turns the checks of the accesses that follow on or off, where the
    /// target has them, and gives whether they were on.
    pub fn set_checked(&mut self, checked: bool) -> bool {
        let checked = checked && self.target.checked;
        std::mem::replace(&mut self.checked, checked)
    }

    /// Says whether the kernel only runs in whole workgroups.
    pub fn set_collective(&mut self, collective: bool) {
        self.kernel.collective = collective;
    }

    /// Sets whether `a * b + c` must be rounded twice, and gives what it was.
    pub fn set_precise(&mut self, precise: bool) -> bool {
        std::mem::replace(&mut self.precise, precise)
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

    pub fn constant(&mut self, constant: Constant) -> ValueID {
        self.emit(constant.scalar, Op::Constant(constant))
    }

    pub fn u32(&mut self, value: u32) -> ValueID {
        self.constant(Constant::u32(value))
    }

    pub fn unary(&mut self, op: UnaryOp, a: ValueID) -> ValueID {
        if !op.accepts(self.scalar(a)) {
            self.error(format!("{op:?} means nothing for {:?}", self.scalar(a)));
            return a;
        }
        if let Some(result) = self.constant_of(a).and_then(|a| a.unary(op)) {
            return self.constant(result);
        }
        if self.kernel.stage == Stage::Compute
            && let UnaryOp::DerivativeX | UnaryOp::DerivativeY = op
        {
            return self.lane_derivative(a, if op == UnaryOp::DerivativeX { 1 } else { 2 });
        }
        if let UnaryOp::CountOnes | UnaryOp::LeadingZeros | UnaryOp::TrailingZeros | UnaryOp::ReverseBits = op {
            return self.bit_operation(op, a);
        }
        self.emit(self.scalar(a), Op::Unary(op, a))
    }

    /// Bit operations of every width, made of those on `U32`, which is all
    /// that targets have to offer.
    fn bit_operation(&mut self, op: UnaryOp, a: ValueID) -> ValueID {
        let scalar = self.scalar(a);
        let result = if scalar.size() == 8 {
            let (low, high) = self.halves(a);
            let (l, h) = (self.emit(Scalar::U32, Op::Unary(op, low)), self.emit(Scalar::U32, Op::Unary(op, high)));
            let (zero, width) = (self.u32(0), self.u32(32));
            match op {
                UnaryOp::CountOnes => self.binary(BinaryOp::Add, l, h),
                UnaryOp::ReverseBits => {
                    let whole = self.join(h, l);
                    return self.bitcast(whole, scalar);
                }
                _ => {
                    let (first, second, tested) = if op == UnaryOp::LeadingZeros { (h, l, high) } else { (l, h, low) };
                    let empty = self.compare(CompareOp::Eq, tested, zero);
                    let beyond = self.binary(BinaryOp::Add, second, width);
                    self.select(empty, beyond, first)
                }
            }
        } else {
            let unsigned = match scalar.size() {
                1 => Scalar::U8,
                2 => Scalar::U16,
                _ => Scalar::U32,
            };
            let raw = self.bitcast(a, unsigned);
            let raw = self.cast(raw, Scalar::U32);
            let result = self.emit(Scalar::U32, Op::Unary(op, raw));
            let missing = self.u32(32 - scalar.bits());
            let width = self.u32(scalar.bits());
            match op {
                UnaryOp::LeadingZeros => self.binary(BinaryOp::Sub, result, missing),
                UnaryOp::TrailingZeros => self.binary(BinaryOp::Min, result, width),
                UnaryOp::ReverseBits if scalar.size() < 4 => self.binary(BinaryOp::Shr, result, missing),
                _ => result,
            }
        };
        if scalar == Scalar::I32 { self.bitcast(result, scalar) } else { self.cast(result, scalar) }
    }

    /// The low and high halves of a 64-bit value, as `U32`.
    fn halves(&mut self, a: ValueID) -> (ValueID, ValueID) {
        let whole = self.bitcast(a, Scalar::U64);
        let shift = self.constant(Constant::integer(Scalar::U64, 32));
        let high = self.binary(BinaryOp::Shr, whole, shift);
        (self.cast(whole, Scalar::U32), self.cast(high, Scalar::U32))
    }

    fn join(&mut self, low: ValueID, high: ValueID) -> ValueID {
        let shift = self.constant(Constant::integer(Scalar::U64, 32));
        let (low, high) = (self.cast(low, Scalar::U64), self.cast(high, Scalar::U64));
        let high = self.binary(BinaryOp::Shl, high, shift);
        self.binary(BinaryOp::Or, low, high)
    }

    /// The value of another lane. Targets move 32 bits at a time; other sizes
    /// are made of that.
    pub fn shuffle(&mut self, a: ValueID, lane: ValueID) -> ValueID {
        let scalar = self.scalar(a);
        match scalar {
            Scalar::Bool => {
                let (one, zero) = (self.u32(1), self.u32(0));
                let word = self.select(a, one, zero);
                let moved = self.emit(Scalar::U32, Op::Shuffle(word, lane));
                self.compare(CompareOp::Ne, moved, zero)
            }
            _ if scalar.size() == 4 => self.emit(scalar, Op::Shuffle(a, lane)),
            _ if scalar.size() == 8 => {
                let (low, high) = self.halves(a);
                let low = self.emit(Scalar::U32, Op::Shuffle(low, lane));
                let high = self.emit(Scalar::U32, Op::Shuffle(high, lane));
                let whole = self.join(low, high);
                self.bitcast(whole, scalar)
            }
            _ => {
                let raw = if scalar == Scalar::F16 { self.bitcast(a, Scalar::U16) } else { a };
                let narrow = self.scalar(raw);
                let word = self.cast(raw, Scalar::U32);
                let moved = self.emit(Scalar::U32, Op::Shuffle(word, lane));
                let raw = self.cast(moved, narrow);
                self.bitcast(raw, scalar)
            }
        }
    }

    /// The derivative in a fragment shader that runs inside a compute kernel,
    /// where four lanes hold a square of pixels: bit 0 of the lane is x, bit 1
    /// is y.
    fn lane_derivative(&mut self, a: ValueID, bit: u32) -> ValueID {
        let lane = self.emit(Scalar::U32, Op::Builtin(Builtin::Lane));
        let bit = self.u32(bit);
        let zero = self.u32(0);
        let neighbour = self.binary(BinaryOp::Xor, lane, bit);
        let other = self.shuffle(a, neighbour);
        let side = self.binary(BinaryOp::And, lane, bit);
        let first = self.compare(CompareOp::Eq, side, zero);
        let forward = self.binary(BinaryOp::Sub, other, a);
        let backward = self.binary(BinaryOp::Sub, a, other);
        self.select(first, forward, backward)
    }

    pub fn binary(&mut self, op: BinaryOp, a: ValueID, b: ValueID) -> ValueID {
        let scalar = self.scalar(a);
        if !op.accepts(scalar) {
            self.error(format!("{op:?} means nothing for {scalar:?}"));
            return a;
        }
        let (x, y) = (self.constant_of(a), self.constant_of(b));
        let integer = scalar.is_integer();
        if let (Some(x), Some(y)) = (x, y)
            && let Some(result) = x.binary(op, y)
        {
            return self.constant(result);
        }
        let is = |c: Option<Constant>, v: i32| c.is_some_and(|c| c.is(v));
        match op {
            BinaryOp::Add if integer && is(y, 0) => return a,
            BinaryOp::Add if integer && is(x, 0) => return b,
            BinaryOp::Sub if is(y, 0) => return a,
            BinaryOp::Mul if is(y, 1) => return a,
            BinaryOp::Mul if is(x, 1) => return b,
            BinaryOp::Mul | BinaryOp::And if integer && is(y, 0) => return b,
            BinaryOp::Mul | BinaryOp::And if integer && is(x, 0) => return a,
            BinaryOp::Div if is(y, 1) => return a,
            // (Division by zero gives zero, too.)
            BinaryOp::Div | BinaryOp::Rem if integer && is(x, 0) => return a,
            BinaryOp::Or | BinaryOp::Xor | BinaryOp::Shl | BinaryOp::Shr if integer && is(y, 0) => return a,
            BinaryOp::Shl | BinaryOp::Shr if integer => {
                let mask = self.constant(Constant::integer(scalar, scalar.bits() as i128 - 1));
                let amount = self.binary(BinaryOp::And, b, mask);
                return self.emit(scalar, Op::Binary(op, a, amount));
            }
            BinaryOp::Div | BinaryOp::Rem if integer => return self.divide(op, a, b),
            BinaryOp::And | BinaryOp::Or if scalar == Scalar::Bool => {
                for (constant, constant_value, other) in [(x, a, b), (y, b, a)] {
                    if let Some(constant) = constant {
                        let keeps_other = (constant.bits == 1) == (op == BinaryOp::And);
                        return if keeps_other { other } else { constant_value };
                    }
                }
            }
            BinaryOp::Add | BinaryOp::Sub if scalar.is_float() && self.target.fma && !self.precise => {
                if let Some(result) = self.contract(op, a, b) {
                    return result;
                }
            }
            _ => {}
        }
        let result = self.emit(scalar, Op::Binary(op, a, b));
        if self.precise && scalar.is_float() {
            // Not even a sum outside of the precise part fuses with it.
            self.definitions[result.0 as usize] = None;
        }
        result
    }

    /// Turns a sum with a product into a fused multiply-add.
    fn contract(&mut self, op: BinaryOp, a: ValueID, b: ValueID) -> Option<ValueID> {
        let subtract = op == BinaryOp::Sub;
        if let Some(Op::Binary(BinaryOp::Mul, x, y)) = self.definition(a) {
            let b = if subtract { self.unary(UnaryOp::Neg, b) } else { b };
            return Some(self.emit(self.scalar(a), Op::Fma(x, y, b)));
        }
        if let Some(Op::Binary(BinaryOp::Mul, x, y)) = self.definition(b) {
            let x = if subtract { self.unary(UnaryOp::Neg, x) } else { x };
            return Some(self.emit(self.scalar(a), Op::Fma(x, y, a)));
        }
        None
    }

    /// Integer division without undefined cases: a division by zero gives zero
    /// (and so does its remainder), the minimum divided by -1 wraps.
    fn divide(&mut self, op: BinaryOp, a: ValueID, b: ValueID) -> ValueID {
        let scalar = self.scalar(a);
        let number = |value: i128| Constant::integer(scalar, value);
        if let Some(divisor) = self.constant_of(b).and_then(|c| c.as_integer()) {
            if divisor == 0 {
                return b;
            }
            if divisor == -1 {
                return match op {
                    BinaryOp::Div => self.unary(UnaryOp::Neg, a),
                    _ => self.constant(number(0)),
                };
            }
            if !scalar.is_signed() && divisor.count_ones() == 1 {
                let (op, operand) = match op {
                    BinaryOp::Div => (BinaryOp::Shr, divisor.trailing_zeros() as i128),
                    _ => (BinaryOp::And, divisor - 1),
                };
                let operand = self.constant(number(operand));
                return self.binary(op, a, operand);
            }
            return self.emit(scalar, Op::Binary(op, a, b));
        }
        let zero = self.constant(number(0));
        let one = self.constant(number(1));
        let by_zero = self.compare(CompareOp::Eq, b, zero);
        let mut undefined = by_zero;
        let mut negated = None;
        if scalar.is_signed() {
            // x / -1 is the wrapping negation, whatever x is.
            let minus_one = self.constant(number(-1));
            let by_minus_one = self.compare(CompareOp::Eq, b, minus_one);
            undefined = self.binary(BinaryOp::Or, by_zero, by_minus_one);
            let value = if op == BinaryOp::Div { self.unary(UnaryOp::Neg, a) } else { zero };
            negated = Some((by_minus_one, value));
        }
        let divisor = self.select(undefined, one, b);
        let mut result = self.emit(scalar, Op::Binary(op, a, divisor));
        if let Some((condition, value)) = negated {
            result = self.select(condition, value, result);
        }
        self.select(by_zero, zero, result)
    }

    pub fn compare(&mut self, op: CompareOp, a: ValueID, b: ValueID) -> ValueID {
        if let (Some(x), Some(y)) = (self.constant_of(a), self.constant_of(b))
            && let Some(result) = x.compare(op, y)
        {
            return self.constant(Constant::bool(result));
        }
        // No target can tell which of two `bool`s is less.
        let ordered = match op {
            _ if self.scalar(a) != Scalar::Bool => None,
            CompareOp::Lt => Some((a, BinaryOp::And, b)),
            CompareOp::Le => Some((a, BinaryOp::Or, b)),
            CompareOp::Gt => Some((b, BinaryOp::And, a)),
            CompareOp::Ge => Some((b, BinaryOp::Or, a)),
            CompareOp::Eq | CompareOp::Ne => None,
        };
        if let Some((less, both, more)) = ordered {
            let is_false = self.unary(UnaryOp::Not, less);
            return self.binary(both, is_false, more);
        }
        self.emit(Scalar::Bool, Op::Compare(op, a, b))
    }

    pub fn select(&mut self, condition: ValueID, yes: ValueID, no: ValueID) -> ValueID {
        if yes == no {
            return yes;
        }
        match self.constant_of(condition) {
            Some(c) if c.bits == 1 => yes,
            Some(_) => no,
            None => self.emit(self.scalar(yes), Op::Select(condition, yes, no)),
        }
    }

    /// `f64` to `f16` by way of `f32`, which must keep in its last bit that
    /// something was lost: otherwise the second rounding could go wrong.
    fn narrow(&mut self, a: ValueID) -> ValueID {
        let near = self.emit(Scalar::F32, Op::Cast(a));
        let back = self.emit(Scalar::F64, Op::Cast(near));
        let (size, whole) = (self.unary(UnaryOp::Abs, back), self.unary(UnaryOp::Abs, a));
        let bits = self.bitcast(near, Scalar::U32);
        let one = self.u32(1);
        let below = self.binary(BinaryOp::Sub, bits, one);
        let too_large = self.compare(CompareOp::Gt, size, whole);
        let too_small = self.compare(CompareOp::Lt, size, whole);
        let toward_zero = self.select(too_large, below, bits);
        let odd = self.binary(BinaryOp::Or, toward_zero, one);
        let lost = self.binary(BinaryOp::Or, too_large, too_small);
        let bits = self.select(lost, odd, bits);
        let single = self.bitcast(bits, Scalar::F32);
        self.emit(Scalar::F16, Op::Cast(single))
    }

    pub fn cast(&mut self, a: ValueID, to: Scalar) -> ValueID {
        if self.scalar(a) == to {
            return a;
        }
        if let Some(result) = self.constant_of(a).and_then(|a| a.cast(to)) {
            return self.constant(result);
        }
        match (self.scalar(a), to, self.target.backend) {
            // These have an instruction that goes all the way.
            (Scalar::F64, Scalar::F16, BackendKind::HIP) => self.emit(to, Op::Cast(a)),
            (Scalar::F64, Scalar::F16, BackendKind::Vulkan) => {
                // Mesa makes NaN of numbers that are too large for `f32`.
                // Beyond 65520 all are infinite.
                let (low, high) = (Constant::float(Scalar::F64, -1.0e5), Constant::float(Scalar::F64, 1.0e5));
                let (low, high) = (self.constant(low), self.constant(high));
                let above = self.compare(CompareOp::Gt, a, high);
                let a = self.select(above, high, a);
                let below = self.compare(CompareOp::Lt, a, low);
                let a = self.select(below, low, a);
                self.emit(to, Op::Cast(a))
            }
            (Scalar::F64, Scalar::F16, _) => self.narrow(a),
            // Few targets know how to go all the way at once. What a half can
            // hold fits into an `f32` as it is.
            (Scalar::I64 | Scalar::U64, Scalar::F16, _) => {
                let single = self.emit(Scalar::F32, Op::Cast(a));
                self.emit(to, Op::Cast(single))
            }
            _ => self.emit(to, Op::Cast(a)),
        }
    }

    pub fn bitcast(&mut self, a: ValueID, to: Scalar) -> ValueID {
        if self.scalar(a) == to {
            return a;
        }
        if let Some(constant) = self.constant_of(a) {
            return self.constant(constant.bitcast(to));
        }
        self.emit(to, Op::Bitcast(a))
    }

    /// The largest value a `U32` value can have, as far as it follows from how
    /// it is computed.
    pub fn maximum(&self, value: ValueID) -> u32 {
        self.maximum_within(value, 8)
    }

    fn maximum_within(&self, value: ValueID, depth: u32) -> u32 {
        if let Some(maximum) = self.limits.get(&value) {
            return *maximum;
        }
        if depth == 0 || self.scalar(value) != Scalar::U32 {
            return u32::MAX;
        }
        let of = |v: ValueID| self.maximum_within(v, depth - 1);
        match self.definition(value) {
            Some(Op::Constant(constant)) => constant.bits as u32,
            Some(Op::Builtin(Builtin::LocalID(axis))) => self.kernel.workgroup[axis as usize] - 1,
            Some(Op::Builtin(Builtin::Lane)) => self.target.subgroup_size.max(1) - 1,
            Some(Op::Binary(op, a, b)) => match op {
                BinaryOp::Add => of(a).saturating_add(of(b)),
                BinaryOp::Mul => of(a).saturating_mul(of(b)),
                BinaryOp::Min | BinaryOp::And => of(a).min(of(b)),
                BinaryOp::Max => of(a).max(of(b)),
                BinaryOp::Shr | BinaryOp::Div => match self.constant_of(b) {
                    Some(c) if op == BinaryOp::Shr => of(a).wrapping_shr(c.bits as u32),
                    Some(c) => of(a).checked_div(c.bits as u32).unwrap_or(0),
                    None => of(a),
                },
                BinaryOp::Rem => of(a).min(of(b).max(1) - 1),
                BinaryOp::Shl => match self.constant_of(b) {
                    Some(c) => of(a).saturating_mul(1 << (c.bits as u32 & 31)),
                    None => u32::MAX,
                },
                _ => u32::MAX,
            },
            Some(Op::Select(_, a, b)) => of(a).max(of(b)),
            _ => u32::MAX,
        }
    }

    /// Notes that `value` never exceeds `maximum`.
    pub fn limit(&mut self, value: ValueID, maximum: u32) {
        self.limits.insert(value, maximum);
    }

    /// The position of the workgroup in the whole dispatch.
    pub fn group_id(&mut self, axis: u8) -> ValueID {
        let id = self.emit(Scalar::U32, Op::Builtin(Builtin::GroupID(axis)));
        if self.target.max_groups[axis as usize] == u32::MAX {
            return id;
        }
        let first = self.emit(Scalar::U32, Op::Argument(16 + axis as u32 * 4));
        self.binary(BinaryOp::Add, first, id)
    }

    /// The number of workgroups in the whole dispatch.
    pub fn group_count(&mut self, axis: u8) -> ValueID {
        let count = self.emit(Scalar::U32, Op::Builtin(Builtin::GroupCount(axis)));
        if self.target.max_groups[axis as usize] == u32::MAX {
            return count;
        }
        // The device knows of a part only. Dispatches whose size it reads
        // itself are never split.
        let size = self.emit(Scalar::U32, Op::Argument(axis as u32 * 4));
        let indirect = self.emit(Scalar::U32, Op::Argument(12));
        let (zero, one, width) = (self.u32(0), self.u32(1), self.u32(self.kernel.workgroup[axis as usize]));
        let indirect = self.compare(CompareOp::Ne, indirect, zero);
        let before = self.binary(BinaryOp::Sub, size, one);
        let last = self.binary(BinaryOp::Div, before, width);
        let whole = self.binary(BinaryOp::Add, last, one);
        self.select(indirect, count, whole)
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
        let before = Self::with(|b| b.table.replace(table));
        let result = describe();
        Self::with(|b| {
            let table = std::mem::replace(&mut b.table, before);
            if table.is_none_or(|table| table.parameters != expected) {
                b.error("a shader takes other parameters than it was given arguments");
            }
        });
        result
    }

    /// Runs `describe` as if this were the size of the dispatch.
    pub(crate) fn with_size<R>(size: [ValueID; 3], describe: impl FnOnce() -> R) -> R {
        let before = Self::with(|b| b.size.replace(size));
        let result = describe();
        Self::with(|b| b.size = before);
        result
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

    /// Most blocks inside of each other. Whatever goes through a kernel does so
    /// recursively, and a thread has only so much stack. Metal's own compiler
    /// ends at 256.
    const DEEPEST: usize = 200;

    pub fn open(&mut self) {
        if self.blocks.len() > Self::DEEPEST {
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
