//! Atomic operations.

use super::{Expr, Flow, Integer, IntoValue, Number, Place, PlaceRoot, Variable};
use crate::ir::{AtomicOp, Builder, MemoryPlace, Op, Scalar, SharedID};

/// Scalars with atomic operations. Those of an [`Integer`] have more than `f32`.
pub trait AtomicNumber: Number {}

impl AtomicNumber for u32 {}
impl AtomicNumber for i32 {}
impl AtomicNumber for u64 {}
impl AtomicNumber for i64 {}
impl AtomicNumber for f32 {}

/// Atomic operations. All are relaxed: they order nothing but themselves.
/// Each gives the value from before.
impl<T: AtomicNumber> Place<T> {
    fn atomic(self, op: AtomicOp, value: impl IntoValue<T>) -> Expr<T> {
        let value = value.into_value();
        if T::SCALAR.is_float() {
            let is_shared = matches!(self.base.root, PlaceRoot::Shared { .. });
            let (has_sums, bits_only) = Builder::with(|b| {
                let target = b.target();
                (target.float_atomics, is_shared && !target.shared_float_atomics)
            });
            if op == AtomicOp::Add && (bits_only || !has_sums) {
                return self.add_by_exchange(value);
            }
            if bits_only {
                return Self::from_bits(self.bits().atomic(op, Self::to_bits(value)));
            }
        }
        let place = self.atomic_place();
        Expr::new(Builder::with(|b| b.emit(T::SCALAR, Op::Atomic { op, place, value: value.id() })))
    }

    /// The place of the bits. The type has 32 of them, as the only float here.
    fn bits(self) -> Place<u32> {
        Place::new(self.base)
    }

    fn to_bits(value: Expr<T>) -> Expr<u32> {
        Expr::new(Builder::with(|b| b.bitcast(value.id(), Scalar::U32)))
    }

    fn from_bits(bits: Expr<u32>) -> Expr<T> {
        Expr::new(Builder::with(|b| b.bitcast(bits.id(), T::SCALAR)))
    }

    fn atomic_place(self) -> MemoryPlace {
        Builder::with(|b| b.expect_own(self.base.kernel));
        match self.base.root {
            PlaceRoot::Buffer(address) => MemoryPlace::Buffer(address),
            PlaceRoot::Shared { first, index } => MemoryPlace::Shared { id: SharedID(first.0 + self.base.leaf), index },
            PlaceRoot::Local { .. } => Builder::with(|b| {
                b.error("atomic operations work on buffers and shared arrays, not on local variables");
                MemoryPlace::Shared { id: SharedID(0), index: b.u32(0) }
            }),
        }
    }

    /// Exchanges the sum until nobody was faster. What is compared stays an integer: on its
    /// way through a float a device may change the bits of a NaN, and the loop would not end.
    fn add_by_exchange(self, value: Expr<T>) -> Expr<T> {
        let old = Flow::variable(self.bits().atomic_load());
        Flow::while_loop(
            || true,
            || {
                let expected = old.get();
                let sum = Self::to_bits(Self::from_bits(expected) + value);
                let found = self.bits().atomic_compare_exchange(expected, sum);
                old.set(found);
                Flow::if_then(found.compare(crate::ir::CompareOp::Eq, expected), Flow::break_loop);
            },
        );
        Self::from_bits(old.get())
    }

    /// Reads the element.
    pub fn atomic_load(self) -> Expr<T> {
        self.atomic(AtomicOp::Load, T::from_f64(0.0))
    }

    /// Writes the element.
    pub fn atomic_store(self, value: impl IntoValue<T>) {
        self.atomic(AtomicOp::Store, value);
    }

    /// Writes the element, and gives what it held before.
    pub fn atomic_exchange(self, value: impl IntoValue<T>) -> Expr<T> {
        self.atomic(AtomicOp::Exchange, value)
    }

    /// Adds to the element, and gives what it held before. Integers wrap.
    pub fn atomic_add(self, value: impl IntoValue<T>) -> Expr<T> {
        self.atomic(AtomicOp::Add, value)
    }
}

/// The atomic operations that only integers have.
impl<T: AtomicNumber + Integer> Place<T> {
    /// Subtracts from the element, and gives what it held before. Integers wrap.
    pub fn atomic_sub(self, value: impl IntoValue<T>) -> Expr<T> {
        self.atomic(AtomicOp::Sub, value)
    }

    /// Keeps the smaller value, and gives what the element held before.
    pub fn atomic_min(self, value: impl IntoValue<T>) -> Expr<T> {
        self.atomic(AtomicOp::Min, value)
    }

    /// Keeps the larger value, and gives what the element held before.
    pub fn atomic_max(self, value: impl IntoValue<T>) -> Expr<T> {
        self.atomic(AtomicOp::Max, value)
    }

    /// Keeps the bits that both have, and gives what the element held before.
    pub fn atomic_and(self, value: impl IntoValue<T>) -> Expr<T> {
        self.atomic(AtomicOp::And, value)
    }

    /// Keeps the bits that either has, and gives what the element held before.
    pub fn atomic_or(self, value: impl IntoValue<T>) -> Expr<T> {
        self.atomic(AtomicOp::Or, value)
    }

    /// Keeps the bits that one of them has, and gives what the element held before.
    pub fn atomic_xor(self, value: impl IntoValue<T>) -> Expr<T> {
        self.atomic(AtomicOp::Xor, value)
    }

    /// Writes `value` if the place holds `expected`; the result equals
    /// `expected` exactly if it did.
    pub fn atomic_compare_exchange(self, expected: impl IntoValue<T>, value: impl IntoValue<T>) -> Expr<T> {
        let (expected, value) = (expected.into_value().id(), value.into_value().id());
        let place = self.atomic_place();
        Expr::new(Builder::with(|b| b.emit(T::SCALAR, Op::CompareExchange { place, expected, value })))
    }
}
