//! Variables and elements of buffers: what a kernel reads and assigns to.
//!
//! A [`Place`] (or the structure that `#[derive(KernelType)]` makes) says which type is
//! there, and its [`PlaceBase`] where. Values go in and out as their scalars, the leaves
//! of the type ([`Leaf`]).

use super::implement::copy_and_debug;
use super::types::Leaf;
use super::{IntoValue, KernelType, Number, Value, Vector};
use crate::ir::{Address, Builder, LocalID, MemoryPlace, Op, SharedID, Statement, ValueID};
use std::marker::PhantomData;

/// A place that values of one type are read from and written to.
///
/// # Safety
///
/// All leaves of the type must exist at the base.
pub unsafe trait Variable: Copy + 'static {
    /// The type of the values.
    type Type: KernelType;

    /// Where the leaves of the value are. Only Mibri and its macros have a use for it.
    fn base(&self) -> PlaceBase;

    /// Reads the value.
    fn get(&self) -> Value<Self::Type> {
        let leaves: Vec<_> =
            Self::Type::leaf_list().into_iter().enumerate().map(|(i, leaf)| self.base().load(i, leaf)).collect();
        // SAFETY: the place holds a value of the type.
        unsafe { Self::Type::from_leaves(&leaves) }
    }

    /// Writes a value.
    fn set(&self, value: impl IntoValue<Self::Type>) {
        let mut leaves = Vec::new();
        Self::Type::to_leaves(&value.into_value(), &mut leaves);
        for (i, (leaf, value)) in Self::Type::leaf_list().into_iter().zip(leaves).enumerate() {
            self.base().store(i, leaf, value);
        }
    }
}

/// The place of a scalar or vector.
pub struct Place<T> {
    pub(super) base: PlaceBase,
    of: PhantomData<fn() -> T>,
}

copy_and_debug!(Place.base);

impl<T> Place<T> {
    /// All leaves of the type must exist at `base`.
    pub(crate) fn new(base: PlaceBase) -> Self {
        Self { base, of: PhantomData }
    }
}

// SAFETY: places are only made where the leaves exist.
unsafe impl<T: KernelType> Variable for Place<T> {
    type Type = T;

    fn base(&self) -> PlaceBase {
        self.base
    }
}

impl<T: Number, const N: usize> Place<Vector<T, N>> {
    /// The components from `FIRST` on, as a place of their own.
    ///
    /// # Safety
    ///
    /// `U` must be a vector of them or, for one, their type.
    unsafe fn components<const FIRST: usize, U: KernelType>(self) -> U::Place {
        const { assert!(FIRST < N) };
        let part = self.base.part(FIRST, FIRST as u32 * T::SCALAR.size());
        // SAFETY: the vector has these components.
        unsafe { U::place(part) }
    }
}

/// `name | same => first count`: the consecutive components that can be assigned to.
macro_rules! place_components {
    ($($($name:ident)|+ => $first:literal $n:tt;)*) => {
        impl<T: Number, const N: usize> Place<Vector<T, N>> {
            $($(
                place_components!(@ $name $first $n);
            )+)*
        }
    };
    (@ $name:ident $first:literal 1) => {
        /// One component.
        pub fn $name(self) -> Place<T> {
            // SAFETY: a component has the type `T`.
            unsafe { self.components::<$first, T>() }
        }
    };
    (@ $name:ident $first:literal $n:literal) => {
        /// Some of the components.
        pub fn $name(self) -> Place<Vector<T, $n>> {
            const { assert!($first + $n - 1 < N) };
            // SAFETY: there are enough components, as checked above.
            unsafe { self.components::<$first, Vector<T, $n>>() }
        }
    };
}

place_components! {
    x | r => 0 1;
    y | g => 1 1;
    z | b => 2 1;
    w | a => 3 1;
    xy | rg => 0 2;
    yz | gb => 1 2;
    zw | ba => 2 2;
    xyz | rgb => 0 3;
    yzw | gba => 1 3;
}

/// Where a place is, whatever its type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaceBase {
    pub(crate) root: PlaceRoot,
    /// The first of the root's leaves this place covers.
    pub(crate) leaf: u32,
    /// The kernel it belongs to, see [`Builder::serial`].
    pub(crate) kernel: u64,
}

/// The variable or element that a place is, or is a part of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PlaceRoot {
    /// Leaf `n` is at its offset from this address.
    Buffer(Address),
    /// Leaf `n` is in the `n`th array from this one.
    Shared { first: SharedID, index: ValueID },
    /// Leaf `n` is in the `n`th variable from this one, which were declared in
    /// `block`.
    Local { first: LocalID, index: Option<ValueID>, block: u32 },
}

impl PlaceBase {
    /// The part that starts `leaf` leaves and `offset` bytes further.
    pub fn part(self, leaf: usize, offset: u32) -> Self {
        let root = match self.root {
            PlaceRoot::Buffer(address) => PlaceRoot::Buffer(Address { offset: address.offset + offset, ..address }),
            root => root,
        };
        Self { root, leaf: self.leaf + leaf as u32, ..self }
    }

    /// The memory of a place that has just one leaf, for what works on buffers and shared
    /// arrays only. Reports `message` for a variable.
    pub(super) fn memory(self, message: &str) -> MemoryPlace {
        Builder::with(|b| {
            b.expect_own(self.kernel);
            match self.root {
                PlaceRoot::Buffer(address) => MemoryPlace::Buffer(address),
                PlaceRoot::Shared { first, index } => MemoryPlace::Shared { id: SharedID(first.0 + self.leaf), index },
                PlaceRoot::Local { .. } => {
                    b.error(message);
                    MemoryPlace::Shared { id: SharedID(0), index: b.u32(0) }
                }
            }
        })
    }

    /// Reports the use of what belongs to another kernel, and that of a variable where its
    /// block is over.
    fn expect_usable(self, b: &mut Builder) {
        b.expect_own(self.kernel);
        if let PlaceRoot::Local { block, .. } = self.root {
            b.expect_open(block);
        }
    }

    fn load(self, index: usize, leaf: Leaf) -> ValueID {
        let part = self.part(index, leaf.offset);
        let op = match part.root {
            PlaceRoot::Buffer(address) => Op::Load(address),
            PlaceRoot::Shared { first, index } => Op::LoadShared { id: SharedID(first.0 + part.leaf), index },
            PlaceRoot::Local { first, index, .. } => Op::LoadLocal { id: LocalID(first.0 + part.leaf), index },
        };
        Builder::with(|b| {
            self.expect_usable(b);
            b.emit(leaf.scalar, op)
        })
    }

    fn store(self, index: usize, leaf: Leaf, value: ValueID) {
        let part = self.part(index, leaf.offset);
        let statement = match part.root {
            PlaceRoot::Buffer(address) => Statement::Store { address, value },
            PlaceRoot::Shared { first, index } => {
                Statement::StoreShared { id: SharedID(first.0 + part.leaf), index, value }
            }
            PlaceRoot::Local { first, index, .. } => {
                Statement::StoreLocal { id: LocalID(first.0 + part.leaf), index, value }
            }
        };
        Builder::with(|b| {
            self.expect_usable(b);
            // (A buffer has no type of its own: what is wider would reach what lies behind the element.)
            let found = b.scalar(value);
            if found != leaf.scalar {
                b.error(format!("a {found:?} is written to a place for a {:?}", leaf.scalar));
            }
            if let Statement::StoreLocal { id, .. } = statement {
                b.note_assignment(id);
            }
            b.push(statement);
        });
    }
}

/// The base of a place that holds a `T`, as structures keep it.
pub struct BaseOf<T> {
    base: PlaceBase,
    of: PhantomData<fn() -> T>,
}

copy_and_debug!(BaseOf.base);

impl<T: KernelType> BaseOf<T> {
    /// # Safety
    ///
    /// All leaves of the type must exist at `base`. (The fields of a derived
    /// place can be named in the module of its structure, so that anyone there
    /// could put one together; with a base of something smaller it would reach
    /// what comes behind.)
    pub unsafe fn new(base: PlaceBase) -> Self {
        Self { base, of: PhantomData }
    }

    /// The base itself.
    pub fn get(self) -> PlaceBase {
        self.base
    }
}
