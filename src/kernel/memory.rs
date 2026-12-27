use super::{Argument, Element, Expr, Flow, IntoValue, KernelType, Leaf, Number, Staged, Vector};
use crate::ir::{
    Access, Address, AtomicOp, BinaryOp, Builder, Constant, LocalID, MemoryPlace, Op, Root, Scalar, SharedID,
    Statement, ValueID,
};
use crate::program::Invocation;
use bytemuck::{Pod, Zeroable};
use std::marker::PhantomData;

/// Where the scalars of a place are.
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

/// Something that can be assigned to: a variable or an element, or a part of
/// one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaceBase {
    pub(crate) root: PlaceRoot,
    /// The first of the root's leaves this place covers.
    pub(crate) leaf: u32,
    /// The kernel it belongs to, see [`Builder::serial`].
    pub(crate) kernel: u64,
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

    /// Reports the use of a variable where its block is over.
    fn expect_open(self, b: &mut Builder) {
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
            b.expect_own(self.kernel);
            self.expect_open(b);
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
            b.expect_own(self.kernel);
            self.expect_open(b);
            b.push(statement);
        });
    }
}

/// The base of a place that holds a `T`, as structures keep it.
pub struct BaseOf<T> {
    base: PlaceBase,
    of: PhantomData<fn() -> T>,
}

impl<T> std::fmt::Debug for BaseOf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("BaseOf").field(&self.base).finish()
    }
}

impl<T> Clone for BaseOf<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for BaseOf<T> {}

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

/// A place that values of one type are read from and written to.
///
/// # Safety
///
/// All leaves of the type must exist at the base.
pub unsafe trait Variable: Copy + 'static {
    /// The type of the values.
    type Type: KernelType;

    /// Where the leaves of the value are.
    fn base(&self) -> PlaceBase;

    /// Reads the value.
    fn get(&self) -> <Self::Type as KernelType>::Value {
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
    base: PlaceBase,
    of: PhantomData<fn() -> T>,
}

impl<T> std::fmt::Debug for Place<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Place").field(&self.base).finish()
    }
}

impl<T> Clone for Place<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Place<T> {}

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

/// Scalars with atomic operations.
pub trait AtomicNumber: Number {
    /// Whether only addition, exchange, load and store exist.
    const FLOAT: bool = false;
}

impl AtomicNumber for u32 {}
impl AtomicNumber for i32 {}
impl AtomicNumber for u64 {}
impl AtomicNumber for i64 {}
impl AtomicNumber for f32 {
    const FLOAT: bool = true;
}

/// Atomic operations. All are relaxed: they order nothing but themselves.
/// Each gives the value from before.
impl<T: AtomicNumber> Place<T> {
    fn atomic(self, op: AtomicOp, value: impl IntoValue<T>) -> Expr<T> {
        let value = value.into_value().id();
        if T::FLOAT {
            // Metal knows atomic floats in buffers only.
            let bits_only = matches!(self.base.root, PlaceRoot::Shared { .. })
                && Builder::with(|b| b.target().backend == crate::BackendKind::Metal);
            let own = bits_only || Builder::with(|b| !b.target().float_atomics);
            match op {
                AtomicOp::Load | AtomicOp::Store | AtomicOp::Exchange if bits_only => {
                    let place = self.atomic_place();
                    return Expr::new(Builder::with(|b| {
                        let value = b.bitcast(value, Scalar::U32);
                        let old = b.emit(Scalar::U32, Op::Atomic { op, place, value });
                        b.bitcast(old, T::SCALAR)
                    }));
                }
                AtomicOp::Load | AtomicOp::Store | AtomicOp::Exchange => {}
                AtomicOp::Add if !own => {}
                AtomicOp::Add => return self.add_by_exchange(Expr::new(value)),
                _ => {
                    Builder::with(|b| b.error("floats can only be added, exchanged, loaded and stored atomically"));
                }
            }
        }
        let place = self.atomic_place();
        Expr::new(Builder::with(|b| b.emit(T::SCALAR, Op::Atomic { op, place, value })))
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

    fn add_by_exchange(self, value: Expr<T>) -> Expr<T> {
        let old = Flow::variable(self.atomic_load());
        let bits = Place::<u32>::new(self.base);
        Flow::while_loop(
            || true,
            || {
                let expected = old.get();
                let place = bits.atomic_place();
                let (expected_bits, new) = (expected.bitcast_u32(), (expected + value).bitcast_u32());
                let found = Expr::<u32>::new(Builder::with(|b| {
                    b.emit(Scalar::U32, Op::CompareExchange { place, expected: expected_bits.id(), value: new.id() })
                }));
                old.set(Expr::<T>::new(Builder::with(|b| b.bitcast(found.id(), T::SCALAR))));
                Flow::if_then(found.compare(crate::ir::CompareOp::Eq, expected_bits), Flow::break_loop);
            },
        );
        old.get()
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
        if T::FLOAT {
            Builder::with(|b| b.error("compare-exchange floats as the integers of their bits"));
        }
        let place = self.atomic_place();
        Expr::new(Builder::with(|b| b.emit(T::SCALAR, Op::CompareExchange { place, expected, value })))
    }
}

impl<T: AtomicNumber> Expr<T> {
    fn bitcast_u32(self) -> Expr<u32> {
        Expr::new(Builder::with(|b| b.bitcast(self.id(), Scalar::U32)))
    }
}

/// What can index a buffer or array: a `u32` of the kernel or a constant.
pub trait IntoIndex {
    /// The index as a value of the kernel.
    fn into_index(self) -> Expr<u32>;
}

impl IntoIndex for Expr<u32> {
    fn into_index(self) -> Expr<u32> {
        self
    }
}

macro_rules! constant_index {
    ($($type:ty),*) => {
        $(
            impl IntoIndex for $type {
                fn into_index(self) -> Expr<u32> {
                    match u32::try_from(self) {
                        Ok(index) => index.constant(),
                        Err(_) => {
                            Builder::with(|b| b.error(format!("the constant index {self} is out of range")));
                            0u32.constant()
                        }
                    }
                }
            }
        )*
    };
}

constant_index!(u32, i32, usize);

/// Consecutive elements inside a kernel: a buffer, a part of one, an array
/// shared by a workgroup or an array of the invocation.
///
/// An index beyond the end of a buffer reads as zero and writes nothing; in
/// shared and private arrays it means the last element. A device created
/// without checks leaves both undefined.
pub struct View<T> {
    root: ViewRoot,
    /// Elements skipped, for a part of a buffer.
    start: Option<ValueID>,
    length: ValueID,
    /// The kernel it belongs to, see [`Builder::serial`].
    kernel: u64,
    of: PhantomData<fn() -> T>,
}

impl<T> std::fmt::Debug for View<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("View").field("root", &self.root).field("length", &self.length).finish_non_exhaustive()
    }
}

#[derive(Clone, Copy, Debug)]
enum ViewRoot {
    Buffer(Root),
    Shared(SharedID),
    Local(LocalID, u32),
}

impl<T> Clone for View<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for View<T> {}

impl<T: KernelType> View<T> {
    fn new(b: &Builder, root: ViewRoot, length: ValueID) -> Self {
        Self { root, start: None, length, kernel: b.serial(), of: PhantomData }
    }

    /// Adds a buffer parameter to the kernel being built.
    pub fn parameter(access: Access) -> Self
    where
        T: Element,
    {
        Builder::with(|b| {
            let (root, offset) = b.buffer_parameter(size_of::<T>() as u32, T::ALIGN, access);
            let length = b.argument(Scalar::U32, offset + 8);
            Self::new(b, ViewRoot::Buffer(root), length)
        })
    }

    /// An array shared by the workgroup, with undefined contents.
    pub fn shared(length: u32) -> Self {
        const { assert!(T::PLAIN, "textures and samplers cannot be in shared memory") };
        let leaves = T::leaf_list();
        Builder::with(|b| {
            let ids: Vec<_> = leaves.iter().map(|leaf| b.shared(leaf.scalar, length)).collect();
            let length = b.u32(length);
            Self::new(b, ViewRoot::Shared(ids[0]), length)
        })
    }

    /// An array of the invocation, whose elements are zero.
    pub fn private(length: u32) -> Self {
        const { assert!(T::PLAIN, "textures and samplers need a value: use `Flow::array`") };
        let array = Self::unfilled(length);
        let zeros: Vec<_> = T::leaf_list()
            .iter()
            .map(|leaf| Builder::with(|b| b.constant(Constant { scalar: leaf.scalar, bits: 0 })))
            .collect();
        // SAFETY: the type is plain.
        array.fill(length, unsafe { T::from_leaves(&zeros) });
        array
    }

    /// Sets the `length` elements of the array.
    pub(super) fn fill(self, length: u32, value: T::Value) {
        Flow::for_each(Flow::range::<u32>(0, length), |i| self.at(i).set(value));
    }

    /// An array of the invocation, with undefined contents.
    pub(super) fn unfilled(length: u32) -> Self {
        let leaves = T::leaf_list();
        Builder::with(|b| {
            let ids: Vec<_> = leaves.iter().map(|leaf| b.local(leaf.scalar, Some(length))).collect();
            let length = b.u32(length);
            Self::new(b, ViewRoot::Local(ids[0], b.innermost()), length)
        })
    }

    /// Number of elements, at most `u32::MAX`.
    pub fn len(self) -> Expr<u32> {
        Expr::new(self.length)
    }

    /// Whether there are no elements.
    pub fn is_empty(self) -> Expr<bool> {
        self.len().compare(crate::ir::CompareOp::Eq, 0)
    }

    /// The element at `index`: what `view[index]` means in a kernel. Outside of a buffer it reads as zero and is
    /// not written; in other arrays the index is held to the last element.
    pub fn at(self, index: impl IntoIndex) -> T::Place {
        let index = index.into_index().id();
        let root = Builder::with(|b| {
            b.expect_own(self.kernel);
            let inside = match b.constant_of(self.length) {
                Some(length) => (b.maximum(index) as u64) < length.bits,
                None => false,
            };
            let checked = b.is_checked() && !inside;
            match self.root {
                ViewRoot::Buffer(root) => PlaceRoot::Buffer(Address {
                    root,
                    base: self.start,
                    index,
                    stride: size_of::<T>() as u32,
                    offset: 0,
                    bound: checked.then_some(self.length),
                }),
                ViewRoot::Shared(first) => PlaceRoot::Shared { first, index: self.clamped(b, index, checked) },
                ViewRoot::Local(first, block) => {
                    PlaceRoot::Local { first, index: Some(self.clamped(b, index, checked)), block }
                }
            }
        });
        // SAFETY: the elements have the type `T`, and the index is checked.
        unsafe { T::place(PlaceBase { root, leaf: 0, kernel: self.kernel }) }
    }

    fn clamped(self, b: &mut Builder, index: ValueID, checked: bool) -> ValueID {
        if !checked {
            return index;
        }
        let one = b.u32(1);
        let last = b.binary(BinaryOp::Sub, self.length, one);
        b.binary(BinaryOp::Min, index, last)
    }

    /// The `length` elements from `start` on, or as many as there are. Only
    /// buffers have parts.
    pub fn slice(self, start: impl IntoValue<u64>, length: impl IntoValue<u32>) -> Self {
        let (start, length) = (start.into_value(), length.into_value());
        if !matches!(self.root, ViewRoot::Buffer(_)) {
            Builder::with(|b| b.error("only a buffer can be sliced"));
            return self;
        }
        let checked = Builder::with(|b| {
            b.expect_own(self.kernel);
            b.is_checked()
        });
        let (start, length) = if checked {
            let all = self.len().cast::<u64>();
            let start = start.min(all);
            let length = length.cast::<u64>().min(all - start).cast::<u32>();
            // Element 0 of every view must exist, even of an empty one.
            (start.min(all - 1), length)
        } else {
            (start, length)
        };
        let start = match self.start {
            Some(before) => Expr::<u64>::new(before) + start,
            None => start,
        };
        Self { start: Some(start.id()), length: length.id(), ..self }
    }
}

/// The device address of a buffer's element, which kernels can follow. The
/// buffers it leads to must be named to the invocation
/// ([`Invocation::uses`](crate::Invocation::uses)).
#[repr(transparent)]
pub struct Pointer<T> {
    address: u64,
    of: PhantomData<fn() -> T>,
}

impl<T> std::fmt::Debug for Pointer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Pointer({:#x})", self.address)
    }
}

impl<T> Clone for Pointer<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Pointer<T> {}

// SAFETY: a transparent `u64`; the marker has no size.
unsafe impl<T: 'static> Zeroable for Pointer<T> {}
// SAFETY: as above, every bit pattern is a valid `u64`.
unsafe impl<T: 'static> Pod for Pointer<T> {}

impl<T> Pointer<T> {
    /// The pointer with this device address.
    pub fn from_address(address: u64) -> Self {
        Self { address, of: PhantomData }
    }

    /// The address in the memory of the device.
    pub fn address(self) -> u64 {
        self.address
    }
}

// SAFETY: a transparent `u64`.
unsafe impl<T: Element> KernelType for Pointer<T> {
    const ALIGN: u32 = Scalar::U64.size();

    type Value = PointerValue<T>;
    type Place = Place<Self>;

    fn leaves(offset: u32, out: &mut Vec<Leaf>) {
        out.push(Leaf { scalar: Scalar::U64, offset });
    }

    unsafe fn from_leaves(leaves: &[ValueID]) -> PointerValue<T> {
        PointerValue { address: Expr::new(leaves[0]), of: PhantomData }
    }

    fn to_leaves(value: &PointerValue<T>, out: &mut Vec<ValueID>) {
        out.push(value.address.id());
    }

    unsafe fn place(base: PlaceBase) -> Place<Self> {
        Place::new(base)
    }

    fn constant(self) -> PointerValue<T> {
        PointerValue { address: self.address.constant(), of: PhantomData }
    }
}

impl<T: Element> Argument for Pointer<T> {
    type Host<'a> = Self;

    fn bind(host: Self, invocation: &mut Invocation) {
        invocation.data(&host);
    }
}

/// A [`Pointer`] inside a kernel.
pub struct PointerValue<T> {
    address: Expr<u64>,
    of: PhantomData<fn() -> T>,
}

impl<T> std::fmt::Debug for PointerValue<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("PointerValue").field(&self.address).finish()
    }
}

impl<T> Clone for PointerValue<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for PointerValue<T> {}

impl<T: Element> IntoValue<Pointer<T>> for PointerValue<T> {
    fn into_value(self) -> Self {
        self
    }
}

impl<T: Element> Staged for PointerValue<T> {
    type Type = Pointer<T>;

    fn stage(self) -> Self {
        self
    }
}

impl<T: Element> PointerValue<T> {
    /// The pointer with this device address.
    pub fn from_address(address: Expr<u64>) -> Self {
        Self { address, of: PhantomData }
    }

    /// The address in the memory of the device.
    pub fn address(self) -> Expr<u64> {
        self.address
    }

    /// The `length` elements the pointer leads to.
    ///
    /// # Safety
    ///
    /// When the kernel runs, the pointer must lead to that many elements (at
    /// least one) of a live buffer that the invocation was told it uses.
    pub unsafe fn view(self, length: impl IntoValue<u32>) -> View<T> {
        let length = length.into_value().id();
        Builder::with(|b| View::new(b, ViewRoot::Buffer(Root::Pointer(self.address.id())), length))
    }
}
