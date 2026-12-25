//! Ready-made parallel algorithms. Each is a description of what to do that
//! records its kernels into a list of commands.

use crate::buffer::Buffer;
use crate::commands::{Commands, Dispatch};
use crate::device::{Device, DeviceKind};
use crate::error::{Error, Result};
use crate::ir::{BinaryOp, CompareOp, Scalar, Stage, TileShape};
use crate::kernel::{
    Element, Expr, Float, Flow, Group, KernelType, Language, Local, Number, Shader, Subgroup, Tile, Variable, View,
};
use crate::program::Invocation;
use mibri_macros::kernel;

/// How [`Reduce`] and [`Scan`] put two elements together. Integers wrap. The
/// order of the elements is not kept, so sums and products of floats are
/// rounded differently from device to device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Operation {
    Sum,
    Product,
    /// NaN counts as nothing.
    Min,
    /// NaN counts as nothing.
    Max,
}

impl Operation {
    /// What changes nothing when put together with something else.
    pub fn identity<T: Number>(self) -> T {
        T::from_f64(match self {
            Self::Sum => 0.0,
            Self::Product => 1.0,
            Self::Min => f64::INFINITY,
            Self::Max => f64::NEG_INFINITY,
        })
    }

    /// Puts two values together inside a kernel.
    pub fn combine<T: Number>(self, a: Expr<T>, b: Expr<T>) -> Expr<T> {
        a.binary(
            match self {
                Self::Sum => BinaryOp::Add,
                Self::Product => BinaryOp::Mul,
                Self::Min => BinaryOp::Min,
                Self::Max => BinaryOp::Max,
            },
            b,
        )
    }

    /// Puts the values of all lanes together.
    pub fn reduce_subgroup<T: Number>(self, value: Expr<T>) -> Expr<T> {
        match self {
            Self::Sum => Subgroup::add(value),
            Self::Product => Subgroup::mul(value),
            Self::Min => Subgroup::min(value),
            Self::Max => Subgroup::max(value),
        }
    }

    /// Puts the values of all lower lanes together.
    pub fn scan_subgroup<T: Number>(self, value: Expr<T>) -> Expr<T> {
        if self == Self::Sum {
            return Subgroup::exclusive_add(value);
        }
        let (lane, size) = (Subgroup::lane(), Subgroup::size());
        let below = |value: Expr<T>, distance: u32| {
            let source = Subgroup::shuffle(value, (lane - distance) & (size - 1));
            lane.compare(CompareOp::Ge, distance).select::<T>(source, self.identity::<T>())
        };
        let steps = (0..size.ilog2()).map(|step| 1u32 << step);
        steps.fold(below(value, 1), |value, distance| self.combine(value, below(value, distance)))
    }

    /// Puts the values of all lower invocations of the workgroup together. A
    /// barrier: every invocation must get here.
    pub fn scan_workgroup<T: Number>(self, value: Expr<T>) -> Expr<T> {
        let [scanned] = self.scan_workgroup_all([value]);
        scanned
    }

    /// [`scan_workgroup`](Self::scan_workgroup) for several values at a time.
    pub fn scan_workgroup_all<T: Number, const N: usize>(self, values: [Expr<T>; N]) -> [Expr<T>; N] {
        let below = values.map(|value| self.scan_subgroup(value));
        let subgroups = Local::size().iter().product::<u32>().div_ceil(Subgroup::size());
        if subgroups == 1 {
            return below;
        }
        let count = N as u32;
        let totals = Group::shared::<T>(subgroups * count);
        let own = Subgroup::id() * count;
        Flow::if_then(Subgroup::lane().compare(CompareOp::Eq, Subgroup::size() - 1), || {
            for (n, (value, below)) in (0..count).zip(values.iter().zip(&below)) {
                totals.at(own + n).set(self.combine(*below, *value));
            }
        });
        Group::barrier();
        let sums = [(); N].map(|()| Flow::variable(self.identity::<T>().constant()));
        Flow::for_each(Flow::range::<u32>(0, Subgroup::id()), |subgroup: Expr<u32>| {
            for (n, sum) in (0..count).zip(&sums) {
                sum.set(self.combine(sum.get(), totals.at(subgroup * count + n).get()));
            }
        });
        std::array::from_fn(|n| self.combine(sums[n].get(), below[n]))
    }
}

/// Lengths these algorithms can index with 32 bits.
struct Length;

impl Length {
    fn of<T: Element>(buffer: &Buffer<T>) -> Result<u32> {
        match u32::try_from(buffer.len()) {
            Ok(length) if length <= 1 << 31 => Ok(length),
            _ => Err(Error::Invalid("the algorithms take at most 2^31 elements".to_owned())),
        }
    }

    fn scratch<T: Element>(device: &Device, length: u32) -> Result<Buffer<T>> {
        let memory = device.scratch(length as u64 * size_of::<T>() as u64)?;
        Ok(Buffer::from_memory(device, memory, length as usize))
    }
}

/// Puts all elements of a buffer together into one.
///
/// ```no_run
/// # fn main() -> mibri::Result<()> {
/// use mibri::algorithm::{Operation, Reduce};
/// let device = mibri::Device::new()?;
/// let numbers = device.buffer_from(&[1.0f32, 2.0, 3.0])?;
/// let sum = device.buffer::<f32>(1)?;
/// let mut commands = device.commands();
/// Reduce::new(Operation::Sum).record(&mut commands, &numbers, &sum)?;
/// commands.submit()?;
/// assert_eq!(sum.read()?, [6.0]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reduce {
    pub operation: Operation,
}

impl Reduce {
    const WORKGROUP: u32 = 256;
    /// Elements each invocation takes.
    const ITEMS: u32 = 16;

    pub const fn new(operation: Operation) -> Self {
        Self { operation }
    }

    /// Writes the result to the first element of `output`.
    pub fn record<T: Number>(&self, commands: &mut Commands, input: &Buffer<T>, output: &Buffer<T>) -> Result<()> {
        let device = commands.device().clone();
        let mut input = input.clone();
        commands.together(|commands| {
            loop {
                let blocks = Length::of(&input)?.div_ceil(Self::WORKGROUP * Self::ITEMS);
                let last = blocks == 1;
                let results = if last { output.slice(..1) } else { Length::scratch(&device, blocks)? };
                Self::blocks(commands, self.operation, Self::ITEMS, &input, &results)?;
                if last {
                    return Ok(());
                }
                input = results;
            }
        })
    }

    /// Writes one element for each `items * WORKGROUP` elements.
    fn blocks<T: Number>(
        commands: &mut Commands,
        operation: Operation,
        items: u32,
        input: &Buffer<T>,
        output: &Buffer<T>,
    ) -> Result<()> {
        let groups = Length::of(input)?.div_ceil(Self::WORKGROUP * items);
        commands.dispatch(Self::block(operation, items, input, output), Dispatch::Groups([groups, 1, 1]))?;
        Ok(())
    }

    #[kernel(workgroup = Reduce::WORKGROUP)]
    fn block<T: Number>(#[constant] operation: Operation, #[constant] items: u32, input: &[T], output: &mut [T]) {
        let local = Local::index();
        let size = Reduce::WORKGROUP;
        let first = Group::id().x * (size * items);
        let nothing = operation.identity::<T>().constant();
        let mut value = nothing;
        #[unroll]
        for item in 0..items {
            let at = first + item * size + local;
            let next = if at < input.len() { input[at] } else { nothing };
            value = operation.combine(value, next);
        }
        let part = operation.reduce_subgroup(value);
        let parts = Group::shared::<T>(size.div_ceil(Subgroup::size()));
        if Subgroup::lane() == 0 {
            parts[Subgroup::id()] = part;
        }
        Group::barrier();
        if local == 0 {
            let mut all = nothing;
            for i in 0..Subgroup::count() {
                all = operation.combine(all, parts[i]);
            }
            output[Group::id().x] = all;
        }
    }
}

/// Replaces each element by all elements up to it put together: a running sum
/// for [`Operation::Sum`].
///
/// Blocks are reduced, their results scanned, and then the elements of each
/// block, which takes any order of workgroups. Scans that go over the data
/// only once need workgroups to wait for each other, which not every device
/// promises to finish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scan {
    pub operation: Operation,
    /// Whether an element counts for its own result.
    pub inclusive: bool,
}

impl Scan {
    /// Elements each invocation takes.
    const ITEMS: u32 = 4;

    pub const fn inclusive(operation: Operation) -> Self {
        Self { operation, inclusive: true }
    }

    pub const fn exclusive(operation: Operation) -> Self {
        Self { operation, inclusive: false }
    }

    /// `output` must be as long as `input`, and may be the same buffer, but not
    /// another part of it that has elements in common.
    pub fn record<T: Number>(&self, commands: &mut Commands, input: &Buffer<T>, output: &Buffer<T>) -> Result<()> {
        let length = Length::of(input)?;
        if output.len() != input.len() {
            return Err(Error::Invalid("the output of a scan is as long as its input".to_owned()));
        }
        if input.overlaps(output) && input.pointer().address() != output.pointer().address() {
            return Err(Error::Invalid("a scan cannot be written over another part of its input".to_owned()));
        }
        let blocks = length.div_ceil(Reduce::WORKGROUP * Self::ITEMS);
        let single = blocks == 1;
        commands.together(|commands| {
            let before = if single {
                // Not read: nothing is before the only block.
                input.clone()
            } else {
                let before = Length::scratch::<T>(input.device(), blocks)?;
                Reduce::blocks(commands, self.operation, Self::ITEMS, input, &before)?;
                Self::exclusive(self.operation).record(commands, &before, &before)?;
                before
            };
            let kernel = Self::block(self.operation, self.inclusive, single, input, &before, output);
            commands.dispatch(kernel, Dispatch::Groups([blocks, 1, 1]))?;
            Ok(())
        })
    }

    #[kernel(workgroup = Reduce::WORKGROUP)]
    fn block<T: Number>(
        #[constant] operation: Operation,
        #[constant] inclusive: bool,
        #[constant] single: bool,
        input: &[T],
        before: &[T],
        output: &mut [T],
    ) {
        let items = Scan::ITEMS;
        let first = (Group::id().x * Reduce::WORKGROUP + Local::index()) * items;
        let nothing = operation.identity::<T>().constant();
        let own = Flow::array(nothing, items);
        let mut sum = nothing;
        #[unroll]
        for item in 0..items {
            let at = first + item;
            let next = if at < input.len() { input[at] } else { nothing };
            own[item] = next;
            sum = operation.combine(sum, next);
        }
        let mut running = operation.scan_workgroup(sum);
        if !single {
            running = operation.combine(before[Group::id().x], running);
        }
        #[unroll]
        for item in 0..items {
            let at = first + item;
            let next = operation.combine(running, own[item]);
            if at < output.len() {
                output[at] = if inclusive { next } else { running };
            }
            running = next;
        }
    }
}

/// A type [`Sort`] can order.
pub trait SortKey: Number {
    const BITS: u32;

    /// Four bits, from `shift` on, of a number that has the order of the keys.
    fn digit(key: Expr<Self>, shift: u32) -> Expr<u32>;
}

macro_rules! sort_keys {
    ($($type:ty, $unsigned:ty, |$bits:ident| $order:expr;)*) => {
        $(
            impl SortKey for $type {
                const BITS: u32 = <$unsigned>::BITS;

                fn digit(key: Expr<Self>, shift: u32) -> Expr<u32> {
                    let $bits = key.bitcast::<$unsigned>();
                    let order: Expr<$unsigned> = $order;
                    (order >> shift as $unsigned).cast::<u32>() & 15
                }
            }
        )*
    };
}

macro_rules! signed_keys {
    ($($type:ty, $unsigned:ty;)*) => {
        sort_keys!($($type, $unsigned, |bits| bits ^ (1 << (<$unsigned>::BITS - 1));)*);
    };
}

// The bits of floats have the order of numbers with a sign bit: those of
// negative ones grow the other way.
macro_rules! float_keys {
    ($($type:ty, $unsigned:ty;)*) => {
        sort_keys!($($type, $unsigned, |bits| {
            let sign: $unsigned = 1 << (<$unsigned>::BITS - 1);
            let negative = (bits & sign).compare(CompareOp::Ne, 0);
            negative.select::<$unsigned>(!bits, bits ^ sign)
        };)*);
    };
}

sort_keys! {
    u8, u8, |bits| bits;
    u16, u16, |bits| bits;
    u32, u32, |bits| bits;
    u64, u64, |bits| bits;
}

signed_keys! {
    i8, u8;
    i16, u16;
    i32, u32;
    i64, u64;
}

float_keys! {
    half::f16, u16;
    f32, u32;
    f64, u64;
}

type Digits = [(Expr<u32>, Expr<bool>); Sort::ITEMS as usize];

/// Sorts keys, and values along with them if wanted. Equal keys stay in their
/// order. Floats are ordered as by `total_cmp`.
///
/// A radix sort with digits of four bits: the digits of each block are
/// counted, the counts scanned, and then the elements scattered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sort {
    pub descending: bool,
}

impl Sort {
    const DIGITS: u32 = 16;
    /// Elements each invocation takes.
    const ITEMS: u32 = 4;
    const BLOCK: u32 = Reduce::WORKGROUP * Self::ITEMS;

    pub const fn ascending() -> Self {
        Self { descending: false }
    }

    pub const fn descending() -> Self {
        Self { descending: true }
    }

    pub fn record<K: SortKey>(&self, commands: &mut Commands, keys: &Buffer<K>) -> Result<()> {
        commands.together(|commands| self.passes::<K, u32>(commands, keys, None))
    }

    /// Moves each value along with its key.
    pub fn record_pairs<K: SortKey, V: Element>(
        &self,
        commands: &mut Commands,
        keys: &Buffer<K>,
        values: &Buffer<V>,
    ) -> Result<()> {
        if keys.len() != values.len() {
            return Err(Error::Invalid("a sort needs as many values as keys".to_owned()));
        }
        if keys.overlaps(values) {
            return Err(Error::Invalid("the keys and values of a sort are in different memory".to_owned()));
        }
        commands.together(|commands| self.passes(commands, keys, Some(values)))
    }

    fn passes<K: SortKey, V: Element>(
        &self,
        commands: &mut Commands,
        keys: &Buffer<K>,
        values: Option<&Buffer<V>>,
    ) -> Result<()> {
        let length = Length::of(keys)?;
        let device = commands.device().clone();
        let blocks = length.div_ceil(Self::BLOCK);
        let groups = Dispatch::Groups([blocks, 1, 1]);
        let counts = Length::scratch::<u32>(&device, blocks * Self::DIGITS)?;
        let mut keys = [keys.clone(), Length::scratch::<K>(&device, length)?];
        let has_values = values.is_some();
        let mut values = match values {
            Some(values) => [values.clone(), Length::scratch::<V>(&device, length)?],
            None => {
                let nothing = Length::scratch::<V>(&device, 1)?;
                [nothing.clone(), nothing]
            }
        };
        // There is an even number of passes, so the last one ends where the
        // keys came from.
        for shift in (0..K::BITS).step_by(4) {
            commands.dispatch(Self::count(shift, self.descending, &keys[0], &counts), groups.clone())?;
            Scan::exclusive(Operation::Sum).record(commands, &counts, &counts)?;
            let [from, to] = &keys;
            let [values_from, values_to] = &values;
            let scatter = Self::scatter(shift, self.descending, has_values, from, &counts, values_from, to, values_to);
            commands.dispatch(scatter, groups.clone())?;
            keys.swap(0, 1);
            values.swap(0, 1);
        }
        Ok(())
    }

    fn digit<K: SortKey>(key: Expr<K>, shift: u32, descending: bool) -> Expr<u32> {
        let digit = K::digit(key, shift);
        if descending { digit ^ 15 } else { digit }
    }

    /// The digits of the invocation's keys, and whether the keys exist.
    fn digits<K: SortKey>(keys: View<K>, first: Expr<u32>, shift: u32, descending: bool) -> Digits {
        [0, 1, 2, 3].map(|item| {
            let at = first + item;
            (Self::digit(keys.at(at).get(), shift, descending), at.compare(CompareOp::Lt, keys.len()))
        })
    }

    /// How often each digit occurs in the invocation's keys, two counts of 16
    /// bits in a word: a block has at most 1024 keys.
    fn tally(digits: Digits) -> [Expr<u32>; Self::DIGITS as usize / 2] {
        [0, 1, 2, 3, 4, 5, 6, 7].map(|word: u32| {
            digits.iter().fold(0u32.constant(), |sum, (digit, exists)| {
                let here = *exists & (*digit >> 1).compare(CompareOp::Eq, word);
                sum + here.select::<u32>(1u32.constant() << ((*digit & 1) * 16), 0)
            })
        })
    }

    /// The count of a digit in what [`tally`](Self::tally) gives.
    fn count_of(tally: [Expr<u32>; Self::DIGITS as usize / 2], digit: Expr<u32>) -> Expr<u32> {
        let word = (0..).zip(tally).fold(0u32.constant(), |found, (word, count): (u32, _)| {
            (digit >> 1).compare(CompareOp::Eq, word).select::<u32>(count, found)
        });
        (word >> ((digit & 1) * 16)) & 0xffff
    }

    #[kernel(workgroup = Reduce::WORKGROUP)]
    fn count<K: SortKey>(#[constant] shift: u32, #[constant] descending: bool, keys: &[K], counts: &mut [u32]) {
        let local = Local::index();
        let first = Group::id().x * Sort::BLOCK + local * Sort::ITEMS;
        let words = Sort::DIGITS / 2;
        let totals = Group::shared::<u32>(Reduce::WORKGROUP.div_ceil(Subgroup::size()) * words);
        let digits = Sort::digits(keys, first, shift, descending);
        #[unroll]
        for (word, count) in (0u32..).zip(Sort::tally(digits)) {
            let total = Subgroup::add(count);
            if Subgroup::lane() == 0 {
                totals[Subgroup::id() * words + word] = total;
            }
        }
        Group::barrier();
        if local < Sort::DIGITS {
            let mut sum = 0u32;
            for i in 0..Subgroup::count() {
                sum += totals[i * words + local / 2];
            }
            counts[local * Group::count().x + Group::id().x] = (sum >> ((local & 1) * 16)) & 0xffff;
        }
    }

    #[kernel(workgroup = Reduce::WORKGROUP)]
    fn scatter<K: SortKey, V: Element>(
        #[constant] shift: u32,
        #[constant] descending: bool,
        #[constant] has_values: bool,
        keys: &[K],
        starts: &[u32],
        values: &[V],
        keys_out: &mut [K],
        values_out: &mut [V],
    ) {
        let first = Group::id().x * Sort::BLOCK + Local::index() * Sort::ITEMS;
        let digits = Sort::digits(keys, first, shift, descending);
        let before = Operation::Sum.scan_workgroup_all(Sort::tally(digits));
        #[unroll]
        for (item, (digit, exists)) in digits.into_iter().enumerate() {
            let at = first + item as u32;
            if exists {
                let mut to = starts[digit * Group::count().x + Group::id().x] + Sort::count_of(before, digit);
                #[unroll]
                for (earlier, _) in digits.into_iter().take(item) {
                    to += if earlier == digit { 1u32 } else { 0u32 };
                }
                keys_out[to] = keys[at];
                if has_values {
                    values_out[to] = values[at];
                }
            }
        }
    }
}

/// What the kernels of [`MatMul`] have to know: sizes, strides, and the part
/// of the output they compute.
#[repr(C)]
#[derive(Clone, Copy, Debug, mibri_macros::KernelType)]
struct Part {
    a_stride: u32,
    b_stride: u32,
    c_stride: u32,
    row: u32,
    column: u32,
    rows: u32,
    columns: u32,
    /// The range of the inner dimension.
    from: u32,
    to: u32,
}

/// The matrix product `c = a * b`, with matrices stored row after row.
///
/// Uses the matrix units of the device where it has any ([`Tile`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatMul {
    /// Rows of `a` and `c`.
    pub rows: u32,
    /// Columns of `a` and rows of `b`.
    pub inner: u32,
    /// Columns of `b` and `c`.
    pub columns: u32,
    /// Elements from a row to the next, for `a`, `b` and `c`.
    pub strides: [u32; 3],
    /// Adds the product to what `c` holds instead of replacing it.
    pub accumulate: bool,
}

impl MatMul {
    /// Rows of `c` an invocation of the general kernel computes, and columns.
    const ROWS: u32 = 4;
    const COLUMNS: u32 = 2;
    /// Tiles a subgroup computes, along both axes of `c`.
    const TILES: u32 = 2;
    /// Rows of `b` that are read at a time on processors with caches.
    const CACHED: u32 = 256;

    /// Matrices without gaps between their rows.
    pub const fn new(rows: u32, inner: u32, columns: u32) -> Self {
        Self { rows, inner, columns, strides: [inner, columns, columns], accumulate: false }
    }

    pub const fn strides(self, a: u32, b: u32, c: u32) -> Self {
        Self { strides: [a, b, c], ..self }
    }

    pub const fn accumulate(self) -> Self {
        Self { accumulate: true, ..self }
    }

    /// Sums are computed with at least 32 bits, except in matrix units that
    /// only have 16.
    pub fn record<T: Float, O: Float>(
        &self,
        commands: &mut Commands,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let sizes = [
            (self.rows, self.inner, self.strides[0], a.len()),
            (self.inner, self.columns, self.strides[1], b.len()),
            (self.rows, self.columns, self.strides[2], c.len()),
        ];
        for ((rows, columns, stride, length), name) in sizes.into_iter().zip(["a", "b", "c"]) {
            let end = rows.saturating_sub(1) as u64 * stride as u64 + columns as u64;
            if rows == 0 || columns == 0 || stride < columns {
                return Err(Error::Invalid(format!("the matrix {name} has rows of no or too many elements")));
            }
            if end > length as u64 || end > u32::MAX as u64 {
                return Err(Error::Invalid(format!("the matrix {name} does not fit into its buffer or 2^32 elements")));
            }
        }
        if c.overlaps(a) || c.overlaps(b) {
            return Err(Error::Invalid("a product cannot be written over its factors".to_owned()));
        }
        commands.together(|commands| self.parts(commands, a, b, c))
    }

    /// Divides the product between the two kernels.
    fn parts<T: Float, O: Float>(
        &self,
        commands: &mut Commands,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let device = commands.device().clone();
        let tiles = &device.backend().target().tiles;
        let [a_stride, b_stride, c_stride] = self.strides;
        let alignment = device.backend().target().tile_alignment as u64;
        let is_aligned = |shape: &TileShape| {
            let steps = [shape.inner, shape.columns, a_stride, b_stride].map(|n| n as u64 * T::SCALAR.size() as u64);
            let starts = [a.pointer().address(), b.pointer().address()];
            steps.iter().chain(&starts).all(|bytes| bytes.is_multiple_of(alignment))
        };
        let fits = |shape: &&TileShape| shape.a == T::SCALAR && shape.b == T::SCALAR && is_aligned(shape);
        // The most precise sums, of the largest tiles.
        let value = |shape: &&TileShape| (shape.accumulator.size(), shape.rows * shape.inner * shape.columns);
        let shape = tiles.iter().filter(fits).max_by_key(value);
        let (rows, columns) = (self.rows, self.columns);
        let whole = Part { a_stride, b_stride, c_stride, row: 0, column: 0, rows, columns, from: 0, to: self.inner };
        let mut general = |part: Part| match T::SCALAR {
            Scalar::F64 => self.general::<T, O, f64>(commands, part, a, b, c),
            _ => self.general::<T, O, f32>(commands, part, a, b, c),
        };
        let Some(shape) = shape else { return general(whole) };
        let (height, width) = (shape.rows * Self::TILES, shape.columns * Self::TILES);
        let inside = Part { rows: rows / height * height, columns: columns / width * width, ..whole };
        // What does not fill whole tiles goes the general way.
        if inside.columns < columns {
            general(Part { column: inside.columns, columns: columns - inside.columns, ..whole })?;
        }
        if inside.columns == 0 {
            return Ok(());
        }
        if inside.rows < rows {
            general(Part { row: inside.rows, rows: rows - inside.rows, columns: inside.columns, ..whole })?;
        }
        if inside.rows == 0 {
            return Ok(());
        }
        match shape.accumulator {
            Scalar::F16 => self.tiled::<T, O, half::f16>(commands, *shape, inside, a, b, c),
            Scalar::F32 => self.tiled::<T, O, f32>(commands, *shape, inside, a, b, c),
            other => Err(Error::Invalid(format!("tiles with sums of {other:?}"))),
        }
    }

    fn arguments<T: Float, O: Float>(kernel: &mut Invocation, part: Part, a: &Buffer<T>, b: &Buffer<T>, c: &Buffer<O>) {
        kernel.data(&part);
        kernel.buffer(a, crate::ir::Access::Read);
        kernel.buffer(b, crate::ir::Access::Read);
        kernel.buffer(c, crate::ir::Access::ReadWrite);
    }

    fn general<T: Float, O: Float, S: Float>(
        &self,
        commands: &mut Commands,
        part: Part,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let info = commands.device().info();
        // Sums between the steps are kept in `c`, which has to hold them.
        let keeps = O::SCALAR.size() >= S::SCALAR.size();
        let step = if info.kind == DeviceKind::CPU && keeps { Self::CACHED } else { part.to };
        let lanes = info.subgroup_size;
        let groups = [part.columns.div_ceil(lanes * Self::COLUMNS), part.rows.div_ceil(Self::ROWS), 1];
        for from in (0..part.to).step_by(step as usize) {
            let part = Part { from, to: part.to.min(from.saturating_add(step)), ..part };
            let accumulate = self.accumulate || from > 0;
            let mut kernel = Invocation::new(Stage::Compute, "matmul", concat!(module_path!(), "::matmul"));
            kernel.workgroup(lanes);
            kernel.constant(&(T::SCALAR, O::SCALAR, accumulate));
            Self::arguments(&mut kernel, part, a, b, c);
            // SAFETY: the matrices are inside of the buffers.
            kernel.body(move || unsafe { Language::unchecked(|| Self::general_kernel::<T, O, S>(accumulate)) });
            commands.dispatch(kernel, Dispatch::Groups(groups))?;
        }
        Ok(())
    }

    fn general_kernel<T: Float, O: Float, S: Float>(accumulate: bool) {
        let part = Shader::argument::<Part>();
        let a = View::<T>::parameter(crate::ir::Access::Read);
        let b = View::<T>::parameter(crate::ir::Access::Read);
        let c = View::<O>::parameter(crate::ir::Access::ReadWrite);
        let [lanes, ..] = Local::size();
        let group = Group::id();
        let (first_row, first_column) = (group.y() * Self::ROWS, group.x() * (lanes * Self::COLUMNS));
        let block = |all: bool| {
            // Beyond the edge, the last row and column are computed again and
            // not written.
            let edge = |at: Expr<u32>, end: Expr<u32>| if all { at } else { at.min(end - 1) };
            let rows: Vec<_> = (0..Self::ROWS).map(|i| first_row + i).collect();
            let columns: Vec<_> = (0..Self::COLUMNS).map(|i| first_column + i * lanes + Local::index()).collect();
            let row_starts: Vec<_> =
                rows.iter().map(|row| (edge(*row, part.rows) + part.row) * part.a_stride).collect();
            let column_places: Vec<_> =
                columns.iter().map(|column| edge(*column, part.columns) + part.column).collect();
            let zero = || Flow::variable(S::from_f64(0.0).constant());
            let sums: Vec<Vec<_>> = rows.iter().map(|_| columns.iter().map(|_| zero()).collect()).collect();
            Flow::for_each(Flow::range::<u32>(part.from, part.to), |k: Expr<u32>| {
                let start = k * part.b_stride;
                let right: Vec<_> =
                    column_places.iter().map(|column| b.at(start + *column).get().cast::<S>()).collect();
                for (row, sums) in row_starts.iter().zip(&sums) {
                    let left = a.at(*row + k).get().cast::<S>();
                    for (right, sum) in right.iter().zip(sums) {
                        sum.set(sum.get() + left * *right);
                    }
                }
            });
            for (row, sums) in rows.iter().zip(&sums) {
                for (column, sum) in columns.iter().zip(sums) {
                    let write = || {
                        let place = c.at((part.row + *row) * part.c_stride + part.column + *column);
                        let sum = sum.get();
                        let sum = if accumulate { place.get().cast::<S>() + sum } else { sum };
                        place.set(sum.cast::<O>());
                    };
                    if all {
                        write();
                    } else {
                        let inside =
                            row.compare(CompareOp::Lt, part.rows) & column.compare(CompareOp::Lt, part.columns);
                        Flow::if_then(inside, write);
                    }
                }
            }
        };
        // (The end of the block may not fit into 32 bits.)
        let all = (part.rows - first_row).compare(CompareOp::Ge, Self::ROWS)
            & (part.columns - first_column).compare(CompareOp::Ge, lanes * Self::COLUMNS);
        Flow::if_else(all, || block(true), || block(false));
    }

    fn tiled<T: Float, O: Float, S: Float>(
        &self,
        commands: &mut Commands,
        shape: TileShape,
        part: Part,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let accumulate = self.accumulate;
        let mut kernel = Invocation::new(Stage::Compute, "matmul_tiles", concat!(module_path!(), "::matmul_tiles"));
        kernel.workgroup(commands.device().info().subgroup_size);
        kernel.constant(&(shape, O::SCALAR, accumulate));
        Self::arguments(&mut kernel, part, a, b, c);
        // SAFETY: the matrices are inside of the buffers.
        kernel.body(move || unsafe { Language::unchecked(|| Self::tile_kernel::<T, O, S>(shape, accumulate)) });
        let groups = [part.columns / (shape.columns * Self::TILES), part.rows / (shape.rows * Self::TILES), 1];
        commands.dispatch(kernel, Dispatch::Groups(groups))?;
        Ok(())
    }

    fn tile_kernel<T: Float, O: Float, S: Float>(shape: TileShape, accumulate: bool) {
        let part = Shader::argument::<Part>();
        let a = View::<T>::parameter(crate::ir::Access::Read);
        let b = View::<T>::parameter(crate::ir::Access::Read);
        let c = View::<O>::parameter(crate::ir::Access::ReadWrite);
        let (height, width) = (shape.rows * Self::TILES, shape.columns * Self::TILES);
        let group = Group::id();
        let (row, column) = (group.y() * height, group.x() * width);
        let sums: Vec<Vec<_>> =
            (0..Self::TILES).map(|_| (0..Self::TILES).map(|_| Tile::<S>::accumulator(shape)).collect()).collect();
        let whole = part.to / shape.inner;
        Flow::for_each(Flow::range::<u32>(0, whole), |step: Expr<u32>| {
            let k = step * shape.inner;
            let left: Vec<_> = (0..Self::TILES).map(|_| Tile::<T>::a(shape)).collect();
            let right: Vec<_> = (0..Self::TILES).map(|_| Tile::<T>::b(shape)).collect();
            for (i, tile) in (0..).zip(&left) {
                // SAFETY: whole tiles lie inside of the matrices.
                unsafe { tile.load(a, (row + i * shape.rows) * part.a_stride + k, part.a_stride) };
            }
            for (i, tile) in (0..).zip(&right) {
                // SAFETY: as above.
                unsafe { tile.load(b, k * part.b_stride + column + i * shape.columns, part.b_stride) };
            }
            for (left, sums) in left.iter().zip(&sums) {
                for (right, sum) in right.iter().zip(sums) {
                    sum.add_product(*left, *right);
                }
            }
        });
        let results = Group::shared::<S>(height * width);
        for (i, sums) in (0..).zip(&sums) {
            for (j, sum) in (0..).zip(sums) {
                // SAFETY: the array has room for all tiles.
                unsafe { sum.store(results, i * shape.rows * width + j * shape.columns, width) };
            }
        }
        Group::barrier();
        let [lanes, ..] = Local::size();
        for i in 0..(height * width).div_ceil(lanes) {
            let element = Local::index() + i * lanes;
            let write = || {
                let (r, s) = (row + element / width, column + element % width);
                let mut sum = Flow::variable(results.at(element).get());
                // The rest of the inner dimension, less than a tile.
                Flow::for_each(Flow::range::<u32>(whole * shape.inner, part.to), |k: Expr<u32>| {
                    let product =
                        a.at(r * part.a_stride + k).get().cast::<S>() * b.at(k * part.b_stride + s).get().cast::<S>();
                    sum.set(sum.get() + product);
                });
                let place = c.at(r * part.c_stride + s);
                if accumulate {
                    sum = Flow::variable(place.get().cast::<S>() + sum.get());
                }
                place.set(sum.get().cast::<O>());
            };
            if (height * width).is_multiple_of(lanes) {
                write();
            } else {
                Flow::if_then(element.compare(CompareOp::Lt, height * width), write);
            }
        }
    }
}
