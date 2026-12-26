//! Ready-made parallel algorithms. Each is a description of what to do that
//! records its kernels into a list of commands.

use crate::buffer::Buffer;
use crate::commands::{Commands, Dispatch};
use crate::device::{BackendKind, Device, DeviceKind};
use crate::error::{Error, Result};
use crate::ir::{BinaryOp, Builder, CompareOp, Scalar, Stage, TileShape};
use crate::kernel::{
    Element, Expr, Float, Flow, Global, Group, KernelType, Language, Local, Number, Shader, Subgroup, Tile, Variable,
    View,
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

/// Blocks for processors. One thread is good at a long piece of memory, and at
/// taking one step after the other: there, a workgroup is a single subgroup, or
/// a single invocation, which goes through many elements.
struct Long;

impl Long {
    /// Elements of a block: enough to be worth starting, few enough to stay in
    /// a cache and to be shared evenly between threads.
    const BLOCK: u32 = 1 << 15;

    fn suits(device: &Device) -> bool {
        device.backend().target().long_loops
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
                let blocks = Length::of(&input)?.div_ceil(Self::reach(&device, Self::ITEMS));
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

    /// Elements that a block has, if an invocation takes `items`.
    fn reach(device: &Device, items: u32) -> u32 {
        if Long::suits(device) { Long::BLOCK } else { Self::WORKGROUP * items }
    }

    /// Writes one element for each block, see [`reach`](Self::reach).
    fn blocks<T: Number>(
        commands: &mut Commands,
        operation: Operation,
        items: u32,
        input: &Buffer<T>,
        output: &Buffer<T>,
    ) -> Result<()> {
        let device = commands.device();
        let groups = Length::of(input)?.div_ceil(Self::reach(device, items));
        let kernel = if Long::suits(device) {
            Self::long_block(device.info().subgroup_size, operation, input, output)
        } else {
            Self::block(operation, items, input, output)
        };
        commands.dispatch(kernel, Dispatch::Groups([groups, 1, 1]))?;
        Ok(())
    }

    #[kernel(workgroup = lanes)]
    fn long_block<T: Number>(#[constant] lanes: u32, #[constant] operation: Operation, input: &[T], output: &mut [T]) {
        let first = Group::id().x * Long::BLOCK;
        let end = input.len().min(first + Long::BLOCK);
        let nothing = operation.identity::<T>().constant();
        // Several sums at a time, because each has to wait for itself.
        let sums = [0u32, 1, 2, 3].map(|_| Flow::variable(nothing));
        let totals = [0u32, 1, 2, 3].map(|_| Flow::variable(nothing));
        let row = lanes * 4;
        let whole = (end - first) / row;
        for step in 0..whole {
            #[unroll]
            for (i, sum) in (0u32..).zip(sums) {
                let next = input[first + step * row + i * lanes + Subgroup::lane()];
                sum.set(operation.combine(sum.get(), next));
            }
            // As few after each other as an invocation of `block` takes: a
            // small float is lost in a large sum.
            if step % Reduce::ITEMS == Reduce::ITEMS - 1 {
                #[unroll]
                for (sum, total) in sums.into_iter().zip(totals) {
                    total.set(operation.combine(total.get(), sum.get()));
                    sum.set(nothing);
                }
            }
        }
        let mut rest = nothing;
        for at in (first + whole * row)..end {
            // The same in all lanes, and counted in one.
            let next = input[at];
            rest = operation.combine(rest, (Subgroup::lane() == 0).select::<T>(next, nothing));
        }
        let mut all = rest;
        #[unroll]
        for (sum, total) in sums.into_iter().zip(totals) {
            all = operation.combine(all, operation.combine(total.get(), sum.get()));
        }
        output[Group::id().x] = operation.reduce_subgroup(all);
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
    /// Elements a processor adds up before it adds them to the others.
    const RUN: u32 = 64;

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
        let blocks = length.div_ceil(Reduce::reach(commands.device(), Self::ITEMS));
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
            let kernel = if Long::suits(input.device()) {
                Self::long_block(self.operation, self.inclusive, single, input, &before, output)
            } else {
                Self::block(self.operation, self.inclusive, single, input, &before, output)
            };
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

    #[kernel(workgroup = 1)]
    fn long_block<T: Number>(
        #[constant] operation: Operation,
        #[constant] inclusive: bool,
        #[constant] single: bool,
        input: &[T],
        before: &[T],
        output: &mut [T],
    ) {
        let first = Group::id().x * Long::BLOCK;
        let end = input.len().min(first + Long::BLOCK);
        let nothing = operation.identity::<T>().constant();
        let start = if single { nothing } else { before[Group::id().x] };
        // Sums of short runs and of the runs before them, because a small float
        // is lost in a large sum: one by one, many of them would be.
        let mut done = nothing;
        for run in 0..(end - first).div_ceil(Scan::RUN) {
            let from = first + run * Scan::RUN;
            let base = operation.combine(start, done);
            let mut running = nothing;
            for at in from..end.min(from + Scan::RUN) {
                let next = operation.combine(running, input[at]);
                output[at] = operation.combine(base, if inclusive { next } else { running });
                running = next;
            }
            done = operation.combine(done, running);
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
        let is_long = Long::suits(&device);
        // An even number of passes has to come out.
        let bits = if is_long && K::BITS > 8 { 8 } else { 4 };
        let blocks = length.div_ceil(if is_long { Long::BLOCK } else { Self::BLOCK });
        let groups = Dispatch::Groups([blocks, 1, 1]);
        let counts = Length::scratch::<u32>(&device, blocks << bits)?;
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
        for shift in (0..K::BITS).step_by(bits as usize) {
            let count = if is_long {
                Self::long_count(shift, bits, self.descending, &keys[0], &counts)
            } else {
                Self::count(shift, self.descending, &keys[0], &counts)
            };
            commands.dispatch(count, groups.clone())?;
            Scan::exclusive(Operation::Sum).record(commands, &counts, &counts)?;
            let [from, to] = &keys;
            let [values_from, values_to] = &values;
            let (descending, starts) = (self.descending, &counts);
            let scatter = if is_long {
                Self::long_scatter(shift, bits, descending, has_values, from, starts, values_from, to, values_to)
            } else {
                Self::scatter(shift, descending, has_values, from, starts, values_from, to, values_to)
            };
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

    /// A digit of four bits, or of eight.
    fn long_digit<K: SortKey>(key: Expr<K>, shift: u32, bits: u32, descending: bool) -> Expr<u32> {
        let low = Self::digit(key, shift, descending);
        if bits == 4 { low } else { low | Self::digit(key, shift + 4, descending) << 4 }
    }

    #[kernel(workgroup = 1)]
    fn long_count<K: SortKey>(
        #[constant] shift: u32,
        #[constant] bits: u32,
        #[constant] descending: bool,
        keys: &[K],
        counts: &mut [u32],
    ) {
        let digits = 1u32 << bits;
        let totals = Group::shared::<u32>(digits);
        for digit in 0..digits {
            totals[digit] = 0;
        }
        let first = Group::id().x * Long::BLOCK;
        for at in first..keys.len().min(first + Long::BLOCK) {
            totals[Sort::long_digit(keys[at], shift, bits, descending)] += 1;
        }
        for digit in 0..digits {
            counts[digit * Group::count().x + Group::id().x] = totals[digit];
        }
    }

    #[kernel(workgroup = 1)]
    fn long_scatter<K: SortKey, V: Element>(
        #[constant] shift: u32,
        #[constant] bits: u32,
        #[constant] descending: bool,
        #[constant] has_values: bool,
        keys: &[K],
        starts: &[u32],
        values: &[V],
        keys_out: &mut [K],
        values_out: &mut [V],
    ) {
        let digits = 1u32 << bits;
        let places = Group::shared::<u32>(digits);
        for digit in 0..digits {
            places[digit] = starts[digit * Group::count().x + Group::id().x];
        }
        let first = Group::id().x * Long::BLOCK;
        for at in first..keys.len().min(first + Long::BLOCK) {
            let key = keys[at];
            let digit = Sort::long_digit(key, shift, bits, descending);
            let to = places[digit];
            places[digit] = to + 1;
            keys_out[to] = key;
            if has_values {
                values_out[to] = values[at];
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
    /// Whether `a` and `b` are stored column after column. Their strides are
    /// then the elements from a column to the next.
    pub transposed: [bool; 2],
    /// Adds the product to what `c` holds instead of replacing it.
    pub accumulate: bool,
}

/// Which elements of the output a kernel of [`MatMul`] computes at a time.
#[derive(Clone, Copy, Debug)]
struct Panel {
    rows: u32,
    columns: u32,
    transposed: [bool; 2],
    accumulate: bool,
    /// Subgroups that share the inner dimension.
    parts: u32,
}

impl MatMul {
    /// Rows of `c` that a subgroup of a processor computes at a time, and
    /// columns for each lane.
    const ROWS: u32 = 4;
    const COLUMNS: u32 = 2;
    /// The most rows and columns that a kernel for GPUs holds the sums of in
    /// each lane.
    const WIDE: u32 = 8;
    /// Fewer subgroups than this leave a part of a GPU idle.
    const BUSY: u32 = 1024;
    /// The same for subgroups with matrix units.
    const MANY: u32 = 256;
    /// Tiles a subgroup computes, along both axes of `c`.
    const TILES: u32 = 2;
    /// The same for a thread of a processor, at most.
    const CACHED_TILES: u32 = 4;
    /// The part of a product that whole tiles have to cover on a processor.
    const COVERED: f64 = 0.75;
    /// Workgroups that the threads of a processor can share evenly.
    const SHARED: u32 = 64;
    /// Rows of `b` that are read at a time on processors with caches.
    const CACHED: u32 = 256;
    /// Rows of `a` that are widened at a time, see [`widened`](Self::widened).
    const WIDENED: u32 = 512;

    /// Matrices without gaps between their rows.
    pub const fn new(rows: u32, inner: u32, columns: u32) -> Self {
        Self { rows, inner, columns, strides: [inner, columns, columns], transposed: [false; 2], accumulate: false }
    }

    /// Says that `a` or `b` is stored column after column, without gaps
    /// between the columns. Set other [`strides`](Self::strides) after this.
    ///
    /// Weights of neural networks are often stored so that `x * W` needs
    /// `b` this way: `MatMul::new(tokens, inputs, outputs).transposed(false, true)`
    /// takes the row of weights for each output.
    pub const fn transposed(self, a: bool, b: bool) -> Self {
        let a_stride = if a { self.rows } else { self.inner };
        let b_stride = if b { self.inner } else { self.columns };
        Self { transposed: [a, b], strides: [a_stride, b_stride, self.strides[2]], ..self }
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
        let stored = |rows, columns, transposed| if transposed { (columns, rows) } else { (rows, columns) };
        let (a_rows, a_columns) = stored(self.rows, self.inner, self.transposed[0]);
        let (b_rows, b_columns) = stored(self.inner, self.columns, self.transposed[1]);
        let sizes = [
            (a_rows, a_columns, self.strides[0], a.len()),
            (b_rows, b_columns, self.strides[1], b.len()),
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

    /// Divides the product between the kernels.
    fn parts<T: Float, O: Float>(
        &self,
        commands: &mut Commands,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let [a_stride, b_stride, c_stride] = self.strides;
        let (rows, columns) = (self.rows, self.columns);
        let whole = Part { a_stride, b_stride, c_stride, row: 0, column: 0, rows, columns, from: 0, to: self.inner };
        let device = commands.device().clone();
        let target = device.backend().target();
        let alignment = target.tile_alignment as u64;
        let is_aligned = |shape: &TileShape| {
            // From one tile to the next, along both axes and in both factors.
            let steps = [shape.rows, shape.inner, shape.columns, a_stride, b_stride];
            let starts = [a.pointer().address(), b.pointer().address()];
            steps.iter().map(|n| *n as u64 * T::SCALAR.size() as u64).chain(starts).all(|n| n.is_multiple_of(alignment))
        };
        let fits = |shape: &&TileShape| shape.a == T::SCALAR && shape.b == T::SCALAR && is_aligned(shape);
        let mut shapes: Vec<_> = target.tiles.iter().filter(fits).copied().collect();
        // The most precise sums, of the largest tiles.
        let precise = shapes.iter().map(|shape| shape.accumulator.size()).max();
        shapes.retain(|shape| Some(shape.accumulator.size()) == precise && shape.inner <= self.inner);
        shapes.sort_by_key(|shape| std::cmp::Reverse(shape.rows * shape.inner * shape.columns));
        self.cover(commands, &shapes, whole, a, b, c)
    }

    /// Computes a part of the output: as much as possible with whole tiles of
    /// the first shape, and what is left at the edges with the shapes after it,
    /// or without any.
    fn cover<T: Float, O: Float>(
        &self,
        commands: &mut Commands,
        shapes: &[TileShape],
        part: Part,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let Some((shape, smaller)) = shapes.split_first() else {
            return match T::SCALAR {
                Scalar::F64 => self.general::<T, O, f64>(commands, part, a, b, c),
                _ => self.general::<T, O, f32>(commands, part, a, b, c),
            };
        };
        // Several tiles share what is loaded for them, if that leaves enough
        // subgroups to do. A single one is still better than none.
        let lengths = [(part.rows, shape.rows), (part.columns, shape.columns)];
        let tiles = if commands.device().info().kind == DeviceKind::CPU {
            // One thread takes many, as it has a cache for them, if there are
            // enough for all threads.
            let tiles = |most: u32| lengths.map(|(length, tile)| (length / tile).clamp(1, most));
            let groups = |[down, across]: [u32; 2]| {
                (part.rows / (shape.rows * down)).saturating_mul(part.columns / (shape.columns * across))
            };
            let is_enough = |tiles: &[u32; 2]| groups(*tiles) >= Self::SHARED;
            (2..=Self::CACHED_TILES).rev().map(tiles).find(is_enough).unwrap_or([1; 2])
        } else {
            let [down, across] = lengths.map(|(length, tile)| length / (tile * Self::TILES));
            let is_large = down.saturating_mul(across) >= Self::MANY;
            [down, across].map(|count| if is_large && count > 0 { Self::TILES } else { 1 })
        };
        // Not every device has room for the sums of the largest.
        let is_direct = Self::stores_tiles(commands.device(), O::SCALAR, shape);
        let has_room = |[down, across]: &[u32; 2]| {
            let sums = (shape.rows * down) as u64 * (shape.columns * across) as u64;
            is_direct || sums * shape.accumulator.size() as u64 <= commands.device().info().max_shared_memory as u64
        };
        let Some(tiles) = [tiles, [1, tiles[1]], [tiles[0], 1], [1; 2]].into_iter().find(has_room) else {
            return self.cover(commands, smaller, part, a, b, c);
        };
        let (height, width) = (shape.rows * tiles[0], shape.columns * tiles[1]);
        let inside = Part { rows: part.rows / height * height, columns: part.columns / width * width, ..part };
        // A processor is not that much slower without tiles, and loses more time
        // where large edges are left.
        let work = |part: Part, inner: u32| part.rows as f64 * part.columns as f64 * inner as f64;
        let covered = work(inside, part.to / shape.inner * shape.inner) / work(part, part.to);
        let is_worth_it = commands.device().info().kind != DeviceKind::CPU || covered >= Self::COVERED;
        if inside.rows == 0 || inside.columns == 0 || !is_worth_it {
            return self.cover(commands, smaller, part, a, b, c);
        }
        // What is left of the inner dimension is added to `c`, if that holds the
        // sums as they are. Otherwise the tile kernel does it, element by
        // element.
        let end =
            if O::SCALAR.size() >= shape.accumulator.size() { part.to / shape.inner * shape.inner } else { part.to };
        let main = Part { to: end, ..inside };
        match shape.accumulator {
            Scalar::F16 => self.tiled::<T, O, half::f16>(commands, *shape, tiles, main, a, b, c)?,
            Scalar::F32 => self.tiled::<T, O, f32>(commands, *shape, tiles, main, a, b, c)?,
            other => return Err(Error::Invalid(format!("tiles with sums of {other:?}"))),
        }
        if end < part.to {
            self.accumulate().cover(commands, &[], Part { from: end, ..inside }, a, b, c)?;
        }
        // The edges: with smaller tiles, or with fewer of the only ones.
        let shapes = if smaller.is_empty() { shapes } else { smaller };
        if inside.columns < part.columns {
            let (column, columns) = (part.column + inside.columns, part.columns - inside.columns);
            self.cover(commands, shapes, Part { column, columns, ..part }, a, b, c)?;
        }
        if inside.rows < part.rows {
            let (row, rows) = (part.row + inside.rows, part.rows - inside.rows);
            self.cover(commands, shapes, Part { row, rows, columns: inside.columns, ..part }, a, b, c)?;
        }
        Ok(())
    }

    /// Whether tiles are stored to `c` themselves. Sums that it can hold as they
    /// are need no way through shared memory. The lanes of AMD's and NVIDIA's units
    /// hold columns, though: written from there, products took up to twice as long
    /// as with whole rows.
    fn stores_tiles(device: &Device, output: Scalar, shape: &TileShape) -> bool {
        output == shape.accumulator && matches!(device.info().backend, BackendKind::Metal | BackendKind::CPU)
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
        let (lanes, is_processor) = (info.subgroup_size, info.kind == DeviceKind::CPU);
        let is_reused = part.rows > Self::ROWS && part.columns > lanes * Self::COLUMNS;
        if is_processor && T::SCALAR.size() < S::SCALAR.size() && is_reused {
            return self.widened::<T, O, S>(commands, part, a, b, c);
        }
        // Lanes stand for neighbours in memory. In `b` these are columns of the
        // output, or steps of the inner dimension if it is transposed; for a few
        // columns only the latter gives all lanes something to do.
        let along_inner = self.transposed[1] || part.columns < lanes;
        let most = |length: u32, most: u32| length.checked_next_power_of_two().map_or(most, |n| n.min(most));
        let (rows, columns) = match (is_processor, along_inner) {
            (true, true) => (most(part.rows, Self::ROWS), most(part.columns, Self::COLUMNS)),
            (true, false) => (most(part.rows, Self::ROWS), Self::COLUMNS),
            (false, true) => (most(part.rows, Self::WIDE), most(part.columns, Self::WIDE)),
            (false, false) => (most(part.rows, Self::WIDE), Self::WIDE / 2),
        };
        // Sums between the steps are kept in `c`, which has to hold them.
        let keeps = O::SCALAR.size() >= S::SCALAR.size();
        let step = if is_processor && keeps && is_reused { Self::CACHED } else { part.to };
        let width = if along_inner { columns } else { lanes * columns };
        let groups = [part.columns.div_ceil(width), part.rows.div_ceil(rows), 1];
        // A few rows of the output are too little work for all of a GPU, unless
        // several subgroups share it.
        let parts = if is_processor {
            1
        } else {
            let missing = Self::BUSY / groups[0].saturating_mul(groups[1]).clamp(1, Self::BUSY);
            // What `add_parts` needs for each of them.
            let sums = rows * columns * if along_inner { 1 } else { lanes } * S::SCALAR.size();
            let room = (info.max_workgroup_invocations / lanes).min(info.max_shared_memory / sums);
            1 << missing.min(room).min(Self::WIDE).min((part.to - part.from) / (lanes * 2)).max(1).ilog2()
        };
        for from in (part.from..part.to).step_by(step as usize) {
            let accumulate = self.accumulate || from > part.from;
            let part = Part { from, to: part.to.min(from.saturating_add(step)), ..part };
            let panel = Panel { rows, columns, transposed: self.transposed, accumulate, parts };
            let mut kernel = Invocation::new(Stage::Compute, "matmul", concat!(module_path!(), "::matmul"));
            kernel.workgroup(lanes * parts);
            kernel.constant(&(T::SCALAR, O::SCALAR, panel, along_inner));
            Self::arguments(&mut kernel, part, a, b, c);
            kernel.body(move || {
                let body = || match (along_inner, is_processor) {
                    (true, _) => Self::inner_kernel::<T, O, S>(panel),
                    (false, true) => Self::processor_kernel::<T, O, S>(panel),
                    (false, false) => Self::outer_kernel::<T, O, S>(panel),
                };
                // SAFETY: the matrices are inside of the buffers.
                unsafe { Language::unchecked(body) }
            });
            commands.dispatch(kernel, Dispatch::Groups(groups))?;
        }
        Ok(())
    }

    /// The product on processors, which compute with `S` only and take several
    /// steps to make one from a `T`. The general kernel would do that each time
    /// it uses an element. Here it is done before, for as much at a time as
    /// stays in the caches.
    fn widened<T: Float, O: Float, S: Float>(
        &self,
        commands: &mut Commands,
        part: Part,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let device = commands.device().clone();
        let keeps = O::SCALAR.size() >= S::SCALAR.size();
        let (rows, inner) = (part.rows.min(Self::WIDENED), (part.to - part.from).min(Self::CACHED));
        let left = Length::scratch::<S>(&device, rows * inner)?;
        let right = Length::scratch::<S>(&device, inner * part.columns)?;
        let sums = if keeps { None } else { Some(Length::scratch::<S>(&device, rows * part.columns)?) };
        for row in (0..part.rows).step_by(Self::WIDENED as usize) {
            let rows = Self::WIDENED.min(part.rows - row);
            let first = (part.row + row) as usize * part.c_stride as usize + part.column as usize;
            let c = c.slice(first..);
            for from in (part.from..part.to).step_by(Self::CACHED as usize) {
                let inner = Self::CACHED.min(part.to - from);
                let start = |transposed: bool, row: u32, column: u32, stride: u32| {
                    let (line, place) = if transposed { (column, row) } else { (row, column) };
                    line as usize * stride as usize + place as usize
                };
                let [a_turned, b_turned] = self.transposed;
                let first = start(a_turned, part.row + row, from, part.a_stride);
                let size = if a_turned { [rows, inner] } else { [inner, rows] };
                commands.dispatch(Self::widen(&a.slice(first..), part.a_stride, size[0], &left), size)?;
                let a_stride = size[0];
                let first = start(b_turned, from, part.column, part.b_stride);
                let size = if b_turned { [inner, part.columns] } else { [part.columns, inner] };
                commands.dispatch(Self::widen(&b.slice(first..), part.b_stride, size[0], &right), size)?;
                let b_stride = size[0];
                let accumulate = (keeps && self.accumulate) || from > part.from;
                let part = Part {
                    a_stride,
                    b_stride,
                    c_stride: if keeps { part.c_stride } else { part.columns },
                    row: 0,
                    column: 0,
                    rows,
                    columns: part.columns,
                    from: 0,
                    to: inner,
                };
                let product = Self { accumulate, ..*self };
                match &sums {
                    None => product.general::<S, O, S>(commands, part, &left, &right, &c)?,
                    Some(sums) => product.general::<S, S, S>(commands, part, &left, &right, sums)?,
                }
            }
            if let Some(sums) = &sums {
                commands.dispatch(Self::narrow(self.accumulate, sums, &c, part.c_stride), [part.columns, rows])?;
            }
        }
        Ok(())
    }

    /// Copies rows that are `stride` elements apart to rows of `width`.
    #[kernel]
    fn widen<T: Float, S: Float>(from: &[T], stride: u32, width: u32, to: &mut [S]) {
        let id = Global::id();
        to[id.y * width + id.x] = from[id.y * stride + id.x].cast::<S>();
    }

    /// Writes sums without gaps between their rows to rows that are `stride`
    /// elements apart, or adds them.
    #[kernel]
    fn narrow<O: Float, S: Float>(#[constant] accumulate: bool, sums: &[S], to: &mut [O], stride: u32) {
        let id = Global::id();
        let sum = sums[id.y * Global::size().x + id.x];
        let place = id.y * stride + id.x;
        to[place] = if accumulate { to[place].cast::<S>() + sum } else { sum }.cast::<O>();
    }

    /// Where an element of a factor is, by its row and column in the product.
    fn place(transposed: bool, row: Expr<u32>, column: Expr<u32>, stride: Expr<u32>) -> Expr<u32> {
        if transposed { column * stride + row } else { row * stride + column }
    }

    /// Takes the arguments of a kernel that computes `width` columns with a
    /// workgroup, and calls `body` for the workgroup's rows and columns, once
    /// for the inside of the matrix and once for its edge. There the last row
    /// and column are computed again instead of what does not exist.
    fn panels<T: Float, O: Float>(panel: Panel, width: u32, body: impl Fn(&Factors<T>, &Output<O>)) {
        let part = Shader::argument::<Part>();
        let a = View::<T>::parameter(crate::ir::Access::Read);
        let b = View::<T>::parameter(crate::ir::Access::Read);
        let c = View::<O>::parameter(crate::ir::Access::ReadWrite);
        let group = Group::id();
        let (row, column) = (group.y() * panel.rows, group.x() * width);
        let run = |inside: bool| {
            let factors = Factors { a, b, part, panel, row, column, inside };
            body(&factors, &Output { c, part, accumulate: panel.accumulate, row, column, inside });
        };
        // (The end of the block may not fit into 32 bits.)
        let inside = (part.rows - row).compare(CompareOp::Ge, panel.rows)
            & (part.columns - column).compare(CompareOp::Ge, width);
        Flow::if_else(inside, || run(true), || run(false));
    }

    fn sums<S: Float>(rows: usize, columns: usize) -> Vec<Vec<<S as KernelType>::Place>> {
        let zero = || Flow::variable(S::from_f64(0.0).constant());
        (0..rows).map(|_| (0..columns).map(|_| zero()).collect()).collect()
    }

    /// `sums += left * right`, for a column of `a` and a row of `b`.
    fn add_products<S: Float>(sums: &[Vec<<S as KernelType>::Place>], left: &[Expr<S>], right: &[Expr<S>]) {
        for (left, sums) in left.iter().zip(sums) {
            for (right, sum) in right.iter().zip(sums) {
                sum.set(sum.get() + *left * *right);
            }
        }
    }

    /// Lanes are columns of the output, a block of the inner dimension at a
    /// time that stays in the caches of a processor.
    fn processor_kernel<T: Float, O: Float, S: Float>(panel: Panel) {
        let [lanes, ..] = Local::size();
        Self::panels::<T, O>(panel, lanes * panel.columns, |factors, output| {
            let part = factors.part;
            let rows: Vec<_> = (0..panel.rows).map(|row| factors.row(row.constant())).collect();
            let columns: Vec<_> = (0..panel.columns).map(|i| factors.column(Local::index() + i * lanes)).collect();
            let sums = Self::sums::<S>(rows.len(), columns.len());
            Flow::for_each(Flow::range::<u32>(part.from, part.to), |k: Expr<u32>| {
                let right: Vec<_> = columns.iter().map(|column| factors.right::<S>(k, *column)).collect();
                let left: Vec<_> = rows.iter().map(|row| factors.left::<S>(*row, k)).collect();
                Self::add_products(&sums, &left, &right);
            });
            for (row, sums) in (0u32..).zip(&sums) {
                for (i, sum) in (0u32..).zip(sums) {
                    output.write(row.constant(), Local::index() + i * lanes, sum.get(), true.constant());
                }
            }
        });
    }

    /// Lanes are columns of the output. All of them need the same elements of
    /// `a`: each lane loads those for one step of the inner dimension, and gives
    /// them to the others when it is their turn.
    fn outer_kernel<T: Float, O: Float, S: Float>(panel: Panel) {
        let (lane, lanes) = (Subgroup::lane(), Subgroup::size());
        let shared = Self::room_for_parts::<S>(panel, lanes);
        Self::panels::<T, O>(panel, lanes * panel.columns, |factors, output| {
            let rows: Vec<_> = (0..panel.rows).map(|row| factors.row(row.constant())).collect();
            let sums = Self::sums::<S>(rows.len(), panel.columns as usize);
            // What is the same in all lanes is where a part of the matrix starts,
            // and only what differs is an index: GPUs add these two while they
            // load.
            let first_column = factors.column(0u32.constant());
            let columns: Vec<_> = (0..panel.columns)
                .map(|i| lane + i * lanes)
                .map(|column| if factors.inside { column } else { factors.column(column) - first_column })
                .collect();
            let right = |k: Expr<u32>| -> Vec<_> {
                let line = Factors::part(factors.b, k * factors.part.b_stride + first_column);
                columns.iter().map(|column| line.at(*column).get().cast::<S>()).collect()
            };
            let (from, to) = factors.inner();
            let blocks = (to - from) / lanes;
            Flow::for_each(Flow::range::<u32>(0, blocks), |block: Expr<u32>| {
                let first = from + block * lanes;
                let own = |row: &Expr<u32>| {
                    if panel.transposed[0] {
                        return factors.left::<S>(*row, first + lane);
                    }
                    Factors::part(factors.a, *row * factors.part.a_stride + first).at(lane).get().cast::<S>()
                };
                let own: Vec<_> = rows.iter().map(own).collect();
                for step in 0..lanes {
                    let left: Vec<_> = own.iter().map(|own| Subgroup::shuffle(*own, step)).collect();
                    Self::add_products(&sums, &left, &right(first + step));
                }
            });
            Flow::for_each(Flow::range::<u32>(from + blocks * lanes, to), |k: Expr<u32>| {
                let left: Vec<_> = rows.iter().map(|row| factors.left::<S>(*row, k)).collect();
                Self::add_products(&sums, &left, &right(k));
            });
            let sums: Vec<_> = sums.iter().flatten().map(|sum| sum.get()).collect();
            // Each lane has sums of its own, which the subgroups add up.
            let sums = Self::add_parts(panel, shared, &sums, lanes);
            Flow::if_then(Subgroup::id().compare(CompareOp::Eq, 0), || {
                for (n, sum) in (0u32..).zip(sums) {
                    let (row, i) = (n / panel.columns, n % panel.columns);
                    output.write(row.constant(), lane + i * lanes, sum, true.constant());
                }
            });
        });
    }

    /// Lanes are steps of the inner dimension, and add up what they have at the
    /// end.
    fn inner_kernel<T: Float, O: Float, S: Float>(panel: Panel) {
        let (lane, lanes) = (Subgroup::lane(), Subgroup::size());
        let shared = Self::room_for_parts::<S>(panel, 1);
        Self::panels::<T, O>(panel, panel.columns, |factors, output| {
            let rows: Vec<_> = (0..panel.rows).map(|row| factors.row(row.constant())).collect();
            let columns: Vec<_> = (0..panel.columns).map(|column| factors.column(column.constant())).collect();
            let sums = Self::sums::<S>(rows.len(), columns.len());
            let step = |k: Expr<u32>| {
                let left: Vec<_> = rows.iter().map(|row| factors.left::<S>(*row, k)).collect();
                let right: Vec<_> = columns.iter().map(|column| factors.right::<S>(k, *column)).collect();
                Self::add_products(&sums, &left, &right);
            };
            let (from, to) = factors.inner();
            let blocks = (to - from) / lanes;
            Flow::for_each(Flow::range::<u32>(0, blocks), |block: Expr<u32>| step(from + block * lanes + lane));
            let last = from + blocks * lanes + lane;
            Flow::if_then(last.compare(CompareOp::Lt, to), || step(last));
            let sums: Vec<_> = sums.iter().flatten().map(|sum| Subgroup::add(sum.get())).collect();
            let sums = Self::add_parts(panel, shared, &sums, 1);
            let first = Subgroup::id().compare(CompareOp::Eq, 0) & lane.compare(CompareOp::Eq, 0);
            Flow::if_then(first, || {
                for (n, sum) in (0u32..).zip(sums) {
                    let (row, column) = (n / panel.columns, n % panel.columns);
                    output.write(row.constant(), column.constant(), sum, true.constant());
                }
            });
        });
    }

    /// Memory for [`add_parts`](Self::add_parts), if there is something to add. The
    /// kernels ask for it once, although they describe the product twice.
    fn room_for_parts<S: Float>(panel: Panel, lanes: u32) -> Option<View<S>> {
        (panel.parts > 1).then(|| Group::shared(panel.parts * panel.rows * panel.columns * lanes))
    }

    /// Adds up what the subgroups of a workgroup have, each of the first `lanes`
    /// lanes for itself. The first subgroup gets the result.
    fn add_parts<S: Float>(panel: Panel, shared: Option<View<S>>, sums: &[Expr<S>], lanes: u32) -> Vec<Expr<S>> {
        let Some(shared) = shared else { return sums.to_vec() };
        let count = sums.len() as u32;
        let place = |part: Expr<u32>, n: u32| (part * count + n) * lanes + Subgroup::lane();
        let takes_part = Subgroup::lane().compare(CompareOp::Lt, lanes);
        Flow::if_then(takes_part, || {
            for (n, sum) in (0u32..).zip(sums) {
                shared.at(place(Subgroup::id(), n)).set(*sum);
            }
        });
        Group::barrier();
        let totals: Vec<_> = sums.iter().map(|sum| Flow::variable(*sum)).collect();
        Flow::if_then(takes_part & Subgroup::id().compare(CompareOp::Eq, 0), || {
            for part in 1..panel.parts {
                for (n, total) in (0u32..).zip(&totals) {
                    total.set(total.get() + shared.at(place(part.constant(), n)).get());
                }
            }
        });
        totals.iter().map(|total| total.get()).collect()
    }

    fn tiled<T: Float, O: Float, S: Float>(
        &self,
        commands: &mut Commands,
        shape: TileShape,
        tiles: [u32; 2],
        part: Part,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let (accumulate, transposed) = (self.accumulate, self.transposed);
        let is_direct = Self::stores_tiles(commands.device(), O::SCALAR, &shape);
        let mut kernel = Invocation::new(Stage::Compute, "matmul_tiles", concat!(module_path!(), "::matmul_tiles"));
        kernel.workgroup(commands.device().info().subgroup_size);
        kernel.constant(&(shape, tiles, O::SCALAR, transposed, accumulate, is_direct));
        Self::arguments(&mut kernel, part, a, b, c);
        // SAFETY: the matrices are inside of the buffers.
        kernel.body(move || unsafe {
            Language::unchecked(|| {
                if is_direct {
                    Self::direct_kernel::<T, S>(shape, tiles, transposed, accumulate);
                } else {
                    Self::tile_kernel::<T, O, S>(shape, tiles, transposed, accumulate);
                }
            })
        });
        let groups = [part.columns / (shape.columns * tiles[1]), part.rows / (shape.rows * tiles[0]), 1];
        commands.dispatch(kernel, Dispatch::Groups(groups))?;
        Ok(())
    }

    /// Adds the products of whole tiles to `sums`, for the output from `row` and
    /// `column` on.
    fn add_tiles<T: Float, S: Float>(
        shape: TileShape,
        transposed: [bool; 2],
        [a, b]: [View<T>; 2],
        part: <Part as KernelType>::Value,
        [row, column]: [Expr<u32>; 2],
        sums: &[Vec<Tile<S>>],
    ) {
        /// # Safety
        ///
        /// As for [`Tile::load`].
        unsafe fn load<T: Number>(
            tile: Tile<T>,
            from: View<T>,
            transposed: bool,
            row: Expr<u32>,
            column: Expr<u32>,
            stride: Expr<u32>,
        ) {
            let start = MatMul::place(transposed, row, column, stride);
            // SAFETY: the caller vouches for it.
            unsafe {
                if transposed { tile.load_transposed(from, start, stride) } else { tile.load(from, start, stride) }
            }
        }
        let whole = part.to / shape.inner;
        Flow::for_each(Flow::range::<u32>(0, whole), |step: Expr<u32>| {
            let k = step * shape.inner;
            let left: Vec<_> = (0..sums.len()).map(|_| Tile::<T>::a(shape)).collect();
            let right: Vec<_> = (0..sums[0].len()).map(|_| Tile::<T>::b(shape)).collect();
            for (i, tile) in (0..).zip(&left) {
                // SAFETY: whole tiles lie inside of the matrices.
                unsafe { load(*tile, a, transposed[0], row + i * shape.rows, k, part.a_stride) };
            }
            for (i, tile) in (0..).zip(&right) {
                // SAFETY: as above.
                unsafe { load(*tile, b, transposed[1], k, column + i * shape.columns, part.b_stride) };
            }
            for (left, sums) in left.iter().zip(sums) {
                for (right, sum) in right.iter().zip(sums) {
                    sum.add_product(*left, *right);
                }
            }
        });
    }

    /// The tile kernel where `c` holds sums as the matrix units make them.
    fn direct_kernel<T: Float, S: Float>(shape: TileShape, tiles: [u32; 2], transposed: [bool; 2], accumulate: bool) {
        let part = Shader::argument::<Part>();
        let a = View::<T>::parameter(crate::ir::Access::Read);
        let b = View::<T>::parameter(crate::ir::Access::Read);
        let c = View::<S>::parameter(crate::ir::Access::ReadWrite);
        let group = Group::id();
        let row = part.row + group.y() * (shape.rows * tiles[0]);
        let column = part.column + group.x() * (shape.columns * tiles[1]);
        let place =
            |i: usize, j: usize| (row + i as u32 * shape.rows) * part.c_stride + column + j as u32 * shape.columns;
        let sums: Vec<Vec<_>> =
            (0..tiles[0]).map(|_| (0..tiles[1]).map(|_| Tile::<S>::accumulator(shape)).collect()).collect();
        let each = |act: &dyn Fn(Tile<S>, Expr<u32>)| {
            for (i, sums) in sums.iter().enumerate() {
                for (j, sum) in sums.iter().enumerate() {
                    act(*sum, place(i, j));
                }
            }
        };
        if accumulate {
            // SAFETY: whole tiles lie inside of the matrices.
            each(&|sum, place| unsafe { sum.load(c, place, part.c_stride) });
        }
        Self::add_tiles(shape, transposed, [a, b], part, [row, column], &sums);
        // SAFETY: as above.
        each(&|sum, place| unsafe { sum.store(c, place, part.c_stride) });
    }

    /// The tile kernel for other types of `c`.
    fn tile_kernel<T: Float, O: Float, S: Float>(
        shape: TileShape,
        tiles: [u32; 2],
        transposed: [bool; 2],
        accumulate: bool,
    ) {
        let part = Shader::argument::<Part>();
        let a = View::<T>::parameter(crate::ir::Access::Read);
        let b = View::<T>::parameter(crate::ir::Access::Read);
        let c = View::<O>::parameter(crate::ir::Access::ReadWrite);
        let (height, width) = (shape.rows * tiles[0], shape.columns * tiles[1]);
        let group = Group::id();
        let (row, column) = (part.row + group.y() * height, part.column + group.x() * width);
        let sums: Vec<Vec<_>> =
            (0..tiles[0]).map(|_| (0..tiles[1]).map(|_| Tile::<S>::accumulator(shape)).collect()).collect();
        Self::add_tiles(shape, transposed, [a, b], part, [row, column], &sums);
        let whole = part.to / shape.inner;
        let results = Group::shared::<S>(height * width);
        for (i, sums) in (0..).zip(&sums) {
            for (j, sum) in (0..).zip(sums) {
                // SAFETY: the array has room for all tiles.
                unsafe { sum.store(results, i * shape.rows * width + j * shape.columns, width) };
            }
        }
        Group::barrier();
        let [lanes, ..] = Local::size();
        let write_back = |i: Expr<u32>| {
            let element = Local::index() + i * lanes;
            let write = || {
                let (r, s) = (row + element / width, column + element % width);
                let mut sum = Flow::variable(results.at(element).get());
                // The rest of the inner dimension, less than a tile.
                Flow::for_each(Flow::range::<u32>(whole * shape.inner, part.to), |k: Expr<u32>| {
                    let product = a.at(Self::place(transposed[0], r, k, part.a_stride)).get().cast::<S>()
                        * b.at(Self::place(transposed[1], k, s, part.b_stride)).get().cast::<S>();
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
        };
        let steps = (height * width).div_ceil(lanes);
        if Builder::with(|b| b.target().backend) == BackendKind::CPU {
            Flow::for_each(Flow::range::<u32>(0, steps), write_back);
        } else {
            // A GPU starts the next load before the one before is done, if it
            // sees both. (For a processor so much code takes a second to compile.)
            (0..steps).for_each(|i| write_back(i.constant()));
        }
    }
}

/// The factors of a [`Panel`], inside of its kernel.
struct Factors<T: Float> {
    a: View<T>,
    b: View<T>,
    part: <Part as KernelType>::Value,
    panel: Panel,
    /// Where the workgroup starts in the part.
    row: Expr<u32>,
    column: Expr<u32>,
    /// Whether all rows and columns of the workgroup exist.
    inside: bool,
}

impl<T: Float> Factors<T> {
    /// The elements of a factor from one on.
    fn part(factor: View<T>, start: Expr<u32>) -> View<T> {
        factor.slice(start.cast::<u64>(), factor.len())
    }

    fn row(&self, row: Expr<u32>) -> Expr<u32> {
        let row = self.row + row;
        self.part.row + if self.inside { row } else { row.min(self.part.rows - 1) }
    }

    fn column(&self, column: Expr<u32>) -> Expr<u32> {
        let column = self.column + column;
        self.part.column + if self.inside { column } else { column.min(self.part.columns - 1) }
    }

    /// The steps of the inner dimension that the subgroup takes.
    fn inner(&self) -> (Expr<u32>, Expr<u32>) {
        let (from, to) = (self.part.from, self.part.to);
        if self.panel.parts == 1 {
            return (from, to);
        }
        // Whole blocks for all but the last.
        let lanes = Subgroup::size();
        let steps = ((to - from) / (lanes * self.panel.parts)) * lanes;
        let start = from + Subgroup::id() * steps;
        let is_last = Subgroup::id().compare(CompareOp::Eq, self.panel.parts - 1);
        (start, is_last.select::<u32>(to, start + steps))
    }

    fn left<S: Float>(&self, row: Expr<u32>, k: Expr<u32>) -> Expr<S> {
        self.a.at(MatMul::place(self.panel.transposed[0], row, k, self.part.a_stride)).get().cast::<S>()
    }

    fn right<S: Float>(&self, k: Expr<u32>, column: Expr<u32>) -> Expr<S> {
        self.b.at(MatMul::place(self.panel.transposed[1], k, column, self.part.b_stride)).get().cast::<S>()
    }
}

/// Where the sums of a [`Panel`] go.
struct Output<O: Float> {
    c: View<O>,
    part: <Part as KernelType>::Value,
    accumulate: bool,
    row: Expr<u32>,
    column: Expr<u32>,
    inside: bool,
}

impl<O: Float> Output<O> {
    /// Writes a sum, if `condition` holds and the place exists.
    fn write<S: Float>(&self, row: Expr<u32>, column: Expr<u32>, sum: Expr<S>, condition: Expr<bool>) {
        let (row, column) = (self.row + row, self.column + column);
        let mut condition = condition;
        if !self.inside {
            condition = condition
                & row.compare(CompareOp::Lt, self.part.rows)
                & column.compare(CompareOp::Lt, self.part.columns);
        }
        Flow::if_then(condition, || {
            let place = self.c.at((self.part.row + row) * self.part.c_stride + self.part.column + column);
            let sum = if self.accumulate { place.get().cast::<S>() + sum } else { sum };
            place.set(sum.cast::<O>());
        });
    }
}
