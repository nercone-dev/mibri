//! Sorting by the bits of keys.

use super::reduce::Reduce;
use super::scan::Scan;
use super::{Digits, Length, Long, Operation};
use crate::buffer::Buffer;
use crate::commands::{Commands, Dispatch};
use crate::error::{Error, Result};
use crate::ir::CompareOp;
use crate::kernel::{Element, Expr, Group, KernelType, Language, Local, Number, Subgroup, Variable, View};
use mibri_macros::kernel;

/// A type [`Sort`] can order.
pub trait SortKey: Number {
    /// The bits of a key.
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

/// Sorts keys, and values along with them if wanted. Equal keys stay in their
/// order. Floats are ordered as by `total_cmp`.
///
/// A radix sort with digits of four bits, or eight on processors: the digits of
/// each block are counted, the counts scanned, and then the elements scattered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sort {
    /// Whether the largest key comes first.
    pub descending: bool,
}

impl Sort {
    const DIGITS: u32 = 16;
    /// Elements each invocation takes.
    pub(super) const ITEMS: u32 = 4;
    pub(super) const BLOCK: u32 = Reduce::WORKGROUP * Self::ITEMS;

    /// The smallest key comes first.
    pub const fn ascending() -> Self {
        Self { descending: false }
    }

    /// The largest key comes first.
    pub const fn descending() -> Self {
        Self { descending: true }
    }

    /// Sorts `keys` in place.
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
        commands.check_device(&keys.device)?;
        values.map_or(Ok(()), |values| commands.check_device(&values.device))?;
        if length == 1 {
            return Ok(());
        }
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
    pub(super) fn count<K: SortKey>(
        #[constant] shift: u32,
        #[constant] descending: bool,
        keys: &[K],
        counts: &mut [u32],
    ) {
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
        // SAFETY: the loop ends with the keys, and a digit has so many bits.
        unsafe {
            Language::unchecked(|| {
                for at in first..keys.len().min(first + Long::BLOCK) {
                    totals[Sort::long_digit(keys[at], shift, bits, descending)] += 1;
                }
            });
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
        // Nobody may change the keys meanwhile, but if someone does, there are others
        // than were counted, and the places after the last ones are no longer there.
        let room = keys_out.len();
        let room = if has_values { room.min(values_out.len()) } else { room };
        // SAFETY: the loop ends with the keys, of which there are as many as values, a
        // digit has so many bits, and there is room for at least one.
        unsafe {
            Language::unchecked(|| {
                for at in first..keys.len().min(first + Long::BLOCK) {
                    let key = keys[at];
                    let digit = Sort::long_digit(key, shift, bits, descending);
                    let place = places[digit];
                    places[digit] = place + 1;
                    let to = place.min(room - 1);
                    keys_out[to] = key;
                    if has_values {
                        values_out[to] = values[at];
                    }
                }
            });
        }
    }
}
