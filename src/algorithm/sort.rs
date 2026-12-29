//! Sorting by the bits of keys.

mod key;

use super::{Length, LongLoops, Operation, Reduce, Scan};
use crate::buffer::Buffer;
use crate::commands::{Commands, Dispatch};
use crate::error::{Error, Result};
use crate::ir::CompareOp;
use crate::kernel::{Element, Expr, Group, KernelType, Language, Local, Subgroup, Variable, View};
pub use key::SortKey;
use mibri_macros::kernel;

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
    /// Digits of four bits.
    const DIGITS: u32 = 16;
    /// Elements each invocation takes.
    const ITEMS: u32 = 4;
    const BLOCK: u32 = Reduce::WORKGROUP * Self::ITEMS;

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
        let is_long = LongLoops::suit(&device);
        // An even number of passes has to come out, so that the last one ends where the
        // keys came from.
        let bits = if is_long && K::BITS > 8 { 8 } else { 4 };
        let blocks = length.div_ceil(LongLoops::block_or(&device, Self::BLOCK));
        let groups = Dispatch::Groups([blocks, 1, 1]);
        let counts = Buffer::<u32>::scratch(&device, blocks << bits)?;
        let mut keys = [keys.clone(), Buffer::<K>::scratch(&device, length)?];
        let has_values = values.is_some();
        let mut values = match values {
            Some(values) => [values.clone(), Buffer::<V>::scratch(&device, length)?],
            None => {
                let nothing = Buffer::<V>::scratch(&device, 1)?;
                [nothing.clone(), nothing]
            }
        };
        for shift in (0..K::BITS).step_by(bits as usize) {
            let digit = Digit { shift, bits, descending: self.descending };
            let ([from, to], [values_from, values_to]) = (&keys, &values);
            let count =
                if is_long { Self::long_count(digit, from, &counts) } else { Self::count(digit, from, &counts) };
            commands.dispatch(count, groups.clone())?;
            Scan::exclusive(Operation::Sum).record(commands, &counts, &counts)?;
            let scatter = if is_long {
                Self::long_scatter(digit, has_values, from, &counts, values_from, to, values_to)
            } else {
                Self::scatter(digit, has_values, from, &counts, values_from, to, values_to)
            };
            commands.dispatch(scatter, groups.clone())?;
            keys.swap(0, 1);
            values.swap(0, 1);
        }
        Ok(())
    }
}

/// The part of the keys that a pass sorts by.
#[derive(Clone, Copy, Debug)]
struct Digit {
    shift: u32,
    /// Four or eight.
    bits: u32,
    descending: bool,
}

impl Digit {
    fn of<K: SortKey>(self, key: Expr<K>) -> Expr<u32> {
        let four_bits = |shift: u32| {
            let digit = K::digit(key, shift);
            if self.descending { digit ^ 15 } else { digit }
        };
        let low = four_bits(self.shift);
        if self.bits == 4 { low } else { low | four_bits(self.shift + 4) << 4 }
    }
}

/// The digits of an invocation's keys, and whether the keys exist.
type Digits = [(Expr<u32>, Expr<bool>); Sort::ITEMS as usize];

// Kernels for GPUs, with digits of four bits.
impl Sort {
    #[kernel(workgroup = Reduce::WORKGROUP)]
    fn count<K: SortKey>(#[constant] digit: Digit, keys: &[K], counts: &mut [u32]) {
        let local = Local::index();
        let first = Group::id().x * Sort::BLOCK + local * Sort::ITEMS;
        let words = Sort::DIGITS / 2;
        let totals = Group::shared::<u32>(Reduce::WORKGROUP.div_ceil(Subgroup::size()) * words);
        let digits = Sort::digits(keys, first, digit);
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
        #[constant] digit: Digit,
        #[constant] has_values: bool,
        keys: &[K],
        starts: &[u32],
        values: &[V],
        keys_out: &mut [K],
        values_out: &mut [V],
    ) {
        let first = Group::id().x * Sort::BLOCK + Local::index() * Sort::ITEMS;
        let digits = Sort::digits(keys, first, digit);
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

    fn digits<K: SortKey>(keys: View<K>, first: Expr<u32>, digit: Digit) -> Digits {
        [0, 1, 2, 3].map(|item| {
            let at = first + item;
            (digit.of(keys.at(at).get()), at.compare(CompareOp::Lt, keys.len()))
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
}

// Kernels for processors.
impl Sort {
    #[kernel(workgroup = 1)]
    fn long_count<K: SortKey>(#[constant] digit: Digit, keys: &[K], counts: &mut [u32]) {
        let digits = 1u32 << digit.bits;
        let totals = Group::shared::<u32>(digits);
        for value in 0..digits {
            totals[value] = 0;
        }
        let first = Group::id().x * LongLoops::BLOCK;
        // SAFETY: the loop ends with the keys, and a digit has so many bits.
        unsafe {
            Language::unchecked(|| {
                for at in first..keys.len().min(first + LongLoops::BLOCK) {
                    totals[digit.of(keys[at])] += 1;
                }
            });
        }
        for value in 0..digits {
            counts[value * Group::count().x + Group::id().x] = totals[value];
        }
    }

    #[kernel(workgroup = 1)]
    fn long_scatter<K: SortKey, V: Element>(
        #[constant] digit: Digit,
        #[constant] has_values: bool,
        keys: &[K],
        starts: &[u32],
        values: &[V],
        keys_out: &mut [K],
        values_out: &mut [V],
    ) {
        let digits = 1u32 << digit.bits;
        let places = Group::shared::<u32>(digits);
        for value in 0..digits {
            places[value] = starts[value * Group::count().x + Group::id().x];
        }
        let first = Group::id().x * LongLoops::BLOCK;
        // Nobody may change the keys meanwhile, but if someone does, there are others
        // than were counted, and the places after the last ones are no longer there.
        let room = keys_out.len();
        let room = if has_values { room.min(values_out.len()) } else { room };
        // SAFETY: the loop ends with the keys, of which there are as many as values, a
        // digit has so many bits, and there is room for at least one.
        unsafe {
            Language::unchecked(|| {
                for at in first..keys.len().min(first + LongLoops::BLOCK) {
                    let key = keys[at];
                    let value = digit.of(key);
                    let place = places[value];
                    places[value] = place + 1;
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
