use super::{Check, Scan};
use crate::device::{BackendKind, Buffer};
use crate::error::Result;
use crate::kernel;
use crate::kernel::{Array, Bits, Expr, Grid, Integer, KernelType, Number, Primitive};

/// The direction of a sort.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Order {
    /// From the least to the greatest.
    Ascending,
    /// From the greatest to the least.
    Descending,
}

/// A number that [`Sort`] orders by.
///
/// Integers order as they compare. Floats order as they compare too, with two
/// additions: `-0.0` is less than `0.0`, and every NaN is greater than all other
/// floats and equal to every other NaN.
pub trait Key: Number {
    /// The unsigned integer with as many bits.
    type Rank: Integer + Bits;

    /// An unsigned integer that compares as the keys order.
    fn rank(key: Expr<Self>) -> Expr<Self::Rank>;
}

macro_rules! key {
    (unsigned: $($type:ident)*) => {$(
        impl Key for $type {
            type Rank = $type;

            fn rank(key: Expr<Self>) -> Expr<Self> {
                key
            }
        }
    )*};
    (signed: $($type:ident $rank:ident)*) => {$(
        impl Key for $type {
            type Rank = $rank;

            fn rank(key: Expr<Self>) -> Expr<$rank> {
                key.bitcast::<$rank>() ^ (1 << ($rank::BITS - 1))
            }
        }
    )*};
    (float: $($type:ident $rank:ident)*) => {$(
        impl Key for $type {
            type Rank = $rank;

            fn rank(key: Expr<Self>) -> Expr<$rank> {
                let sign: $rank = 1 << ($rank::BITS - 1);
                let bits = key.to_bits();
                // Negative floats grow as their bits fall.
                let ordered = (bits & sign).eq(0).select(bits | sign, !bits);
                (bits & !sign).gt($type::INFINITY.to_bits()).select($rank::MAX, ordered)
            }
        }
    )*};
}

key!(unsigned: u8 u16 u32 u64);
key!(signed: i8 u8 i16 u16 i32 u32 i64 u64);
key!(float: f32 u32 f64 u64);

/// Sorts the elements of a buffer in place. Elements whose keys are equal keep
/// their order (the sort is stable). See [`Key`] for the order of floats.
///
/// The keys are sorted by one part of their bits after the other, from the lowest
/// (a radix sort). Each pass counts the values of the part in blocks of keys, sums
/// up the counts, and moves every key to its place in a second buffer of the same
/// size. Processors take bytes, and GPUs half of that in small blocks; the result
/// is the same.
///
/// ```
/// use mibri::algorithm::{Order, Sort};
///
/// let device = mibri::Device::new()?;
/// let keys = device.buffer_from(&[2.5f32, -1.0, f32::NAN, 0.0, -7.25])?;
/// let values = device.buffer_from(&[0u8, 1, 2, 3, 4])?;
/// Sort::sort_by_key(&keys, &values, Order::Ascending)?;
/// assert_eq!(values.read()?, [4, 1, 3, 0, 2]);
/// Sort::sort(&keys, Order::Descending)?;
/// assert_eq!(keys.read()?[1..], [2.5, 0.0, -1.0, -7.25]);
/// # Ok::<(), mibri::Error>(())
/// ```
#[derive(Debug)]
pub struct Sort;

impl Sort {
    /// The keys that an invocation reads at once: see [`Scan`].
    const GROUP: u32 = 16;

    /// The part of a key that a pass sorts by, whose value is below `DIGITS`.
    fn digit<K: Key, const DIGITS: usize>(key: Expr<K>, shift: Expr<K::Rank>, flip: Expr<K::Rank>) -> Expr<u32> {
        (((K::rank(key) ^ flip) >> shift) & K::Rank::from_f64(DIGITS as f64 - 1.0)).cast()
    }

    /// The place of a count: those of one digit lie together, block after block, so
    /// that their running sum says where the keys of each block go.
    fn slot(digit: impl Into<Expr<u32>>) -> Expr<u32> {
        digit.into() * Grid::size().x + Grid::id().x
    }

    /// Counts how often each digit occurs in each block.
    #[kernel]
    fn count<K: Key, const DIGITS: usize, const BLOCK: u32>(
        keys: &[K],
        counts: &mut [u32],
        shift: K::Rank,
        flip: K::Rank,
    ) {
        let found = Array::<u32, DIGITS>::filled(0);
        let first = Grid::id().x * BLOCK;
        let count = (keys.len() - first).min(BLOCK);
        for group in 0..count / Self::GROUP {
            #[unroll]
            for i in 0..Self::GROUP {
                let digit = Self::digit::<K, DIGITS>(keys[first + group * Self::GROUP + i], shift, flip);
                found[digit] = found[digit] + 1;
            }
        }
        for i in count / Self::GROUP * Self::GROUP..count {
            let digit = Self::digit::<K, DIGITS>(keys[first + i], shift, flip);
            found[digit] = found[digit] + 1;
        }
        for digit in 0..DIGITS as u32 {
            counts[Self::slot(digit)] = found[digit];
        }
    }

    /// Moves the keys of each block, and the value of each if there are any, to
    /// their places: behind the keys with lesser digits, those of blocks before
    /// with the same digit, and those of the own block that came before.
    #[kernel]
    fn scatter<K: Key, V: KernelType, const DIGITS: usize, const BLOCK: u32>(
        keys: &[K],
        values: &[V],
        starts: &[u32],
        target: &mut [K],
        target_values: &mut [V],
        shift: K::Rank,
        flip: K::Rank,
        #[constant] pairs: bool,
    ) {
        let places = Array::<u32, DIGITS>::filled(0);
        for digit in 0..DIGITS as u32 {
            places[digit] = starts[Self::slot(digit)];
        }
        let first = Grid::id().x * BLOCK;
        let count = (keys.len() - first).min(BLOCK);
        let place = |key: Expr<K>| {
            let digit = Self::digit::<K, DIGITS>(key, shift, flip);
            let place = places[digit];
            places[digit] = place + 1;
            place
        };
        for group in 0..count / Self::GROUP {
            let start = first + group * Self::GROUP;
            let read = Array::<K, { Self::GROUP as usize }>::filled(K::from_f64(0.0));
            #[unroll]
            for i in 0..Self::GROUP {
                read[i] = keys[start + i];
            }
            #[unroll]
            for i in 0..Self::GROUP {
                let place = place(read[i]);
                target[place] = read[i];
                if pairs {
                    target_values[place] = values[start + i];
                }
            }
        }
        for i in count / Self::GROUP * Self::GROUP..count {
            let place = place(keys[first + i]);
            target[place] = keys[first + i];
            if pairs {
                target_values[place] = values[first + i];
            }
        }
    }

    fn passes<K: Key, V: KernelType, const DIGITS: usize, const BLOCK: u32>(
        keys: &Buffer<K>,
        values: Option<&Buffer<V>>,
        order: Order,
    ) -> Result<()> {
        let device = keys.device();
        let blocks = keys.count()?.div_ceil(BLOCK);
        let counts = device.buffer::<u32>(blocks as usize * DIGITS)?;
        let starts = device.buffer::<u32>(blocks as usize * DIGITS)?;
        let pairs = values.is_some();
        let mut keys = [keys.clone(), device.buffer(keys.len())?];
        let mut values = match values {
            Some(values) => [values.clone(), device.buffer(values.len())?],
            None => [device.buffer(0)?, device.buffer(0)?],
        };
        let flip = K::Rank::from_bits(if order == Order::Descending { u64::MAX } else { 0 });
        let passes = K::Rank::SCALAR.bits() / DIGITS.ilog2();
        for pass in 0..passes {
            let shift = K::Rank::from_bits((pass * DIGITS.ilog2()) as u64);
            device.run(Self::count::<K, DIGITS, BLOCK>(&keys[0], &counts, shift, flip), blocks)?;
            Scan::exclusive(&counts, &starts)?;
            let ([from, to], [values_from, values_to]) = (&keys, &values);
            let scatter =
                Self::scatter::<K, V, DIGITS, BLOCK>(from, values_from, &starts, to, values_to, shift, flip, pairs);
            device.run(scatter, blocks)?;
            keys.swap(0, 1);
            values.swap(0, 1);
        }
        // After a number of passes that is odd, the second buffers hold the result.
        if passes % 2 == 1 {
            keys[1].copy_from(&keys[0])?;
            values[1].copy_from(&values[0])?;
        }
        Ok(())
    }

    fn run<K: Key, V: KernelType>(keys: &Buffer<K>, values: Option<&Buffer<V>>, order: Order) -> Result<()> {
        match keys.device().info().backend {
            BackendKind::CPU => Self::passes::<K, V, 256, 4096>(keys, values, order),
            _ => Self::passes::<K, V, 16, 64>(keys, values, order),
        }
    }

    /// Sorts keys.
    pub fn sort<K: Key>(keys: &Buffer<K>, order: Order) -> Result<()> {
        Self::run::<K, K>(keys, None, order)
    }

    /// Sorts keys, and moves the value of each key with it: `values` has an
    /// element for each key, and shares none with `keys`.
    pub fn sort_by_key<K: Key, V: KernelType>(keys: &Buffer<K>, values: &Buffer<V>, order: Order) -> Result<()> {
        Check::same("the keys and the values of a sort", keys.len(), values.len())?;
        Check::apart(values, keys)?;
        Self::run(keys, Some(values), order)
    }
}
