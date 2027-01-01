//! What the tests of the algorithms share: numbers to try them with, and work
//! whose results every device and engine has to give bit for bit.

use super::random::Random;
use mibri::algorithm::{Histogram, Key, Matrix, Order, Permute, Products, Reduce, Scan, Sort};
use mibri::{Device, Result};
use std::cmp::Ordering;

/// A type of number that the algorithms are tried with.
pub trait Sample: Key + PartialEq + PartialOrd + std::fmt::Debug {
    const FLOAT64: bool = false;

    /// Any pattern of bits.
    fn any(random: &mut Random) -> Self;

    /// One of a few values.
    fn few(random: &mut Random) -> Self;

    /// A number whose sums and products stay numbers, of very different sizes.
    fn moderate(random: &mut Random) -> Self;

    /// The same bits, or both NaN (which NaN an operation gives is not defined).
    fn same(self, other: Self) -> bool;

    /// As kernels add: integers wrap.
    fn plus(self, other: Self) -> Self;

    fn times(self, other: Self) -> Self;

    /// As kernels order: what [`Key`] says.
    fn order(&self, other: &Self) -> Ordering;

    /// `min` of kernels: a NaN loses, and of two equal numbers the first comes out.
    fn least(self, other: Self) -> Self {
        if other < self || self.is_nan() { other } else { self }
    }

    /// `max` of kernels.
    fn greatest(self, other: Self) -> Self {
        if other > self || self.is_nan() { other } else { self }
    }

    #[allow(clippy::eq_op)]
    fn is_nan(self) -> bool {
        self != self
    }
}

macro_rules! sample {
    (integer: $($type:ident)*) => {$(
        impl Sample for $type {
            fn any(random: &mut Random) -> Self {
                random.next() as $type
            }

            fn few(random: &mut Random) -> Self {
                (random.below(5) as $type).wrapping_sub(2)
            }

            fn moderate(random: &mut Random) -> Self {
                Self::any(random)
            }

            fn same(self, other: Self) -> bool {
                self == other
            }

            fn plus(self, other: Self) -> Self {
                self.wrapping_add(other)
            }

            fn times(self, other: Self) -> Self {
                self.wrapping_mul(other)
            }

            fn order(&self, other: &Self) -> Ordering {
                self.cmp(other)
            }
        }
    )*};
    (float: $($type:ident $double:literal)*) => {$(
        impl Sample for $type {
            const FLOAT64: bool = $double;

            fn any(random: &mut Random) -> Self {
                match random.chance(4) {
                    true => Self::few(random),
                    false => $type::from_bits(random.next() as _),
                }
            }

            fn few(random: &mut Random) -> Self {
                let special = [0.0, -0.0, 1.5, -1.5, $type::INFINITY, $type::NEG_INFINITY, $type::NAN, -$type::NAN,
                    $type::MIN_POSITIVE / 4.0, -$type::MIN_POSITIVE / 4.0];
                random.pick(&special)
            }

            fn moderate(random: &mut Random) -> Self {
                let digits = random.below(1 << 20) as $type - (1 << 19) as $type;
                digits * (2.0 as $type).powi(random.below(24) as i32 - 30)
            }

            fn same(self, other: Self) -> bool {
                self.to_bits() == other.to_bits() || (self.is_nan() && other.is_nan())
            }

            fn plus(self, other: Self) -> Self {
                self + other
            }

            fn times(self, other: Self) -> Self {
                self * other
            }

            fn order(&self, other: &Self) -> Ordering {
                match (self.is_nan(), other.is_nan()) {
                    (false, false) => self.total_cmp(other),
                    (this, other) => this.cmp(&other),
                }
            }
        }
    )*};
}

sample!(integer: u8 u16 u32 u64 i8 i16 i32 i64);
sample!(float: f32 false f64 true);

/// Every algorithm once for each type of number, on data that is the same on
/// every machine.
pub struct Work;

impl Work {
    /// A length that is no multiple of a chunk, and takes a second pass.
    const LENGTH: usize = 2600;

    /// The bits of some numbers; every NaN is the same one.
    fn bits<T: Sample>(values: &[T]) -> impl Iterator<Item = u64> {
        values.iter().map(|value| if value.is_nan() { u64::MAX } else { value.to_bits() })
    }

    fn numbers<T: Sample>(device: &Device, results: &mut Vec<u64>) -> Result<()> {
        let mut random = Random::new(T::SCALAR as u64);
        let values: Vec<T> = (0..Self::LENGTH).map(|_| T::moderate(&mut random)).collect();
        let source = device.buffer_from(&values)?;
        let target = device.buffer::<T>(Self::LENGTH)?;

        let reduced = [
            Reduce::sum(&source)?,
            Reduce::min(&source)?.unwrap_or(values[0]),
            Reduce::max(&source)?.unwrap_or(values[0]),
        ];
        results.extend(Self::bits(&reduced));
        results.extend(Self::bits(&[Reduce::sum(&Products(source.clone(), source.slice(7..)))?]));
        Scan::inclusive(&source, &target)?;
        results.extend(Self::bits(&target.read()?));
        Scan::exclusive(&source, &target)?;
        results.extend(Self::bits(&target.read()?));

        let (rows, inner, columns) = (20, 50, 30);
        let product = device.buffer::<T>(rows * columns)?;
        let (a, b) = (source.slice(..rows * inner), source.slice(100..100 + inner * columns));
        Matrix::product(&a, [rows as u32, inner as u32], &b, [inner as u32, columns as u32], &product)?;
        results.extend(Self::bits(&product.read()?));

        let keys: Vec<T> =
            (0..Self::LENGTH).map(|at| if at % 2 == 0 { T::any(&mut random) } else { T::few(&mut random) }).collect();
        let places: Vec<u32> = (0..Self::LENGTH as u32).collect();
        for order in [Order::Ascending, Order::Descending] {
            let (keys, places) = (device.buffer_from(&keys)?, device.buffer_from(&places)?);
            Sort::sort_by_key(&keys, &places, order)?;
            results.extend(places.read()?.into_iter().map(u64::from));
            Sort::sort(&keys.slice(3..), order)?;
            results.extend(Self::bits(&keys.read()?));
            Permute::gather(&source, &places, &target)?;
            Permute::scatter(&target, &places, &keys)?;
            results.extend(Self::bits(&keys.read()?));
        }
        target.fill(values[1])?;
        target.slice(5..).copy_from(&source.slice(..Self::LENGTH - 5))?;
        results.extend(Self::bits(&target.read()?));
        Ok(())
    }

    /// The results of all the work on a device, as bits. That with `f64` is left out
    /// for a device without them, and for what it is compared with.
    pub fn run(device: &Device, float64: bool) -> Result<Vec<u64>> {
        let mut results = Vec::new();
        Self::numbers::<u8>(device, &mut results)?;
        Self::numbers::<u16>(device, &mut results)?;
        Self::numbers::<u32>(device, &mut results)?;
        Self::numbers::<u64>(device, &mut results)?;
        Self::numbers::<i8>(device, &mut results)?;
        Self::numbers::<i16>(device, &mut results)?;
        Self::numbers::<i32>(device, &mut results)?;
        Self::numbers::<i64>(device, &mut results)?;
        Self::numbers::<f32>(device, &mut results)?;
        if float64 {
            Self::numbers::<f64>(device, &mut results)?;
        }

        let mut random = Random::new(99);
        let bytes: Vec<u8> = (0..Self::LENGTH).map(|_| random.next() as u8).collect();
        let bins = device.buffer::<u32>(200)?;
        Histogram::count(&device.buffer_from(&bytes)?, &bins)?;
        results.extend(bins.read()?.into_iter().map(u64::from));
        Ok(results)
    }
}
