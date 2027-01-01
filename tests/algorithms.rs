//! The algorithms, against what their documentation says, computed in plain Rust.

mod common;

use common::Devices;
use common::algorithms::{Sample, Work};
use common::random::Random;
use mibri::algorithm::{Fold, Histogram, Matrix, Order, Permute, Products, Reduce, Scan, Sequence, Sort};
use mibri::backend::idle::IdleBackend;
use mibri::compile::Format;
use mibri::ir::Target;
use mibri::kernel::{Expr, KernelType, View};
use mibri::{Buffer, Device, Error, Invocation, KernelType, Resource, Result};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

/// The lengths that algorithms with chunks of `chunk` elements are tried with.
fn lengths(chunk: u32) -> Vec<usize> {
    let chunk = chunk as usize;
    vec![0, 1, 2, 7, 8, 9, chunk - 1, chunk, chunk + 1, 3 * chunk + 5]
}

/// A buffer whose elements `3..3 + values.len()` are `values`, and that part of it.
/// The elements around the part are `guard`.
fn inside<T: KernelType>(device: &Device, values: &[T], guard: T) -> Result<(Buffer<T>, Buffer<T>)> {
    let mut all = vec![guard; values.len() + 8];
    all[3..3 + values.len()].copy_from_slice(values);
    let whole = device.buffer_from(&all)?;
    let part = whole.slice(3..3 + values.len());
    Ok((whole, part))
}

/// Checks that nothing but the part of `inside` was written.
fn guarded<T: Sample>(whole: &Buffer<T>, guard: T) -> Result<()> {
    let all = whole.read()?;
    let mut around = all[..3].iter().chain(&all[all.len() - 5..]);
    assert!(around.all(|value| value.same(guard)), "elements outside of a slice were written");
    Ok(())
}

fn same<T: Sample>(computed: &[T], expected: &[T], what: &str) {
    assert_eq!(computed.len(), expected.len(), "{what}");
    for (at, (computed, expected)) in computed.iter().zip(expected).enumerate() {
        assert!(computed.same(*expected), "{what}: element {at} is {computed:?}, not {expected:?}");
    }
}

/// What the documentation of `Reduce` says, step by step.
fn reduced<T: Sample>(values: &[T], fold: Fold) -> T {
    let combine = |a: T, b: T| match fold {
        Fold::Sum => a.plus(b),
        Fold::Min => a.least(b),
        Fold::Max => a.greatest(b),
    };
    let mut level = values.to_vec();
    while !level.is_empty() {
        let chunks = level.chunks(Reduce::CHUNK as usize).map(|chunk| {
            let mut lanes = [fold.identity::<T>(); Reduce::LANES];
            chunk
                .iter()
                .enumerate()
                .for_each(|(at, value)| lanes[at % Reduce::LANES] = combine(lanes[at % Reduce::LANES], *value));
            lanes.into_iter().reduce(combine).expect("there are lanes")
        });
        level = chunks.collect();
        if level.len() == 1 {
            return level[0];
        }
    }
    fold.identity()
}

/// What the documentation of `Scan` says, step by step.
fn scanned<T: Sample>(values: &[T], inclusive: bool) -> Vec<T> {
    let zero = T::from_f64(0.0);
    let chunks = values.chunks(Scan::CHUNK as usize);
    let sums: Vec<T> = chunks.clone().map(|chunk| chunk.iter().fold(zero, |sum, value| sum.plus(*value))).collect();
    let offsets = if sums.len() > 1 { scanned(&sums, false) } else { vec![zero] };
    let mut out = Vec::new();
    for (chunk, offset) in chunks.zip(offsets) {
        let mut sum = zero;
        for value in chunk {
            let before = sum;
            sum = sum.plus(*value);
            out.push(offset.plus(if inclusive { sum } else { before }));
        }
    }
    out
}

fn reductions<T: Sample>() -> Result<()> {
    let device = Devices::tested();
    if T::FLOAT64 && !device.info().float64 {
        return Ok(());
    }
    let mut random = Random::new(1);
    let mut sizes = lengths(Reduce::CHUNK);
    // Three passes.
    sizes.push((Reduce::CHUNK * Reduce::CHUNK) as usize + 9);
    for length in sizes {
        let values: Vec<T> = (0..length).map(|_| T::moderate(&mut random)).collect();
        let (_, buffer) = inside(&device, &values, T::moderate(&mut random))?;
        let sum = Reduce::sum(&buffer)?;
        assert!(sum.same(reduced(&values, Fold::Sum)), "the sum of {length} is {sum:?}");
        for (fold, result) in [(Fold::Min, Reduce::min(&buffer)?), (Fold::Max, Reduce::max(&buffer)?)] {
            let expected = (length > 0).then(|| reduced(&values, fold));
            assert!(result.is_some() == expected.is_some(), "{fold:?} of {length}");
            assert!(
                result.zip(expected).is_none_or(|(result, expected)| result.same(expected)),
                "{fold:?} of {length}: {result:?}"
            );
            // And what it means: no number is beyond it, and it is one of them.
            let beyond =
                |value: &T| if fold == Fold::Min { value < &result.unwrap() } else { value > &result.unwrap() };
            assert!(!values.iter().any(beyond), "{fold:?} of {length}: {result:?}");
            assert!(result.is_none_or(|result| values.contains(&result)), "{fold:?} of {length}: {result:?}");
        }
        assert!(Reduce::fold(&buffer, Fold::Max)?.same(reduced(&values, Fold::Max)));
    }
    Ok(())
}

#[test]
fn reductions_fold_in_the_order_that_is_documented() -> Result<()> {
    reductions::<u8>()?;
    reductions::<u16>()?;
    reductions::<u32>()?;
    reductions::<u64>()?;
    reductions::<i8>()?;
    reductions::<i16>()?;
    reductions::<i32>()?;
    reductions::<i64>()?;
    reductions::<f32>()?;
    reductions::<f64>()
}

#[test]
fn sums_of_integers_wrap_and_sums_of_floats_are_near_the_exact_sum() -> Result<()> {
    let device = Devices::tested();
    let mut random = Random::new(2);
    for length in [0usize, 5, 1500, 40_000] {
        let integers: Vec<u32> = (0..length).map(|_| random.next() as u32).collect();
        let sum = Reduce::sum(&device.buffer_from(&integers)?)?;
        assert_eq!(sum, integers.iter().fold(0u32, |sum, value| sum.wrapping_add(*value)));
        let bytes: Vec<i8> = (0..length).map(|_| random.next() as i8).collect();
        let sum = Reduce::sum(&device.buffer_from(&bytes)?)?;
        assert_eq!(sum, bytes.iter().fold(0i8, |sum, value| sum.wrapping_add(*value)));
        let floats: Vec<f32> = (0..length).map(|_| random.below(2001) as f32 / 16.0 - 60.0).collect();
        let sum = Reduce::sum(&device.buffer_from(&floats)?)? as f64;
        let exact: f64 = floats.iter().map(|value| *value as f64).sum();
        assert!((sum - exact).abs() <= exact.abs() * 1e-5 + 1e-3, "{sum} is far from {exact}");
    }
    Ok(())
}

#[test]
fn reductions_of_special_floats() -> Result<()> {
    let device = Devices::tested();
    let reduce = |values: &[f32]| -> Result<(f32, Option<f32>, Option<f32>)> {
        let buffer = device.buffer_from(values)?;
        Ok((Reduce::sum(&buffer)?, Reduce::min(&buffer)?, Reduce::max(&buffer)?))
    };
    let (sum, min, max) = reduce(&[])?;
    assert!(sum == 0.0 && min.is_none() && max.is_none());
    // NaNs are passed over by the least and the greatest, and make the sum one.
    let (sum, min, max) = reduce(&[f32::NAN, 2.0, -f32::NAN, -3.0, f32::NAN])?;
    assert!(sum.is_nan() && min == Some(-3.0) && max == Some(2.0), "{sum} {min:?} {max:?}");
    let (sum, min, max) = reduce(&[f32::NAN; 2000])?;
    assert!(sum.is_nan() && min.unwrap().is_nan() && max.unwrap().is_nan());
    let (sum, min, max) = reduce(&[f32::INFINITY, 1.0, f32::NEG_INFINITY])?;
    assert!(sum.is_nan() && min == Some(f32::NEG_INFINITY) && max == Some(f32::INFINITY));
    let (sum, min, max) = reduce(&[f32::INFINITY, 1.0, f32::MAX, f32::MAX])?;
    assert!(sum == f32::INFINITY && min == Some(1.0) && max == Some(f32::INFINITY));
    // Zeros keep their sign where every number has it.
    let (sum, min, max) = reduce(&[-0.0; 9])?;
    assert!(sum.to_bits() == (-0.0f32).to_bits() && min == Some(0.0) && max == Some(0.0));
    let (sum, ..) = reduce(&[-0.0, 0.0, -0.0])?;
    assert!(sum.to_bits() == 0.0f32.to_bits());
    // Of zeros of both signs, the first of the lane that is folded first.
    let (_, min, max) = reduce(&[0.0, -0.0, 5.0])?;
    assert!(min.unwrap().to_bits() == 0.0f32.to_bits());
    assert!(max == Some(5.0));
    let (_, min, _) = reduce(&[-0.0, 0.0, 5.0])?;
    assert!(min.unwrap().to_bits() == (-0.0f32).to_bits());
    Ok(())
}

/// 1 for each odd number of a buffer: a sequence that a program makes for itself.
struct Odd(Buffer<u32>);

impl Resource for Odd {
    type Read = View<u32>;
    type Write = View<u32>;

    fn pass(&self, invocation: Invocation, _: bool) -> Invocation {
        invocation.read(&self.0)
    }

    fn read() -> View<u32> {
        View::parameter()
    }

    fn write() -> View<u32> {
        View::parameter()
    }
}

impl Sequence for Odd {
    type Item = u32;

    fn device(&self) -> &Device {
        self.0.device()
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn get(source: &View<u32>, index: Expr<u32>) -> Expr<u32> {
        source.get(index) & 1
    }
}

#[test]
fn sequences_are_reduced_without_a_buffer_of_their_numbers() -> Result<()> {
    let device = Devices::tested();
    let mut random = Random::new(3);
    for length in lengths(Reduce::CHUNK) {
        let a: Vec<f32> = (0..length).map(|_| f32::moderate(&mut random)).collect();
        let b: Vec<f32> = (0..length + 3).map(|_| f32::moderate(&mut random)).collect();
        // As many products as the shorter buffer has elements.
        let products: Vec<f32> = a.iter().zip(&b).map(|(a, b)| a * b).collect();
        let dot = Reduce::sum(&Products(device.buffer_from(&a)?, device.buffer_from(&b)?))?;
        assert!(dot.same(reduced(&products, Fold::Sum)), "the dot product of {length}");
        let integers: Vec<u32> = (0..length).map(|_| random.next() as u32).collect();
        let odd = Reduce::sum(&Odd(device.buffer_from(&integers)?))?;
        assert_eq!(odd as usize, integers.iter().filter(|value| *value % 2 == 1).count());
        let bins = device.buffer::<u32>(2)?;
        Histogram::count(&Odd(device.buffer_from(&integers)?), &bins)?;
        assert_eq!(bins.read()?, [length as u32 - odd, odd]);
    }
    Ok(())
}

fn scans<T: Sample>() -> Result<()> {
    let device = Devices::tested();
    if T::FLOAT64 && !device.info().float64 {
        return Ok(());
    }
    let mut random = Random::new(4);
    let mut sizes = lengths(Scan::CHUNK);
    // Chunks of chunks of chunks.
    sizes.push(Scan::CHUNK.pow(3) as usize + 9);
    for length in sizes {
        let values: Vec<T> = (0..length).map(|_| T::moderate(&mut random)).collect();
        let guard = T::moderate(&mut random);
        let (_, source) = inside(&device, &values, guard)?;
        let (whole, target) = inside(&device, &values, guard)?;
        for inclusive in [true, false] {
            match inclusive {
                true => Scan::inclusive(&source, &target)?,
                false => Scan::exclusive(&source, &target)?,
            }
            same(&target.read()?, &scanned(&values, inclusive), &format!("a scan of {length}, inclusive: {inclusive}"));
            guarded(&whole, guard)?;
        }
    }
    Ok(())
}

#[test]
fn scans_sum_in_the_order_that_is_documented() -> Result<()> {
    scans::<u8>()?;
    scans::<u16>()?;
    scans::<u32>()?;
    scans::<u64>()?;
    scans::<i8>()?;
    scans::<i16>()?;
    scans::<i32>()?;
    scans::<i64>()?;
    scans::<f32>()?;
    scans::<f64>()
}

#[test]
fn scans_of_integers_are_running_sums_and_scans_of_floats_come_close() -> Result<()> {
    let device = Devices::tested();
    let mut random = Random::new(5);
    for length in [0usize, 1, 3000, 70_000] {
        let integers: Vec<u32> = (0..length).map(|_| random.next() as u32).collect();
        let target = device.buffer::<u32>(length)?;
        Scan::inclusive(&device.buffer_from(&integers)?, &target)?;
        let running = integers.iter().scan(0u32, |sum, value| {
            *sum = sum.wrapping_add(*value);
            Some(*sum)
        });
        let running: Vec<u32> = running.collect();
        assert_eq!(target.read()?, running);
        Scan::exclusive(&device.buffer_from(&integers)?, &target)?;
        let before: Vec<u32> = [0].into_iter().chain(running).take(length).collect();
        assert_eq!(target.read()?, before);

        // Numbers of very different sizes, none below zero.
        let floats: Vec<f32> = (0..length).map(|_| f32::moderate(&mut random).abs()).collect();
        let target = device.buffer::<f32>(length)?;
        for inclusive in [true, false] {
            match inclusive {
                true => Scan::inclusive(&device.buffer_from(&floats)?, &target)?,
                false => Scan::exclusive(&device.buffer_from(&floats)?, &target)?,
            }
            let sums = target.read()?;
            let falls = |pair: &[f32]| pair[1] < pair[0] - pair[0] * 1e-5;
            assert!(!sums.windows(2).any(falls), "a scan of {length} falls by more than a rounding error");
            let exact: f64 =
                floats.iter().take(length.saturating_sub(!inclusive as usize)).map(|value| *value as f64).sum();
            let last = sums.last().copied().unwrap_or(0.0) as f64;
            assert!((last - exact).abs() <= exact * 1e-3, "{last} is far from {exact}");
        }
    }
    Ok(())
}

/// A stable sort on the host, with the order that `Key` documents.
fn sorted<T: Sample>(keys: &[T], order: Order) -> Vec<(T, u32)> {
    let mut pairs: Vec<(T, u32)> = keys.iter().copied().zip(0..).collect();
    pairs.sort_by(|a, b| match order {
        Order::Ascending => a.0.order(&b.0),
        Order::Descending => b.0.order(&a.0),
    });
    pairs
}

fn sorts<T: Sample>() -> Result<()> {
    let device = Devices::tested();
    if T::FLOAT64 && !device.info().float64 {
        return Ok(());
    }
    let mut random = Random::new(6);
    let mut sizes = lengths(4096);
    sizes.extend([255, 257, 20_000]);
    for (round, length) in sizes.into_iter().enumerate() {
        // Every pattern of bits in one round, and few values with many equal keys
        // in the next.
        let key = |random: &mut Random| if round % 2 == 0 { T::any(random) } else { T::few(random) };
        let keys: Vec<T> = (0..length).map(|_| key(&mut random)).collect();
        let places: Vec<u32> = (0..length as u32).collect();
        for order in [Order::Ascending, Order::Descending] {
            let expected = sorted(&keys, order);
            let (expected_keys, expected_places): (Vec<T>, Vec<u32>) = expected.into_iter().unzip();
            let guard = key(&mut random);
            let (whole, buffer) = inside(&device, &keys, guard)?;
            Sort::sort(&buffer, order)?;
            same(&buffer.read()?, &expected_keys, &format!("{length} keys, {order:?}"));
            guarded(&whole, guard)?;

            // The values show where each key came from: equal keys keep their order.
            let (whole, buffer) = inside(&device, &keys, guard)?;
            let (whole_values, values) = inside(&device, &places, u32::MAX)?;
            Sort::sort_by_key(&buffer, &values, order)?;
            same(&buffer.read()?, &expected_keys, &format!("{length} keys with values, {order:?}"));
            assert_eq!(values.read()?, expected_places, "the values of {length} keys, {order:?}");
            guarded(&whole, guard)?;
            guarded(&whole_values, u32::MAX)?;
        }
    }
    Ok(())
}

#[test]
fn sorts_are_stable_and_in_the_order_of_the_keys() -> Result<()> {
    sorts::<u8>()?;
    sorts::<u16>()?;
    sorts::<u32>()?;
    sorts::<u64>()?;
    sorts::<i8>()?;
    sorts::<i16>()?;
    sorts::<i32>()?;
    sorts::<i64>()?;
    sorts::<f32>()?;
    sorts::<f64>()
}

#[test]
fn special_floats_have_their_place_in_a_sort() -> Result<()> {
    let device = Devices::tested();
    let negative_nan = f32::from_bits(0xffc0_0001);
    let keys = [
        f32::NAN,
        1.0,
        -0.0,
        f32::INFINITY,
        negative_nan,
        0.0,
        f32::NEG_INFINITY,
        -1.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE / 2.0,
    ];
    let buffer = device.buffer_from(&keys)?;
    let values = device.buffer_from(&[0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9])?;
    Sort::sort_by_key(&buffer, &values, Order::Ascending)?;
    // Negative zero before zero, and the NaNs last in the order they had, whatever their sign.
    assert_eq!(values.read()?, [6, 7, 9, 2, 5, 8, 1, 3, 0, 4]);
    let bits = |keys: &[f32]| keys.iter().map(|key| key.to_bits()).collect::<Vec<_>>();
    let expected = [
        f32::NEG_INFINITY,
        -1.0,
        -f32::MIN_POSITIVE / 2.0,
        -0.0,
        0.0,
        f32::MIN_POSITIVE,
        1.0,
        f32::INFINITY,
        f32::NAN,
        negative_nan,
    ];
    assert_eq!(bits(&buffer.read()?), bits(&expected));
    Sort::sort_by_key(&buffer, &values, Order::Descending)?;
    assert_eq!(values.read()?, [0, 4, 3, 1, 8, 5, 2, 9, 7, 6]);
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Debug, KernelType)]
#[repr(C)]
struct Record {
    weight: i64,
    name: u32,
    kind: u16,
    tag: u16,
}

#[test]
fn structures_are_moved_whole() -> Result<()> {
    let device = Devices::tested();
    let mut random = Random::new(7);
    let record = |random: &mut Random| Record {
        weight: random.next() as i64,
        name: random.next() as u32,
        kind: random.next() as u16,
        tag: random.next() as u16,
    };
    let records: Vec<Record> = (0..5000).map(|_| record(&mut random)).collect();
    let keys: Vec<u16> = records.iter().map(|record| record.kind % 50).collect();

    let values = device.buffer_from(&records)?;
    Sort::sort_by_key(&device.buffer_from(&keys)?, &values, Order::Ascending)?;
    let mut expected = records.clone();
    expected.sort_by_key(|record| record.kind % 50);
    assert_eq!(values.read()?, expected);

    let filled = device.buffer::<Record>(100)?;
    filled.slice(10..90).fill(records[0])?;
    let zero = Record { weight: 0, name: 0, kind: 0, tag: 0 };
    let expected: Vec<Record> = (0..100).map(|at| if (10..90).contains(&at) { records[0] } else { zero }).collect();
    assert_eq!(filled.read()?, expected);

    let copy = device.buffer::<Record>(5000)?;
    copy.copy_from(&device.buffer_from(&records)?)?;
    assert_eq!(copy.read()?, records);

    let indices: Vec<u32> = (0..5000).map(|_| random.below(5100) as u32).collect();
    let gathered = device.buffer::<Record>(5000)?;
    Permute::gather(&copy, &device.buffer_from(&indices)?, &gathered)?;
    let expected: Vec<Record> =
        indices.iter().map(|index| records.get(*index as usize).copied().unwrap_or(zero)).collect();
    assert_eq!(gathered.read()?, expected);
    Ok(())
}

#[test]
fn buffers_are_filled_and_copied() -> Result<()> {
    let device = Devices::tested();
    let mut random = Random::new(8);
    for length in [0usize, 1, 2, 1000, 70_001] {
        let values: Vec<u64> = (0..length).map(|_| random.next()).collect();
        let (whole, part) = inside(&device, &values, 7u64)?;
        let (other, target) = inside(&device, &vec![1u64; length], 9u64)?;
        target.copy_from(&part)?;
        assert_eq!(target.read()?, values);
        guarded(&other, 9)?;
        part.fill(u64::MAX - 1)?;
        assert_eq!(part.read()?, vec![u64::MAX - 1; length]);
        guarded(&whole, 7)?;
        // What was copied stays what it is.
        assert_eq!(target.read()?, values);
    }
    let floats = device.buffer::<f32>(4)?;
    floats.fill(f32::from_bits(0xffc0_1234))?;
    assert_eq!(floats.read()?.into_iter().map(f32::to_bits).collect::<Vec<_>>(), [0xffc0_1234; 4]);
    Ok(())
}

#[test]
fn elements_go_where_indices_say() -> Result<()> {
    let device = Devices::tested();
    let mut random = Random::new(9);
    for length in [0usize, 1, 6, 5000] {
        let source: Vec<i32> = (0..length).map(|_| random.next() as i32).collect();
        // A permutation: each index once.
        let mut indices: Vec<u32> = (0..length as u32).collect();
        for at in (1..length).rev() {
            indices.swap(at, random.below(at + 1));
        }
        let (source_buffer, indices_buffer) = (device.buffer_from(&source)?, device.buffer_from(&indices)?);
        let (whole, target) = inside(&device, &vec![0i32; length], 5)?;
        Permute::gather(&source_buffer, &indices_buffer, &target)?;
        let gathered = target.read()?;
        assert_eq!(gathered, indices.iter().map(|index| source[*index as usize]).collect::<Vec<_>>());
        guarded(&whole, 5)?;
        // Scattering what was gathered puts everything back.
        Permute::scatter(&device.buffer_from(&gathered)?, &indices_buffer, &target)?;
        assert_eq!(target.read()?, source);
        guarded(&whole, 5)?;
    }
    // Indices outside: zero is gathered, and nothing is scattered.
    let source = device.buffer_from(&[1u8, 2, 3])?;
    let indices = device.buffer_from(&[2u32, 3, u32::MAX, 0, 2])?;
    let target = device.buffer_from(&[9u8; 5])?;
    Permute::gather(&source, &indices, &target)?;
    assert_eq!(target.read()?, [3, 0, 0, 1, 3]);
    let target = device.buffer_from(&[9u8; 3])?;
    Permute::scatter(&device.buffer_from(&[4u8, 5, 6, 7, 4])?, &indices, &target)?;
    assert_eq!(target.read()?, [7, 9, 4]);
    Ok(())
}

#[test]
fn numbers_are_counted() -> Result<()> {
    let device = Devices::tested();
    let mut random = Random::new(10);
    for length in [0usize, 1, 100_000] {
        let bytes: Vec<u8> = (0..length).map(|_| (random.below(16) * random.below(17)) as u8).collect();
        let bins = device.buffer_from(&[1u32; 200])?;
        Histogram::count(&device.buffer_from(&bytes)?, &bins)?;
        // The counts are added to what the bins hold; bytes from 200 on have no bin.
        let expected: Vec<u32> =
            (0..200).map(|bin| 1 + bytes.iter().filter(|byte| **byte == bin).count() as u32).collect();
        assert_eq!(bins.read()?, expected);
    }
    let bins = device.buffer::<u32>(4)?;
    Histogram::count(
        &device.buffer_from(&[-1i64, 0, 3, 3, 4, i64::MIN, 1 << 32, (1 << 32) + 3, u32::MAX as i64])?,
        &bins,
    )?;
    assert_eq!(bins.read()?, [1, 0, 0, 2]);
    Histogram::count(&device.buffer_from(&[-1i8, 1, -128, 127, 2])?, &bins)?;
    assert_eq!(bins.read()?, [1, 1, 1, 2]);
    Histogram::count(&device.buffer_from(&[u64::MAX, 1 << 63, 2])?, &bins)?;
    assert_eq!(bins.read()?, [1, 1, 2, 2]);
    Ok(())
}

/// The product as the documentation says: each element from zero, product after
/// product.
fn multiplied<T: Sample>(a: &[T], b: &[T], [rows, inner, columns]: [usize; 3]) -> Vec<T> {
    let element = |row: usize, column: usize| {
        (0..inner).fold(T::from_f64(0.0), |sum, k| sum.plus(a[row * inner + k].times(b[k * columns + column])))
    };
    (0..rows * columns).map(|at| element(at / columns, at % columns)).collect()
}

fn products<T: Sample>() -> Result<()> {
    let device = Devices::tested();
    if T::FLOAT64 && !device.info().float64 {
        return Ok(());
    }
    let mut random = Random::new(11);
    // The last one is more than a processor takes in one pass.
    let wide = (1 << 19) / size_of::<T>() / 100;
    for [rows, inner, columns] in
        [[0, 0, 0], [1, 1, 1], [3, 0, 2], [0, 4, 2], [2, 4, 0], [5, 7, 3], [17, 33, 9], [3, 250, wide]]
    {
        let a: Vec<T> = (0..rows * inner).map(|_| T::moderate(&mut random)).collect();
        let b: Vec<T> = (0..inner * columns).map(|_| T::moderate(&mut random)).collect();
        let guard = T::moderate(&mut random);
        let (_, a_buffer) = inside(&device, &a, guard)?;
        let (_, b_buffer) = inside(&device, &b, guard)?;
        // The product takes the place of what the target held.
        let (whole, c_buffer) = inside(&device, &vec![guard; rows * columns], guard)?;
        Matrix::product(&a_buffer, [rows as u32, inner as u32], &b_buffer, [inner as u32, columns as u32], &c_buffer)?;
        same(
            &c_buffer.read()?,
            &multiplied(&a, &b, [rows, inner, columns]),
            &format!("{rows} by {inner} by {columns}"),
        );
        guarded(&whole, guard)?;
    }
    Ok(())
}

#[test]
fn matrices_are_multiplied_in_the_order_that_is_documented() -> Result<()> {
    products::<f32>()?;
    products::<f64>()?;
    products::<i32>()?;
    products::<u8>()?;
    products::<u64>()
}

fn refused<T: std::fmt::Debug>(result: Result<T>, what: &str) {
    assert!(matches!(result, Err(Error::Invalid(_))), "{what}: {result:?}");
}

#[test]
fn arguments_that_do_not_fit_are_refused() -> Result<()> {
    let device = Devices::tested();
    let other = Devices::reference();
    let buffer = device.buffer_from(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let (front, back, middle) = (buffer.slice(..3), buffer.slice(3..), buffer.slice(2..5));
    let foreign = other.buffer::<f32>(3)?;
    let indices = device.buffer_from(&[0u32, 1, 2])?;

    refused(front.copy_from(&buffer), "a copy of another length");
    refused(front.copy_from(&middle), "a copy to elements of the source");
    refused(front.copy_from(&front), "a copy to itself");
    refused(front.copy_from(&foreign), "a copy from another device");
    front.copy_from(&back)?;

    refused(Scan::inclusive(&front, &buffer), "a scan into another length");
    refused(Scan::exclusive(&front, &middle), "a scan into elements of the source");
    refused(Scan::inclusive(&front, &front), "a scan into itself");
    refused(Scan::inclusive(&front, &foreign), "a scan into another device");

    refused(Sort::sort_by_key(&front, &buffer, Order::Ascending), "values of another length");
    refused(Sort::sort_by_key(&front, &middle, Order::Ascending), "values that share elements with the keys");
    refused(Sort::sort_by_key(&front, &foreign, Order::Ascending), "values of another device");

    refused(Permute::gather(&front, &indices, &buffer), "a gather into another length");
    refused(Permute::gather(&front, &indices, &middle), "a gather into elements of the source");
    refused(Permute::scatter(&buffer, &indices, &foreign), "a scatter from another length");
    refused(Permute::scatter(&front, &indices, &middle), "a scatter into elements of the source");
    refused(Permute::gather(&front, &indices, &foreign), "a gather into another device");
    refused(Permute::gather(&device.buffer::<u32>(3)?, &indices, &indices), "a gather into the indices");

    refused(Reduce::sum(&Products(front.clone(), foreign.clone())), "products across devices");
    refused(Histogram::count(&indices, &other.buffer::<u32>(4)?), "bins of another device");

    let c = device.buffer::<f32>(4)?;
    refused(Matrix::product(&buffer, [2, 3], &buffer, [2, 3], &c), "factors whose sizes do not meet");
    refused(Matrix::product(&buffer, [3, 3], &buffer, [3, 2], &c), "a factor of another size than its buffer");
    refused(Matrix::product(&buffer, [2, 3], &buffer, [3, 3], &c), "a second factor of another size than its buffer");
    refused(Matrix::product(&buffer, [2, 3], &buffer, [3, 2], &device.buffer::<f32>(5)?), "a product of another size");
    refused(
        Matrix::product(&buffer, [2, 3], &buffer, [3, 2], &buffer.slice(1..5)),
        "a product in the place of a factor",
    );
    refused(Matrix::product(&buffer, [1 << 31, 1 << 31], &buffer, [1 << 31, 2], &c), "sizes beyond what is counted");
    refused(
        Matrix::product(&buffer, [2, 3], &foreign, [3, 1], &device.buffer::<f32>(2)?),
        "a factor of another device",
    );
    Matrix::product(&buffer, [2, 3], &buffer, [3, 2], &c)?;
    Ok(())
}

/// Products in any order are the exact ones where every sum is, and near them
/// elsewhere.
#[test]
fn products_in_any_order_are_near_the_exact_ones() -> Result<()> {
    let device = Devices::tested();
    let mut random = Random::new(12);
    let sizes = [
        [0, 0, 0],
        [1, 1, 1],
        [3, 0, 2],
        [0, 4, 2],
        [2, 4, 0],
        [5, 7, 3],
        [6, 256, 16],
        [7, 257, 17],
        [13, 600, 33],
        [100, 3, 130],
    ];
    for [rows, inner, columns] in sizes {
        for whole in [true, false] {
            let mut factor = |count: usize| -> Vec<f32> {
                let number = |random: &mut Random| random.below(2001) as f32 - 1000.0;
                (0..count)
                    .map(|_| if whole { number(&mut random) / 125.0 } else { number(&mut random) * 0.0123 })
                    .collect()
            };
            let (a, b) = (factor(rows * inner), factor(inner * columns));
            let ((_, a_buffer), (_, b_buffer)) = (inside(&device, &a, 7.0)?, inside(&device, &b, 7.0)?);
            let (around, c_buffer) = inside(&device, &vec![5.0; rows * columns], 7.0)?;
            let (a_size, b_size) = ([rows as u32, inner as u32], [inner as u32, columns as u32]);
            Matrix::product_in_any_order(&a_buffer, a_size, &b_buffer, b_size, &c_buffer)?;
            // The sum of the sizes of all products bounds how far rounding goes.
            let sizes = multiplied(&absolute(&a), &absolute(&b), [rows, inner, columns]);
            for ((got, exact), size) in
                c_buffer.read()?.into_iter().zip(multiplied(&a, &b, [rows, inner, columns])).zip(sizes)
            {
                let bound = size * (inner as f32 + 2.0) * f32::EPSILON;
                assert!((got - exact).abs() <= bound, "{rows} by {inner} by {columns}: {got}, not {exact}");
            }
            guarded(&around, 7.0)?;
        }
    }
    let (a, c) = (device.buffer::<f32>(6)?, device.buffer::<f32>(4)?);
    refused(Matrix::product_in_any_order(&a, [2, 3], &a, [2, 3], &c), "factors whose sizes do not meet");
    refused(Matrix::product_in_any_order(&a, [2, 3], &a, [3, 2], &a.slice(..4)), "a product in the place of a factor");
    refused(
        Matrix::product_in_any_order(&a, [2, 3], &Devices::reference().buffer(6)?, [3, 2], &c),
        "matrices of two devices",
    );
    Ok(())
}

fn absolute(numbers: &[f32]) -> Vec<f32> {
    numbers.iter().map(|number| number.abs()).collect()
}

#[test]
fn every_device_gives_the_same_bits() -> Result<()> {
    let device = Devices::tested();
    let float64 = device.info().float64;
    let (tested, reference) = (Work::run(&device, float64)?, Work::run(&Devices::reference(), float64)?);
    assert_eq!(tested.len(), reference.len());
    let differing: Vec<usize> = (0..tested.len()).filter(|at| tested[*at] != reference[*at]).collect();
    assert!(differing.is_empty(), "the results {differing:?} differ from the reference");
    Ok(())
}

/// Rows may be longer than what fits into the caches of a processor.
#[test]
fn products_may_be_wide() -> Result<()> {
    let device = Devices::tested();
    let columns = 140_000u32;
    let (a, b) = (device.buffer_from(&[2.0f32, 3.0])?, device.buffer::<f32>(2 * columns as usize)?);
    b.fill(1.0)?;
    let c = device.buffer::<f32>(columns as usize)?;
    Matrix::product(&a, [1, 2], &b, [2, columns], &c)?;
    assert!(c.read()?.iter().all(|value| *value == 5.0));
    Ok(())
}

/// The kernels that some work asks a device for, by what they are found by.
fn asked(work: impl FnOnce(&Device) -> Result<()>) -> Result<BTreeSet<String>> {
    let (cpu, kernels) = (Device::cpu()?, Arc::new(Mutex::new(Vec::new())));
    let idle = IdleBackend::new(cpu.info().clone(), Target::processor(), kernels.clone());
    work(&Device::from_backend(Box::new(idle)))?;
    let kernels = kernels.lock().unwrap();
    Ok(kernels.iter().map(|kernel| Format::Rust.fingerprint(kernel).to_string()).collect())
}

/// A build script calls each algorithm once, with whatever sizes: the kernels are
/// those of every size.
#[test]
fn the_kernels_of_an_algorithm_do_not_depend_on_sizes() -> Result<()> {
    let work = |device: &Device, length: usize| -> Result<()> {
        let (x, y) = (device.buffer::<f32>(length)?, device.buffer::<f32>(length)?);
        let (indices, bins) = (device.buffer::<u32>(length)?, device.buffer::<u32>(4)?);
        Reduce::sum(&x)?;
        Reduce::max(&x)?;
        Scan::inclusive(&x, &y)?;
        Scan::exclusive(&indices, &device.buffer::<u32>(length)?)?;
        Sort::sort_by_key(&x, &indices, Order::Descending)?;
        Permute::gather(&x, &indices, &y)?;
        Permute::scatter(&x, &indices, &y)?;
        Histogram::count(&indices, &bins)?;
        let side = length.isqrt() as u32;
        let square = |buffer: &Buffer<f32>| buffer.slice(..(side * side) as usize);
        Matrix::product(&square(&x), [side; 2], &square(&x), [side; 2], &square(&y))
    };
    let kernels = asked(|device| work(device, 1))?;
    assert!(!kernels.is_empty());
    for length in [2, 31, 33, 500, 70_000] {
        assert_eq!(asked(|device| work(device, length))?, kernels, "{length}");
    }
    Ok(())
}
