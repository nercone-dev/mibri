//! The ready-made algorithms compute what their definitions say.

mod common;

use common::Devices;
use mibri::algorithm::{MatMul, Operation, Reduce, Scan, Sort};
use mibri::half::f16;
use mibri::{Buffer, Device};

/// Numbers that look random and are the same every time.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        // xorshift64
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn list<T>(count: usize, mut make: impl FnMut(u64) -> T) -> Vec<T> {
        let mut numbers = Self(0x9e37_79b9_7f4a_7c15);
        (0..count).map(|_| make(numbers.next())).collect()
    }
}

const LENGTHS: [usize; 10] = [1, 3, 31, 256, 1024, 1025, 32_768, 32_769, 40_000, 1_100_000];

const OPERATIONS: [Operation; 4] = [Operation::Sum, Operation::Product, Operation::Min, Operation::Max];

fn combine(operation: Operation, a: u32, b: u32) -> u32 {
    match operation {
        Operation::Sum => a.wrapping_add(b),
        Operation::Product => a.wrapping_mul(b),
        Operation::Min => a.min(b),
        Operation::Max => a.max(b),
        _ => unreachable!("not in the list"),
    }
}

#[test]
fn reductions() {
    Devices::each(|device| {
        for length in LENGTHS {
            // Odd, so that products do not become zero.
            let numbers = Numbers::list(length, |n| n as u32 | 1);
            let input = device.buffer_from(&numbers).unwrap();
            let output = device.buffer::<u32>(OPERATIONS.len()).unwrap();
            let mut commands = device.commands();
            for (i, operation) in OPERATIONS.into_iter().enumerate() {
                Reduce::new(operation).record(&mut commands, &input, &output.slice(i..)).unwrap();
            }
            commands.submit().unwrap();
            let expected = OPERATIONS.map(|op| numbers.iter().copied().reduce(|a, b| combine(op, a, b)).unwrap());
            assert_eq!(output.read().unwrap(), expected, "{length}");
        }
    });
}

#[test]
fn reductions_of_floats() {
    Devices::each(|device| {
        let numbers = Numbers::list(100_000, |n| (n % 2001) as f32 / 8.0 - 125.0);
        let input = device.buffer_from(&numbers).unwrap();
        let output = device.buffer::<f32>(3).unwrap();
        let mut commands = device.commands();
        for (i, operation) in [Operation::Sum, Operation::Min, Operation::Max].into_iter().enumerate() {
            Reduce::new(operation).record(&mut commands, &input, &output.slice(i..)).unwrap();
        }
        commands.submit().unwrap();
        // Multiples of 1/8 this small are added without rounding.
        let expected = [
            numbers.iter().sum::<f32>(),
            numbers.iter().copied().fold(f32::INFINITY, f32::min),
            numbers.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        ];
        assert_eq!(output.read().unwrap(), expected);
    });
}

#[test]
fn scans() {
    Devices::each(|device| {
        for length in LENGTHS {
            let numbers = Numbers::list(length, |n| n as u32 | 1);
            let input = device.buffer_from(&numbers).unwrap();
            for operation in OPERATIONS {
                let output = device.buffer::<u32>(length).unwrap();
                let in_place = device.buffer_from(&numbers).unwrap();
                let mut commands = device.commands();
                Scan::inclusive(operation).record(&mut commands, &input, &output).unwrap();
                Scan::exclusive(operation).record(&mut commands, &in_place, &in_place).unwrap();
                commands.submit().unwrap();
                let mut running = operation.identity::<u32>();
                let mut exclusive = Vec::new();
                let mut inclusive = Vec::new();
                for number in &numbers {
                    exclusive.push(running);
                    running = combine(operation, running, *number);
                    inclusive.push(running);
                }
                assert!(output.read().unwrap() == inclusive, "{operation:?} of {length}");
                assert!(in_place.read().unwrap() == exclusive, "exclusive {operation:?} of {length}");
            }
        }
    });
}

/// Small numbers count, too, after a large one.
#[test]
fn sums_of_floats_are_precise() {
    Devices::each(|device| {
        const LARGE: f32 = 16_777_216.0;
        let numbers: Vec<f32> = (0..200_000).map(|i| if i == 0 { LARGE } else { 1.0 }).collect();
        let input = device.buffer_from(&numbers).unwrap();
        let output = device.buffer::<f32>(numbers.len()).unwrap();
        let mut commands = device.commands();
        Scan::inclusive(Operation::Sum).record(&mut commands, &input, &output).unwrap();
        commands.submit().unwrap();
        for (i, found) in output.read().unwrap().into_iter().enumerate() {
            let expected = LARGE as f64 + i as f64;
            assert!((found as f64 - expected).abs() <= expected * 1e-5, "{i}: {found}, not {expected}");
        }
        let mut commands = device.commands();
        Reduce::new(Operation::Sum).record(&mut commands, &input, &output).unwrap();
        commands.submit().unwrap();
        let (found, expected) = (output.read().unwrap()[0], LARGE as f64 + 199_999.0);
        assert!((found as f64 - expected).abs() <= expected * 1e-5, "{found}, not {expected}");
    });
}

#[test]
fn sorted_keys() {
    Devices::each(|device| {
        for length in LENGTHS {
            let mut numbers = Numbers::list(length, |n| n as u32);
            let keys = device.buffer_from(&numbers).unwrap();
            let mut commands = device.commands();
            Sort::ascending().record(&mut commands, &keys).unwrap();
            commands.submit().unwrap();
            numbers.sort();
            assert!(keys.read().unwrap() == numbers, "{length}");
        }
        let mut signed = Numbers::list(5000, |n| n as i16);
        let mut wide = Numbers::list(5000, |n| n as i64);
        let mut floats = Numbers::list(5000, |n| f32::from_bits(n as u32));
        floats.extend([0.0, -0.0, f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
        let (a, b) = (device.buffer_from(&signed).unwrap(), device.buffer_from(&wide).unwrap());
        let c = device.buffer_from(&floats).unwrap();
        let mut commands = device.commands();
        Sort::ascending().record(&mut commands, &a).unwrap();
        Sort::descending().record(&mut commands, &b).unwrap();
        Sort::ascending().record(&mut commands, &c).unwrap();
        commands.submit().unwrap();
        signed.sort();
        wide.sort_by(|a, b| b.cmp(a));
        floats.sort_by(f32::total_cmp);
        assert!(a.read().unwrap() == signed);
        assert!(b.read().unwrap() == wide);
        let bits = |list: &[f32]| list.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert!(bits(&c.read().unwrap()) == bits(&floats));
    });
}

#[test]
fn sorted_pairs_keep_the_order_of_equal_keys() {
    Devices::each(|device| {
        for (length, sort) in [(10usize, Sort::ascending()), (70_000, Sort::ascending()), (70_000, Sort::descending())]
        {
            let numbers = Numbers::list(length, |n| (n % 100) as u8);
            let mut pairs: Vec<(u8, u64)> = numbers.iter().copied().zip(0..).collect();
            let keys = device.buffer_from(&numbers).unwrap();
            let values = device.buffer_from(&(0..length as u64).collect::<Vec<_>>()).unwrap();
            let mut commands = device.commands();
            sort.record_pairs(&mut commands, &keys, &values).unwrap();
            commands.submit().unwrap();
            pairs.sort_by(|a, b| if sort.descending { b.0.cmp(&a.0) } else { a.0.cmp(&b.0) });
            assert!(keys.read().unwrap().iter().eq(pairs.iter().map(|p| &p.0)));
            assert!(values.read().unwrap().iter().eq(pairs.iter().map(|p| &p.1)));
        }
    });
}

struct Matrix;

impl Matrix {
    fn check_shapes<T: mibri::kernel::Float, O: mibri::kernel::Float>(transposed: [bool; 2], read: fn(O) -> f32) {
        Devices::each(|device| {
            for [rows, inner, columns] in [
                [1, 1, 1],
                [3, 5, 7],
                [16, 16, 16],
                [32, 48, 64],
                [33, 17, 65],
                [100, 300, 90],
                [1, 200, 129],
                [130, 70, 1],
                [5, 257, 17],
                [1030, 20, 34],
                [2, 130, 300],
                [70, 64, 3],
                [97, 96, 113],
                [8, 700, 40],
                [1, 1100, 9],
                // Enough for several tiles in each subgroup.
                [1040, 35, 1050],
            ] {
                let shape = MatMul::new(rows, inner, columns).transposed(transposed[0], transposed[1]);
                let [a, b, c] = shape.strides;
                let strided = shape.strides(a + 3, b + 1, c + 5).accumulate();
                for shape in [shape, strided] {
                    Self::check::<T, O>(device, shape, read);
                }
            }
        });
    }

    fn product(shape: &MatMul, a: &[f32], b: &[f32], c: &[f32]) -> Vec<f32> {
        let mut out = c.to_vec();
        let [a_stride, b_stride, c_stride] = shape.strides.map(|s| s as usize);
        let place = |transposed: bool, row: usize, column: usize, stride: usize| {
            if transposed { column * stride + row } else { row * stride + column }
        };
        let left = |r, k| a[place(shape.transposed[0], r, k, a_stride)];
        let right = |k, c| b[place(shape.transposed[1], k, c, b_stride)];
        for r in 0..shape.rows as usize {
            for col in 0..shape.columns as usize {
                let sum: f32 = (0..shape.inner as usize).map(|k| left(r, k) * right(k, col)).sum();
                let place = &mut out[r * c_stride + col];
                *place = if shape.accumulate { *place + sum } else { sum };
            }
        }
        out
    }

    fn check<T: mibri::kernel::Float, O: mibri::kernel::Float>(device: &Device, shape: MatMul, read: fn(O) -> f32) {
        // Small whole numbers: every float computes with them exactly.
        let list = |rows: u32, stride: u32, shift: u32| {
            Numbers::list((rows * stride) as usize, |n| ((n >> shift) % 5) as f32 - 2.0)
        };
        let [a_stride, b_stride, c_stride] = shape.strides;
        let a_lines = if shape.transposed[0] { shape.inner } else { shape.rows };
        let b_lines = if shape.transposed[1] { shape.columns } else { shape.inner };
        let (a, b, c) = (list(a_lines, a_stride, 3), list(b_lines, b_stride, 9), list(shape.rows, c_stride, 20));
        fn upload<T: mibri::kernel::Float>(device: &Device, list: &[f32]) -> Buffer<T> {
            device.buffer_from(&list.iter().map(|v| T::from_f64(*v as f64)).collect::<Vec<T>>()).unwrap()
        }
        let (x, y, z) = (upload::<T>(device, &a), upload::<T>(device, &b), upload::<O>(device, &c));
        let mut commands = device.commands();
        shape.record(&mut commands, &x, &y, &z).unwrap();
        commands.submit().unwrap();
        let found: Vec<f32> = z.read().unwrap().into_iter().map(read).collect();
        let expected = Self::product(&shape, &a, &b, &c);
        for (i, (found, expected)) in found.iter().zip(&expected).enumerate() {
            let (row, column) = (i / c_stride as usize, i % c_stride as usize);
            assert_eq!(found, expected, "{shape:?}: row {row}, column {column}");
        }
    }
}

/// Tests of their own for each way the factors are stored, and each type, as
/// compiling takes most of the time and can be done at once.
macro_rules! matrix_products {
    ($($name:ident: $transposed:expr;)*) => {
        $(
            mod $name {
                use super::*;

                #[test]
                fn of_singles() {
                    Matrix::check_shapes::<f32, f32>($transposed, |value| value);
                }

                #[test]
                fn of_halves_as_singles() {
                    Matrix::check_shapes::<f16, f32>($transposed, |value| value);
                }

                #[test]
                fn of_halves() {
                    Matrix::check_shapes::<f16, f16>($transposed, f16::to_f32);
                }
            }
        )*
    };
}

matrix_products! {
    matrix_products: [false, false];
    matrix_products_with_a_transposed_left_factor: [true, false];
    matrix_products_with_a_transposed_right_factor: [false, true];
    matrix_products_with_both_factors_transposed: [true, true];
}

#[test]
fn mistakes_are_errors() {
    Devices::each(|device| {
        let small = device.buffer::<f32>(15).unwrap();
        let large = device.buffer::<f32>(16).unwrap();
        let other = device.buffer::<f32>(16).unwrap();
        let mut commands = device.commands();
        let square = MatMul::new(4, 4, 4);
        assert!(square.record(&mut commands, &small, &large, &other).is_err());
        assert!(square.record(&mut commands, &large, &large, &small).is_err());
        assert!(square.record(&mut commands, &large, &other, &large).is_err());
        assert!(square.strides(3, 4, 4).record(&mut commands, &large, &large, &other).is_err());
        // Two rows of eight are eight columns of two.
        let flat = MatMul::new(2, 8, 2);
        assert!(flat.transposed(true, false).strides(1, 2, 2).record(&mut commands, &large, &large, &other).is_err());
        assert!(flat.transposed(true, true).record(&mut commands, &large, &large, &other).is_ok());
        assert!(flat.transposed(true, true).record(&mut commands, &small, &large, &other).is_err());
        assert!(square.record(&mut commands, &large, &large, &other).is_ok());
        assert!(Scan::inclusive(Operation::Sum).record(&mut commands, &small, &large).is_err());
        assert!(Sort::ascending().record_pairs(&mut commands, &small, &large).is_err());
        let (first, second) = (large.slice(..8), large.slice(7..15));
        assert!(Scan::inclusive(Operation::Sum).record(&mut commands, &first, &second).is_err());
        assert!(Scan::inclusive(Operation::Sum).record(&mut commands, &first, &large.slice(8..)).is_ok());
        assert!(Scan::inclusive(Operation::Sum).record(&mut commands, &first, &first).is_ok());
        assert!(Sort::ascending().record_pairs(&mut commands, &first, &second).is_err());
    });
}

#[test]
fn products_keep_their_sums_in_32_bits() {
    Devices::each(|device| {
        let a: Vec<f32> = (0..512).map(|i| if i < 256 { 300.0 } else { -300.0 }).collect();
        let (a, b) = (device.buffer_from(&a).unwrap(), device.buffer_from(&[1.0f32; 512]).unwrap());
        let c = device.buffer::<mibri::half::f16>(1).unwrap();
        let mut commands = device.commands();
        MatMul::new(1, 512, 1).record(&mut commands, &a, &b, &c).unwrap();
        commands.submit().unwrap();
        assert_eq!(c.read().unwrap()[0].to_f32(), 0.0);
    });
}

/// Sums of halves are not held in halves: they would stop at 2048, and end at
/// 65504.
#[test]
fn long_products_of_halves_are_precise() {
    use mibri::half::f16;
    Devices::each(|device| {
        let precise = |shape: &&mibri::ir::TileShape| shape.a == mibri::ir::Scalar::F16;
        let tiles = &device.backend().target().tiles;
        if tiles.iter().any(|t| precise(&t)) && !tiles.iter().any(|t| precise(&t) && t.accumulator.size() == 4) {
            // This device's own units are all it has, as the documentation says.
            return;
        }
        for (inner, value, expected) in [(5000u32, 1.0f32, 5000.0f32), (4, 300.0, 360_000.0)] {
            let (rows, columns) = (64u32, 64u32);
            let a = device.buffer_from(&vec![f16::from_f32(value); (rows * inner) as usize]).unwrap();
            let b = device.buffer_from(&vec![f16::from_f32(value); (inner * columns) as usize]).unwrap();
            let c = device.buffer::<f32>((rows * columns) as usize).unwrap();
            let mut commands = device.commands();
            MatMul::new(rows, inner, columns).record(&mut commands, &a, &b, &c).unwrap();
            commands.submit().unwrap();
            assert!(c.read().unwrap().iter().all(|sum| *sum == expected), "{inner} {value}");
        }
    });
}

/// There is nothing to do for one element, but it still has to be of the device.
#[test]
fn single_keys_are_sorted() {
    Devices::each(|device| {
        let key = device.buffer_from(&[7u64]).unwrap();
        let mut commands = device.commands();
        Sort::ascending().record(&mut commands, &key).unwrap();
        assert!(commands.is_empty());
        let other = Device::open(device.info(), mibri::DeviceOptions::default()).unwrap();
        assert!(Sort::ascending().record(&mut other.commands(), &key).is_err());
        assert_eq!(key.read().unwrap(), [7]);
    });
}
