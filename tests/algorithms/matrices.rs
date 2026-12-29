//! Products of matrices, against three loops.

use super::*;
use mibri::half::f16;
use mibri::ir::{Scalar, TileShape};
use mibri::kernel::Float;
use mibri::{Buffer, Device};

struct Matrix;

impl Matrix {
    fn check_shapes<T: Float, O: Float>(transposed: [bool; 2], read: fn(O) -> f32) {
        Devices::each(|device| {
            for [rows, inner, columns] in [
                [1, 1, 1],
                [3, 5, 7],
                [16, 16, 16],
                [8, 64, 16],
                [16, 131, 35],
                [19, 129, 16],
                [1, 137, 523],
                [521, 145, 1],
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

    fn check<T: Float, O: Float>(device: &Device, shape: MatMul, read: fn(O) -> f32) {
        // Small whole numbers: every float computes with them exactly.
        let list = |rows: u32, stride: u32, shift: u32| {
            Random::list((rows * stride) as usize, |n| ((n >> shift) % 5) as f32 - 2.0)
        };
        let [a_stride, b_stride, c_stride] = shape.strides;
        let a_lines = if shape.transposed[0] { shape.inner } else { shape.rows };
        let b_lines = if shape.transposed[1] { shape.columns } else { shape.inner };
        let (a, b, c) = (list(a_lines, a_stride, 3), list(b_lines, b_stride, 9), list(shape.rows, c_stride, 20));
        fn upload<T: Float>(device: &Device, list: &[f32]) -> Buffer<T> {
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
fn products_keep_their_sums_in_32_bits() {
    Devices::each(|device| {
        let a: Vec<f32> = (0..512).map(|i| if i < 256 { 300.0 } else { -300.0 }).collect();
        let (a, b) = (device.buffer_from(&a).unwrap(), device.buffer_from(&[1.0f32; 512]).unwrap());
        let c = device.buffer::<f16>(1).unwrap();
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
    Devices::each(|device| {
        let precise = |shape: &&TileShape| shape.a == Scalar::F16;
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
