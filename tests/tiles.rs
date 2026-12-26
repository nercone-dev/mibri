//! Matrix units compute the products they say they do.

mod common;

use common::Devices;
use mibri::Device;
use mibri::ir::{Scalar, TileShape};
use mibri::kernel::{Number, Tile};
use mibri::prelude::*;

/// How a product moves its tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Moves {
    /// Whether factors and sums are stored column after column.
    transposed: [bool; 3],
    /// Whether they go through shared memory.
    shared: bool,
}

/// `out = sum + a * b + a * b`, with lines `line` elements apart.
#[kernel(workgroup = lanes)]
fn product<A: Number, B: Number, C: Number>(
    a: &[A],
    b: &[B],
    sum: &[C],
    out: &mut [C],
    line: u32,
    #[constant] shape: TileShape,
    #[constant] moves: Moves,
    #[constant] size: u32,
    #[constant] lanes: u32,
) {
    let (left, right) = (Tile::<A>::a(shape), Tile::<B>::b(shape));
    let result = Tile::<C>::accumulator(shape);
    // SAFETY: the buffers have `size` elements, enough for every tile, and
    // the lines of `line` elements are aligned.
    unsafe {
        if host!(moves.shared) {
            let (x, y, z) = (Group::shared::<A>(size), Group::shared::<B>(size), Group::shared::<C>(size));
            for turn in 0..size.div_ceil(lanes) {
                let i = Local::index() + turn * lanes;
                if i < size {
                    x[i] = a[i];
                    y[i] = b[i];
                    z[i] = sum[i];
                }
            }
            Group::barrier();
            host!(Moves::load(left, x, line, moves.transposed[0]));
            host!(Moves::load(right, y, line, moves.transposed[1]));
            host!(Moves::load(result, z, line, moves.transposed[2]));
        } else {
            host!(Moves::load(left, a, line, moves.transposed[0]));
            host!(Moves::load(right, b, line, moves.transposed[1]));
            host!(Moves::load(result, sum, line, moves.transposed[2]));
        }
        result.add_product(left, right);
        result.add_product(left, right);
        if host!(moves.shared) {
            let z = Group::shared::<C>(size);
            host!(Moves::store(result, z, line, moves.transposed[2]));
            Group::barrier();
            let (lines, width) =
                host!(if moves.transposed[2] { (shape.columns, shape.rows) } else { (shape.rows, shape.columns) });
            for turn in 0..(lines * width).div_ceil(lanes) {
                let i = Local::index() + turn * lanes;
                if i < lines * width {
                    out[i / width * line + i % width] = z[i / width * line + i % width];
                }
            }
        } else {
            host!(Moves::store(result, out, line, moves.transposed[2]));
        }
    }
}

impl Moves {
    /// # Safety
    /// As for `Tile::load`.
    unsafe fn load<T: Number>(tile: Tile<T>, from: View<T>, line: Expr<u32>, transposed: bool) {
        // SAFETY: the caller vouches for it.
        unsafe { if transposed { tile.load_transposed(from, 0u32, line) } else { tile.load(from, 0u32, line) } }
    }

    /// # Safety
    /// As for `Tile::store`.
    unsafe fn store<T: Number>(tile: Tile<T>, to: View<T>, line: Expr<u32>, transposed: bool) {
        // SAFETY: the caller vouches for it.
        unsafe { if transposed { tile.store_transposed(to, 0u32, line) } else { tile.store(to, 0u32, line) } }
    }

    fn all() -> impl Iterator<Item = Moves> {
        (0..16).map(|bits| Moves { transposed: [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0], shared: bits & 8 != 0 })
    }

    /// Where an element is in memory.
    fn place(self, which: usize, line: usize, row: usize, column: usize) -> usize {
        if self.transposed[which] { column * line + row } else { row * line + column }
    }

    fn check<A: Number, B: Number, C: Number + std::fmt::Debug>(device: &Device, shape: TileShape) {
        const LINE: usize = 64;
        // Lines enough for the largest tile, however it lies.
        let lines = shape.rows.max(shape.inner).max(shape.columns);
        let size = LINE * lines.next_multiple_of(16) as usize;
        // The ends of the range of small integers, and small numbers of others.
        let element = |scalar: Scalar, i: usize| -> f64 {
            let mixed = ((i as u64 * 2_654_435_761) >> 7) as usize;
            match scalar {
                Scalar::I8 => [-128, 127, -1, 0, 1, 55, -99][mixed % 7] as f64,
                Scalar::U8 => [0, 255, 1, 128, 77][mixed % 5] as f64,
                Scalar::U32 => (mixed % 1000) as f64,
                _ => (mixed % 13) as f64 - 6.0,
            }
        };
        let a: Vec<f64> = (0..size).map(|i| element(shape.a, i)).collect();
        let b: Vec<f64> = (0..size).map(|i| element(shape.b, i + 7919)).collect();
        let sum: Vec<f64> = (0..size).map(|i| element(shape.accumulator, i + 104_729)).collect();
        fn upload<T: Number>(device: &Device, list: &[f64]) -> Buffer<T> {
            device.buffer_from(&list.iter().map(|v| T::from_f64(*v)).collect::<Vec<T>>()).unwrap()
        }
        let (x, y, z) = (upload::<A>(device, &a), upload::<B>(device, &b), upload::<C>(device, &sum));
        for moves in Moves::all() {
            // The sums are written over a pattern that has to stay around them.
            let mut expected: Vec<f64> = (0..size).map(|i| (i % 100) as f64).collect();
            let out = upload::<C>(device, &expected);
            for r in 0..shape.rows as usize {
                for c in 0..shape.columns as usize {
                    let factor = |k: usize| a[moves.place(0, LINE, r, k)] * b[moves.place(1, LINE, k, c)];
                    let place = moves.place(2, LINE, r, c);
                    expected[place] = sum[place] + 2.0 * (0..shape.inner as usize).map(factor).sum::<f64>();
                }
            }
            let call = product(&x, &y, &z, &out, LINE as u32, shape, moves, size as u32, device.info().subgroup_size);
            device.run(call, Dispatch::Groups([1; 3])).unwrap();
            let expected: Vec<C> = expected.into_iter().map(C::from_f64).collect();
            let found = out.read().unwrap();
            let wrong = (0..size).find(|i| found[*i] != expected[*i]);
            assert_eq!(wrong, None, "{shape:?}, {moves:?}: {:?}", wrong.map(|i| (found[i], expected[i])));
        }
    }
}

#[test]
fn products_of_every_shape() {
    Devices::each(|device| {
        for shape in &device.backend().target().tiles {
            eprintln!("{shape:?}");
            let check = match (shape.a, shape.b, shape.accumulator) {
                (Scalar::F16, Scalar::F16, Scalar::F16) => Moves::check::<f16, f16, f16>,
                (Scalar::F16, Scalar::F16, Scalar::F32) => Moves::check::<f16, f16, f32>,
                (Scalar::F32, Scalar::F32, Scalar::F32) => Moves::check::<f32, f32, f32>,
                (Scalar::I8, Scalar::I8, Scalar::I32) => Moves::check::<i8, i8, i32>,
                (Scalar::U8, Scalar::U8, Scalar::U32) => Moves::check::<u8, u8, u32>,
                (Scalar::U8, Scalar::U8, Scalar::I32) => Moves::check::<u8, u8, i32>,
                (Scalar::I8, Scalar::U8, Scalar::I32) => Moves::check::<i8, u8, i32>,
                (Scalar::U8, Scalar::I8, Scalar::I32) => Moves::check::<u8, i8, i32>,
                other => {
                    eprintln!("not tested: {other:?}");
                    continue;
                }
            };
            check(device, *shape);
        }
    });
}

#[kernel(workgroup = lanes)]
fn mixed<A: Number, B: Number, C: Number>(
    out: &mut [u32],
    #[constant] factors: TileShape,
    #[constant] sums: TileShape,
    #[constant] lanes: u32,
) {
    Tile::<C>::accumulator(sums).add_product(Tile::<A>::a(factors), Tile::<B>::b(factors));
    out[Local::index()] = 1;
}

/// Tiles of two products that the device has make none together.
#[test]
fn tiles_of_different_products_are_refused() {
    Devices::each(|device| {
        let tiles = &device.backend().target().tiles;
        let find = |a: Scalar, sum: Scalar| tiles.iter().find(|s| [s.a, s.b, s.accumulator] == [a, a, sum]).copied();
        let lanes = device.info().subgroup_size;
        let out = device.buffer::<u32>(lanes as usize).unwrap();
        if let (Some(halves), Some(bytes)) = (find(Scalar::F16, Scalar::F32), find(Scalar::I8, Scalar::I32)) {
            assert!(device.run(mixed::<f16, f16, i32>(&out, halves, bytes, lanes), lanes).is_err());
            assert!(device.run(mixed::<i8, i8, f32>(&out, bytes, halves, lanes), lanes).is_err());
            assert!(device.run(mixed::<i8, i8, i32>(&out, bytes, bytes, lanes), lanes).is_ok());
        }
        if let (Some(floats), Some(halves)) = (find(Scalar::F32, Scalar::F32), find(Scalar::F16, Scalar::F16)) {
            // No unit adds products of floats up in halves.
            assert!(device.run(mixed::<f32, f32, f16>(&out, floats, halves, lanes), lanes).is_err());
        }
    });
}
