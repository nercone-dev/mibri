//! Matrix units compute the products they say they do.

mod common;

use common::Devices;
use mibri::compile::spirv::SPIRVOptions;
use mibri::ir::{Scalar, TileShape};
use mibri::kernel::{Number, Tile};
use mibri::precompile::{Format, Profile};
use mibri::prelude::*;
use mibri::{BackendKind, Device, Error};
use std::collections::HashMap;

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

#[kernel(workgroup = lanes)]
fn moved(from: &[f32], to: &mut [f32], #[constant] shape: TileShape, #[constant] lanes: u32) {
    let tile = Tile::<f32>::a(shape);
    // SAFETY: both buffers hold the tile, line after line.
    unsafe {
        tile.load(from, 0u32, shape.inner);
        tile.store(to, 0u32, shape.inner);
    }
}

/// All lanes move a tile together, also where nothing is multiplied.
#[test]
fn tiles_move_in_whole_workgroups_only() {
    Devices::each(|device| {
        let lanes = device.info().subgroup_size;
        let tiles = &device.backend().target().tiles;
        for shape in tiles.iter().filter(|shape| shape.a == Scalar::F32).copied() {
            let numbers: Vec<f32> = (0..shape.rows * shape.inner).map(|i| i as f32).collect();
            let (from, to) = (device.buffer_from(&numbers).unwrap(), device.buffer(numbers.len()).unwrap());
            for size in [1, lanes - 1, lanes + 1] {
                let error = device.run(moved(&from, &to, shape, lanes), size).unwrap_err();
                assert!(matches!(error, Error::Invalid(_)), "{size} of {lanes}: {error}");
            }
            device.run(moved(&from, &to, shape, lanes), lanes).unwrap();
            assert_eq!(to.read().unwrap(), numbers, "{shape:?}");
        }
    });
}

#[kernel(workgroup = lanes)]
fn raised(sums: &[f32], out: &mut [f32], #[constant] shape: TileShape, #[constant] lanes: u32) {
    let size = shape.rows * shape.columns;
    let shared = Group::shared::<f32>(size);
    let (before, after) = (Tile::<f32>::accumulator(shape), Tile::<f32>::accumulator(shape));
    // SAFETY: the buffers and the shared array hold the tile, line after line.
    unsafe {
        before.load(sums, 0u32, shape.columns);
        before.store(shared, 0u32, shape.columns);
        Group::barrier();
        for turn in 0..size.div_ceil(lanes) {
            let i = Local::index() + turn * lanes;
            if i < size {
                shared[i].atomic_add(0.5);
            }
        }
        Group::barrier();
        after.load(shared, 0u32, shape.columns);
        after.store(out, 0u32, shape.columns);
    }
}

/// Lanes can change single elements of a tile in shared memory.
#[test]
fn tiles_and_atomic_operations_share_memory() {
    Devices::each(|device| {
        let lanes = device.info().subgroup_size;
        for shape in device.backend().target().tiles.iter().filter(|shape| shape.accumulator == Scalar::F32) {
            let sums: Vec<f32> = (0..shape.rows * shape.columns).map(|i| i as f32).collect();
            let (from, out) = (device.buffer_from(&sums).unwrap(), device.buffer(sums.len()).unwrap());
            device.run(raised(&from, &out, *shape, lanes), lanes).unwrap();
            let expected: Vec<f32> = sums.iter().map(|sum| sum + 0.5).collect();
            assert_eq!(out.read().unwrap(), expected, "{shape:?}");
        }
    });
}

/// SPIR-V: what `OpAccessChain` gives points to the type that the variable has there. Shared arrays
/// of floats hold bits where the device cannot add to floats atomically.
#[test]
fn pointers_to_shared_tiles_have_the_type_of_the_array() {
    const TYPE_ARRAY: u32 = 28;
    const TYPE_POINTER: u32 = 32;
    const VARIABLE: u32 = 59;
    const ACCESS_CHAIN: u32 = 65;
    const WORKGROUP: u32 = 4;

    let device = &Devices::all()[0];
    let buffer = device.buffer::<f32>(64).unwrap();
    for shared_float_atomics in [false, true] {
        let mut target = Profile::metal(false).target;
        (target.backend, target.shared_float_atomics) = (BackendKind::Vulkan, shared_float_atomics);
        let shape = *target.tiles.iter().find(|shape| shape.accumulator == Scalar::F32).unwrap();
        let options = SPIRVOptions {
            push_constants: 128,
            lanes: target.subgroup_size,
            float16: true,
            fma: [false; 3],
            special_values: [false; 3],
            rounding: [false; 3],
            subnormals: [false; 3],
            independent_floats: false,
            maximal_reconvergence: false,
            minor_version: 6,
            dot_products: false,
            shared_float_atomics,
        };
        let kernel = raised(&buffer, &buffer, shape, target.subgroup_size).build(&target).unwrap();
        let module = Format::SPIRV(options).write(&kernel).unwrap();
        let words: Vec<u32> = module.as_chunks::<4>().0.iter().map(|word| u32::from_ne_bytes(*word)).collect();

        // The elements of arrays, what pointers point to, and the types of variables.
        let (mut elements, mut pointees, mut variables) = (HashMap::new(), HashMap::new(), HashMap::new());
        let (mut rest, mut chains) = (&words[5..], 0);
        while let [first, ..] = rest {
            let instruction = rest.split_off(..(first >> 16) as usize).unwrap();
            match (first & 0xffff, &instruction[1..]) {
                (TYPE_ARRAY, [id, element, ..]) => _ = elements.insert(*id, *element),
                (TYPE_POINTER, [id, WORKGROUP, pointee]) => _ = pointees.insert(*id, *pointee),
                (VARIABLE, [ty, id, WORKGROUP, ..]) => _ = variables.insert(*id, *ty),
                (ACCESS_CHAIN, [ty, _, base, _]) if variables.contains_key(base) => {
                    assert_eq!(pointees[ty], elements[&pointees[&variables[base]]]);
                    chains += 1;
                }
                _ => {}
            }
        }
        assert!(chains >= 3, "one to store the tile, one to add, one to load it");
    }
}
