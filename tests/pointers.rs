//! Pointers that kernels find in memory, and numbers and tiles at any address.
//!
//! Kernels of processors reach the latter whatever engine runs them. That none of them takes an
//! address for an aligned one shows in Miri only (`.docs/testing.md`).

mod common;

use common::Devices;
use mibri::Access;
use mibri::compile::processor::Processor;
use mibri::half::f16;
use mibri::ir::TileShape;
use mibri::kernel::{Float, IntoValue, Number, PointerValue, Tile, View};
use mibri::prelude::*;

/// Numbers from byte `start` of a buffer on, `count` of them.
unsafe fn numbers<T: Number>(
    bytes: PointerValue<u8>,
    start: impl IntoValue<u32>,
    count: impl IntoValue<u32>,
) -> View<T> {
    let address = bytes.address() + start.into_value().cast::<u64>();
    // SAFETY: the caller vouches for the memory.
    unsafe { PointerValue::<T>::from_address(address).view(count) }
}

/// Copies numbers in all the ways that lanes can reach memory.
#[kernel(workgroup = 64)]
fn copy<T: Number>(from: Pointer<u8>, to: Pointer<u8>, start: u32, count: u32) {
    let (values, order) = unsafe { (numbers::<T>(from, start, count), numbers::<u32>(from, start + 1024, count)) };
    let out = unsafe { numbers::<T>(to, start, 5 * count) };
    let i = Global::id().x;
    if i < count {
        // Neighbours, with and without a condition.
        out.at(i).set(values.at(i).get());
        if i % 3 != 1 {
            out.at(count + i).set(values.at(i).get());
        }
        // Each lane for itself, also at places that were read at such addresses.
        out.at(3 * count - 1 - i).set(values.at(count - 1 - i).get());
        out.at(3 * count + i).set(values.at(order.at(i).get()).get());
    }
    // The same for all.
    if Group::id().x == 0 {
        out.at(4 * count).set(values.at(2u32).get());
    }
}

trait Bytes: Copy + PartialEq + std::fmt::Debug {
    fn of(index: usize) -> Self;
    fn bytes(self) -> Vec<u8>;
}

macro_rules! bytes {
    ($($type:ty),*) => {
        $(impl Bytes for $type {
            fn of(index: usize) -> Self {
                // (Numbers with a value of its own in each byte, that every type can hold.)
                let bytes: [u8; size_of::<$type>()] = std::array::from_fn(|byte| (index * 7 + byte * 13) as u8 & 0x3f);
                <$type>::from_ne_bytes(bytes)
            }

            fn bytes(self) -> Vec<u8> {
                self.to_ne_bytes().to_vec()
            }
        })*
    };
}

bytes!(u8, u16, i16, f16, u32, i32, f32, u64, i64, f64);

fn check_copies<T: Bytes + Number + KernelType>() {
    const COUNT: usize = 100;
    Devices::each_processor(|device| {
        // (Miri takes a minute for each.)
        let starts: &[usize] = if cfg!(miri) { &[1] } else { &[0, 1, 2, 3, 5, 7] };
        for &start in starts {
            let mut bytes = vec![0u8; 2048];
            let values: Vec<T> = (0..COUNT).map(T::of).collect();
            let order: Vec<usize> = (0..COUNT).map(|i| i * 37 % COUNT).collect();
            for i in 0..COUNT {
                let value = values[i].bytes();
                bytes[start + i * value.len()..][..value.len()].copy_from_slice(&value);
                bytes[1024 + start + i * 4..][..4].copy_from_slice(&(order[i] as u32).to_ne_bytes());
            }
            let from = device.buffer_from(&bytes).unwrap();
            let to = device.buffer_from(&vec![0xaau8; 5 * COUNT * 8 + 16]).unwrap();
            let mut kernel = copy::<T>(from.pointer(), to.pointer(), start as u32, COUNT as u32);
            kernel.uses(&from, Access::Read);
            kernel.uses(&to, Access::ReadWrite);
            device.run(kernel, COUNT as u32).unwrap();

            let size = size_of::<T>();
            let mut expected = vec![0xaau8; 5 * COUNT * 8 + 16];
            let mut set = |place: usize, value: T| {
                expected[start + place * size..][..size].copy_from_slice(&value.bytes());
            };
            for i in 0..COUNT {
                set(i, values[i]);
                if i % 3 != 1 {
                    set(COUNT + i, values[i]);
                }
                set(2 * COUNT + i, values[i]);
                set(3 * COUNT + i, values[order[i]]);
            }
            set(4 * COUNT, values[2]);
            assert_eq!(to.read().unwrap(), expected, "{} from byte {start}", std::any::type_name::<T>());
        }
    });
}

#[test]
fn numbers_lie_at_any_address() {
    check_copies::<u8>();
    check_copies::<u16>();
    check_copies::<i16>();
    check_copies::<f16>();
    check_copies::<u32>();
    check_copies::<i32>();
    check_copies::<f32>();
    check_copies::<u64>();
    check_copies::<i64>();
    check_copies::<f64>();
}

/// Reads a tile and writes it elsewhere, both at any address.
#[kernel(workgroup = 32)]
fn move_tile<T: Float>(
    from: Pointer<u8>,
    to: Pointer<u8>,
    start: u32,
    #[constant] shape: TileShape,
    #[constant] transposed: bool,
) {
    let count = shape.rows * shape.inner;
    if Subgroup::id() == 0 {
        // SAFETY: the host made room for a tile at both places.
        unsafe {
            let (values, out) =
                (numbers::<T>(from, start, count), numbers::<f32>(to, start, shape.rows * shape.columns));
            let (a, b, sum) = (Tile::<T>::a(shape), Tile::<T>::b(shape), Tile::<f32>::accumulator(shape));
            if transposed {
                a.load_transposed(values, 0u32, shape.rows);
                b.load_transposed(values, 0u32, shape.inner);
                sum.add_product(a, b);
                sum.store_transposed(out, 0u32, shape.rows);
            } else {
                a.load(values, 0u32, shape.inner);
                b.load(values, 0u32, shape.columns);
                sum.add_product(a, b);
                sum.store(out, 0u32, shape.columns);
            }
        }
    }
}

fn check_tiles<T: Float + KernelType>(size: usize, value: impl Fn(usize) -> Vec<u8>) {
    Devices::each_processor(|device| {
        let shapes = device.backend().target().tiles.clone();
        // (Compiled kernels are as fast without them where the processor has no wide vectors.)
        assert!(!shapes.is_empty() || !Processor::of_host().tiles, "no tiles to test");
        for shape in shapes.into_iter().filter(|shape| shape.a.size() as usize == size) {
            let [rows, inner, columns] = [shape.rows, shape.inner, shape.columns].map(|n| n as usize);
            let room = (inner * rows.max(columns)) * size + 16;
            for (start, transposed) in [(0usize, false), (1, false), (3, true), (2, true)] {
                let mut bytes = vec![0u8; start];
                bytes.extend((0..room / size).flat_map(|i| value(i % 11)));
                let from = device.buffer_from(&bytes).unwrap();
                let to = device.buffer_from(&vec![0u8; rows * columns * 4 + 16]).unwrap();
                let mut kernel = move_tile::<T>(from.pointer(), to.pointer(), start as u32, shape, transposed);
                kernel.uses(&from, Access::Read);
                kernel.uses(&to, Access::ReadWrite);
                device.run(kernel, Dispatch::Groups([1, 1, 1])).unwrap();
                let got = to.read().unwrap();
                let number = |i: usize| (i % 11) as f32;
                for (row, column) in (0..rows).flat_map(|r| (0..columns).map(move |c| (r, c))) {
                    let sum: f32 = (0..inner)
                        .map(|k| match transposed {
                            true => number(k * rows + row) * number(column * inner + k),
                            false => number(row * inner + k) * number(k * columns + column),
                        })
                        .sum();
                    let place = if transposed { column * rows + row } else { row * columns + column };
                    let found = f32::from_ne_bytes(got[start + place * 4..][..4].try_into().unwrap());
                    assert_eq!(found, sum, "{shape:?} from byte {start}, transposed: {transposed}");
                }
            }
        }
    });
}

#[test]
fn tiles_lie_at_any_address() {
    check_tiles::<f32>(4, |i| (i as f32).to_ne_bytes().to_vec());
    check_tiles::<f16>(2, |i| f16::from_f32(i as f32).to_ne_bytes().to_vec());
}

#[derive(Clone, Copy, KernelType)]
#[repr(C)]
struct Node {
    next: Pointer<Node>,
    value: u32,
    padding: u32,
}

#[kernel]
fn through_pointer(node: Pointer<Node>, out: &mut [u32]) {
    let mut at = node;
    let mut sum = 0u32;
    for _ in 0..8 {
        let node = unsafe { at.view(1) };
        sum += node[0].value;
        at = node[0].next;
    }
    out[Global::id().x] = sum;
}

#[test]
fn pointers_in_memory() {
    Devices::each(|device| {
        let nodes = device.buffer::<Node>(8).unwrap();
        let list: Vec<Node> = (0..8usize)
            .map(|i| Node { next: nodes.slice((i + 3) % 8..).pointer(), value: 1 << i, padding: 0 })
            .collect();
        nodes.write(&list).unwrap();
        let out = device.buffer::<u32>(3).unwrap();
        let mut kernel = through_pointer(nodes.pointer(), &out);
        kernel.uses(&nodes, Access::Read);
        device.run(kernel, 3).unwrap();
        assert_eq!(out.read().unwrap(), [255; 3]);
    });
}
