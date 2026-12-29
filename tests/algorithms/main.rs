//! The ready-made algorithms compute what their definitions say.

#[path = "../common/mod.rs"]
mod common;
mod images;
mod matrices;
mod run_lengths;
mod scans;
mod sorts;

use common::{Devices, Random};
use mibri::algorithm::{Luma, MatMul, Operation, PixelOrder, Reduce, RunLength, Scan, Sort};

const LENGTHS: [usize; 10] = [1, 3, 31, 256, 1024, 1025, 32_768, 32_769, 40_000, 1_100_000];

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
