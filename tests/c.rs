//! Kernels as source for the compilers of GPUs: what is refused, and that the
//! same kernel gives the same source.
#![cfg(any(feature = "metal", feature = "hip"))]

mod common;

use common::random::{Abilities, Kernel as Random};
use mibri::Error;
use mibri::compile::c::{Dialect, Writer};
use mibri::ir::{Access, AtomicOp, Kernel, Operation, Parameter, Scalar, Shape, Statement, Target, Value};

/// A kernel that stores what `operation` gives, a `scalar`, into its one buffer of
/// elements of `stride` bytes. `Value(0)` is the position along x.
fn kernel(stride: u32, scalar: Scalar, operation: Operation) -> Kernel {
    let access = Access { buffer: 0, index: Value(0), displacement: 0, offset: 0, checked: false };
    Kernel {
        shape: Shape::Invocation,
        parameters: vec![Parameter::Buffer { stride, writable: true }],
        types: vec![Scalar::U32, scalar],
        locals: Vec::new(),
        arrays: Vec::new(),
        body: vec![
            Statement::Compute(Value(0), Operation::Id(mibri::ir::Axis::X)),
            Statement::Compute(Value(1), operation),
            Statement::Store { access, value: Value(1) },
        ],
        trusted: true,
    }
}

fn refused(kernel: &Kernel, dialect: Dialect) -> bool {
    matches!(Writer::write(kernel, dialect), Err(Error::Compile(_)))
}

#[test]
fn the_same_kernel_gives_the_same_source() {
    for seed in 0..50 {
        let abilities = Abilities { float64: false, atomic64: false, ..Abilities::ALL };
        let target = Target {
            shape: Shape::Invocation,
            float64: false,
            atomic64: false,
            buffers: 30,
            arrays: 1 << 16,
            loops: false,
        };
        let lowered = || {
            let mut kernel = Random::recorded(seed, abilities);
            kernel.lower(&target);
            kernel
        };
        let source = Writer::msl(&lowered()).expect("a kernel of what Metal has is written");
        assert_eq!(source, Writer::msl(&lowered()).expect("as above"), "seed {seed}");
        assert!(source.contains(Writer::ENTRY));
    }
}

#[test]
fn a_plain_kernel_is_written() {
    let plain = kernel(4, Scalar::U32, Operation::Constant(Scalar::U32, 7));
    assert!(Writer::msl(&plain).is_ok());
}

#[test]
fn kernels_for_rows_are_refused() {
    let mut rows = kernel(4, Scalar::U32, Operation::Constant(Scalar::U32, 7));
    rows.shape = Shape::Row;
    assert!(refused(&rows, Dialect::MSL));
    assert!(refused(&kernel(4, Scalar::U32, Operation::Bound(mibri::ir::Bound::End)), Dialect::MSL));
}

#[test]
fn checks_that_are_not_lowered_are_refused() {
    let checked = Access { buffer: 0, index: Value(0), displacement: 0, offset: 0, checked: true };
    let load = Operation::Load { access: checked, scalar: Scalar::U32, volatile: false };
    assert!(refused(&kernel(4, Scalar::U32, load), Dialect::MSL));
    let atomic = Operation::Atomic { op: AtomicOp::Add, access: checked, value: Value(0) };
    assert!(refused(&kernel(4, Scalar::U32, atomic), Dialect::MSL));
    let exchange = Operation::CompareExchange { access: checked, expected: Value(0), new: Value(0) };
    assert!(refused(&kernel(4, Scalar::U32, exchange), Dialect::MSL));
    let mut store = kernel(4, Scalar::U32, Operation::Constant(Scalar::U32, 7));
    store.body[2] = Statement::Store { access: checked, value: Value(1) };
    assert!(refused(&store, Dialect::MSL));

    let mut array =
        kernel(4, Scalar::U32, Operation::LoadElement { array: mibri::ir::Array(0), index: Value(0), checked: true });
    array.arrays.push((Scalar::U32, 4));
    assert!(refused(&array, Dialect::MSL));
    array.body[1] = Statement::Compute(Value(1), Operation::Constant(Scalar::U32, 7));
    array.body[2] =
        Statement::StoreElement { array: mibri::ir::Array(0), index: Value(0), value: Value(1), checked: true };
    assert!(refused(&array, Dialect::MSL));
}

#[test]
fn what_metal_lacks_is_refused() {
    // Floats of 64 bits, as a value, a variable or an array.
    assert!(refused(&kernel(8, Scalar::F64, Operation::Constant(Scalar::F64, 0)), Dialect::MSL));
    let mut local = kernel(4, Scalar::U32, Operation::Constant(Scalar::U32, 7));
    local.locals.push(Scalar::F64);
    assert!(refused(&local, Dialect::MSL));
    let mut array = kernel(4, Scalar::U32, Operation::Constant(Scalar::U32, 7));
    array.arrays.push((Scalar::F64, 2));
    assert!(refused(&array, Dialect::MSL));

    // Atomic operations on 64 bits.
    let access = Access { buffer: 0, index: Value(0), displacement: 0, offset: 0, checked: false };
    let mut atomic = kernel(8, Scalar::U64, Operation::Constant(Scalar::U64, 7));
    atomic.types.push(Scalar::U64);
    atomic.body[2] = Statement::Compute(Value(2), Operation::Atomic { op: AtomicOp::Add, access, value: Value(1) });
    assert!(refused(&atomic, Dialect::MSL));
    atomic.body[2] =
        Statement::Compute(Value(2), Operation::CompareExchange { access, expected: Value(1), new: Value(1) });
    assert!(refused(&atomic, Dialect::MSL));

    // More buffers than Metal binds.
    let mut many = kernel(4, Scalar::U32, Operation::Constant(Scalar::U32, 7));
    many.parameters = vec![Parameter::Buffer { stride: 4, writable: true }; Dialect::MSL.target().buffers as usize];
    assert!(Writer::msl(&many).is_ok());
    many.parameters.push(Parameter::Buffer { stride: 4, writable: true });
    assert!(refused(&many, Dialect::MSL));
}

#[test]
fn scalars_that_are_not_aligned_are_refused() {
    // A `u32` in elements of 6 bytes lies at odd places.
    assert!(refused(&kernel(6, Scalar::U32, Operation::Constant(Scalar::U32, 7)), Dialect::MSL));
    let mut shifted = kernel(8, Scalar::U32, Operation::Constant(Scalar::U32, 7));
    shifted.body[2] = Statement::Store {
        access: Access { buffer: 0, index: Value(0), displacement: 0, offset: 2, checked: false },
        value: Value(1),
    };
    assert!(refused(&shifted, Dialect::MSL));
    shifted.body[2] = Statement::Store {
        access: Access { buffer: 0, index: Value(0), displacement: 0, offset: 4, checked: false },
        value: Value(1),
    };
    assert!(Writer::msl(&shifted).is_ok());
}
