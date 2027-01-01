//! Kernels as PTX: what is refused, that the same kernel gives the same text, and
//! that NVIDIA's own assembler takes it.
#![cfg(feature = "cuda")]

mod common;

use common::random::{Abilities, Kernel as Random};
use mibri::Error;
use mibri::compile::ptx::Writer;
use mibri::ir::{
    Access, Array, AtomicOp, Axis, Bound, Kernel, Operation, Parameter, Scalar, Shape, Statement, Target, Value,
};

use std::path::Path;
use std::process::Command;

const TARGET: Target =
    Target { shape: Shape::Invocation, float64: true, atomic64: true, buffers: 1 << 16, arrays: 1 << 16, loops: false };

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
            Statement::Compute(Value(0), Operation::Id(Axis::X)),
            Statement::Compute(Value(1), operation),
            Statement::Store { access, value: Value(1) },
        ],
        trusted: true,
    }
}

fn refused(kernel: &Kernel) -> bool {
    matches!(Writer::write(kernel), Err(Error::Compile(_)))
}

/// The text of the random kernel of a seed.
fn random(seed: u64) -> String {
    let mut kernel = Random::recorded(seed, Abilities::ALL);
    kernel.lower(&TARGET);
    Writer::write(&kernel).expect("every kernel for a GPU with all abilities is written")
}

#[test]
fn the_same_kernel_gives_the_same_text() {
    for seed in 0..50 {
        let text = random(seed);
        assert_eq!(text, random(seed), "seed {seed}");
        assert!(text.contains(Writer::ENTRY));
    }
}

#[test]
fn what_no_kernel_for_a_gpu_has_is_refused() {
    assert!(Writer::write(&kernel(4, Scalar::U32, Operation::Constant(Scalar::U32, 7))).is_ok());
    let mut rows = kernel(4, Scalar::U32, Operation::Constant(Scalar::U32, 7));
    rows.shape = Shape::Row;
    assert!(refused(&rows));
    assert!(refused(&kernel(4, Scalar::U32, Operation::Bound(Bound::End))));
    let mut stray = kernel(4, Scalar::U32, Operation::Constant(Scalar::U32, 7));
    stray.body.push(Statement::Break);
    assert!(refused(&stray));
}

#[test]
fn checks_that_are_not_lowered_are_refused() {
    let access = Access { buffer: 0, index: Value(0), displacement: 0, offset: 0, checked: true };
    for operation in [
        Operation::Load { access, scalar: Scalar::U32, volatile: false },
        Operation::Atomic { op: AtomicOp::Add, access, value: Value(0) },
        Operation::CompareExchange { access, expected: Value(0), new: Value(0) },
        Operation::LoadElement { array: Array(0), index: Value(0), checked: true },
    ] {
        let mut kernel = kernel(4, Scalar::U32, operation);
        kernel.arrays.push((Scalar::U32, 4));
        assert!(refused(&kernel), "{operation:?}");
    }
    for statement in [
        Statement::Store { access, value: Value(1) },
        Statement::StoreElement { array: Array(0), index: Value(0), value: Value(1), checked: true },
    ] {
        let mut kernel = kernel(4, Scalar::U32, Operation::Constant(Scalar::U32, 7));
        kernel.arrays.push((Scalar::U32, 4));
        kernel.body.push(statement);
        assert!(refused(&kernel));
    }
}

#[test]
fn scalars_that_are_not_aligned_are_refused() {
    let with_offset = |stride: u32, offset: u32| {
        let mut kernel = kernel(stride, Scalar::U32, Operation::Constant(Scalar::U32, 7));
        let access = Access { buffer: 0, index: Value(0), displacement: 0, offset, checked: false };
        kernel.body[2] = Statement::Store { access, value: Value(1) };
        kernel
    };
    // A `u32` in elements of 6 bytes lies at odd places.
    assert!(refused(&with_offset(6, 0)));
    assert!(refused(&with_offset(8, 2)));
    assert!(Writer::write(&with_offset(8, 4)).is_ok());
}

/// Every operation on every type that has it, and arguments that do not fit into
/// the parameter of a function.
fn every_operation() -> Vec<Kernel> {
    use mibri::ir::{BinaryOp, UnaryOp};
    let mut kernels = Vec::new();
    for scalar in Scalar::ALL {
        let place = Access { buffer: 0, index: Value(0), displacement: 0, offset: 0, checked: false };
        let mut kernel = Kernel {
            shape: Shape::Invocation,
            parameters: vec![Parameter::Buffer { stride: 8, writable: true }, Parameter::Value(scalar)],
            types: vec![Scalar::U32],
            locals: vec![scalar],
            arrays: vec![(scalar, 5)],
            body: vec![Statement::Compute(Value(0), Operation::Id(Axis::X))],
            trusted: true,
        };
        let compute = |kernel: &mut Kernel, operation: Operation| {
            let value = kernel.value(kernel.result(&operation));
            kernel.body.push(Statement::Compute(value, operation));
            kernel.body.push(Statement::Store { access: place, value });
            value
        };
        let a = compute(&mut kernel, Operation::Parameter(1));
        let b = compute(&mut kernel, Operation::Load { access: place, scalar, volatile: true });
        kernel.body.push(Statement::StoreLocal(mibri::ir::Local(0), b));
        compute(&mut kernel, Operation::LoadLocal(mibri::ir::Local(0)));
        kernel.body.push(Statement::StoreElement { array: Array(0), index: Value(0), value: b, checked: false });
        compute(&mut kernel, Operation::LoadElement { array: Array(0), index: Value(0), checked: false });
        let condition = compute(&mut kernel, Operation::Constant(Scalar::Bool, 1));
        compute(&mut kernel, Operation::Select(condition, a, b));
        compute(&mut kernel, Operation::Length(0));
        for axis in [Axis::X, Axis::Y, Axis::Z] {
            compute(&mut kernel, Operation::Id(axis));
            compute(&mut kernel, Operation::Size(axis));
        }
        let exists = |found: Option<u64>| found.is_some();
        for op in [
            UnaryOp::Neg,
            UnaryOp::Not,
            UnaryOp::Abs,
            UnaryOp::Sqrt,
            UnaryOp::Floor,
            UnaryOp::Ceil,
            UnaryOp::Trunc,
            UnaryOp::RoundEven,
            UnaryOp::CountOnes,
            UnaryOp::LeadingZeros,
            UnaryOp::TrailingZeros,
        ] {
            if exists(mibri::ir::Arithmetic::unary(op, scalar, 1)) {
                compute(&mut kernel, Operation::Unary(op, a));
            }
        }
        for op in [
            BinaryOp::Add,
            BinaryOp::Sub,
            BinaryOp::Mul,
            BinaryOp::Div,
            BinaryOp::Rem,
            BinaryOp::And,
            BinaryOp::Or,
            BinaryOp::Xor,
            BinaryOp::Shl,
            BinaryOp::Shr,
            BinaryOp::Min,
            BinaryOp::Max,
            BinaryOp::Eq,
            BinaryOp::Ne,
            BinaryOp::Lt,
            BinaryOp::Le,
        ] {
            if exists(mibri::ir::Arithmetic::binary(op, scalar, 1, 1)) {
                compute(&mut kernel, Operation::Binary(op, a, b));
            }
        }
        for to in Scalar::ALL {
            if exists(mibri::ir::Arithmetic::cast(scalar, to, 1)) {
                compute(&mut kernel, Operation::Cast(a, to));
            }
            if mibri::ir::Arithmetic::can_bitcast(scalar, to) {
                compute(&mut kernel, Operation::Bitcast(a, to));
            }
        }
        if scalar.bytes() >= 4 {
            compute(&mut kernel, Operation::CompareExchange { access: place, expected: a, new: b });
        }
        if scalar.bytes() >= 4 && scalar.is_integer() {
            use AtomicOp::{Add, And, Exchange, Max, Min, Or, Xor};
            for op in [Add, And, Or, Xor, Min, Max, Exchange] {
                compute(&mut kernel, Operation::Atomic { op, access: place, value: a });
            }
            let counter = kernel.value(scalar);
            let body = vec![Statement::If(condition, vec![Statement::Continue], vec![Statement::Break])];
            kernel.body.push(Statement::For { counter, start: a, end: b, body });
        }
        kernels.push(kernel.clone());
        kernel.parameters.extend(vec![Parameter::Buffer { stride: 4, writable: false }; 300]);
        kernels.push(kernel);
    }
    kernels
}

/// Gives the text of kernels to NVIDIA's assembler: `MIBRI_PTXAS` names the program,
/// and `MIBRI_SEEDS=first..last` the random kernels.
#[test]
fn the_assembler_of_nvidia_takes_every_kernel() {
    let Some(assembler) = std::env::var_os("MIBRI_PTXAS") else { return };
    let seeds = std::env::var("MIBRI_SEEDS").ok();
    let seeds = seeds.as_deref().and_then(|seeds| seeds.split_once(".."));
    let seeds = seeds.and_then(|(first, last)| Some(first.parse::<u64>().ok()?..last.parse().ok()?)).unwrap_or(0..100);
    let texts =
        every_operation().iter().map(|kernel| Writer::write(kernel).expect("it is written")).collect::<Vec<_>>();
    let texts: Vec<String> = texts.into_iter().chain(seeds.map(random)).collect();
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let refused = |number: usize, text: &str| {
        let path = directory.join(format!("kernel-{number}.ptx"));
        std::fs::write(&path, text).expect("the directory of the build can be written to");
        let mut command = Command::new(&assembler);
        command.args(["--gpu-name", "sm_80", "--output-file"]).arg(path.with_extension("bin")).arg(&path);
        let output = command.output().expect("the assembler starts");
        let said = String::from_utf8_lossy(&output.stderr).into_owned() + &String::from_utf8_lossy(&output.stdout);
        (!output.status.success() || !said.trim().is_empty()).then(|| format!("{}: {said}", path.display()))
    };
    let threads = 16;
    let refusals = std::thread::scope(|scope| {
        let parts = (0..threads).map(|thread| {
            let (texts, refused) = (&texts, &refused);
            scope.spawn(move || {
                let own = texts.iter().enumerate().skip(thread).step_by(threads);
                own.filter_map(|(number, text)| refused(number, text)).collect::<Vec<_>>()
            })
        });
        let parts: Vec<_> = parts.collect();
        parts.into_iter().flat_map(|part| part.join().expect("no thread panics")).collect::<Vec<_>>()
    });
    assert!(refusals.is_empty(), "{} of {}:\n{}", refusals.len(), texts.len(), refusals.join("\n"));
}
