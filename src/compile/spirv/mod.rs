//! Kernels as SPIR-V, which Vulkan takes.
//!
//! A module has one compute shader. It gets one number, the address of the block
//! of arguments ([`crate::ir::Kernel`]), as a push constant, and reaches the
//! arguments and the buffers through addresses. So it needs no descriptors, and
//! takes arguments of every size.

mod control;
pub mod grammar;
mod memory;
mod module;
mod operations;

pub use module::{Instructions, Module, Type};

use crate::error::{Error, Result};
use crate::ir::{Blocks, Kernel, Operation, Scalar, Shape, Statement, Value};
use grammar::{Library, Op, StorageClass, Word};
use std::collections::HashMap;

/// Where `Break` and `Continue` go in the loop around a statement.
#[derive(Clone, Copy, Debug)]
struct Loop {
    merge: u32,
    next: u32,
    /// Whether something leaves the loop, so that code after it can run.
    left: bool,
}

/// Writes a kernel of one invocation as a SPIR-V module.
///
/// The module depends on the kernel alone, so it can be written when a program is
/// built. A device says for itself whether it takes what the module declares.
#[derive(Debug)]
pub struct Writer<'a> {
    kernel: &'a Kernel,
    module: Module,
    /// The variables of the function, which stand before all other instructions.
    variables: Instructions,
    /// What is read once before the body: arguments, and the position.
    start: Instructions,
    /// The instructions that are being written.
    code: Instructions,
    /// The number of each value that is computed; zero for the others.
    values: Vec<u32>,
    /// The bits of the values that are constants.
    constants: HashMap<Value, u64>,
    locals: Vec<u32>,
    arrays: Vec<u32>,
    /// The first slot of each parameter.
    slots: Vec<u32>,
    /// The slots of the arguments that are read.
    loaded: HashMap<u32, u32>,
    /// The address of the arguments, once it is read.
    arguments: Option<u32>,
    /// The position that the device gives, once it is read.
    position: Option<u32>,
    /// Whether the instructions that are being written are those before the body.
    starting: bool,
    loops: Vec<Loop>,
}

impl<'a> Writer<'a> {
    /// The words of the module of a kernel whose checks are lowered.
    ///
    /// The shader has workgroups of [`Module::GROUP`] invocations along x. An
    /// invocation whose position along x is not below the size of the grid does
    /// nothing.
    pub fn write(kernel: &'a Kernel) -> Result<Vec<u32>> {
        if kernel.shape != Shape::Invocation {
            return Err(Error::Compile("only kernels of one invocation are written as SPIR-V".to_owned()));
        }
        let mut writer = Self {
            kernel,
            module: Module::new(),
            variables: Instructions::default(),
            start: Instructions::default(),
            code: Instructions::default(),
            values: vec![0; kernel.types.len()],
            constants: HashMap::new(),
            locals: Vec::new(),
            arrays: Vec::new(),
            slots: kernel.slots().0,
            loaded: HashMap::new(),
            arguments: None,
            position: None,
            starting: false,
            loops: Vec::new(),
        };
        Blocks::each(&kernel.body, &mut |statement| {
            if let Statement::Compute(value, Operation::Constant(_, bits)) = statement {
                writer.constants.insert(*value, *bits);
            }
        });
        writer.declare();
        let (body, end) = (writer.module.id(), writer.module.id());
        let inside = writer.at_start(Self::inside);
        writer.label(body);
        if writer.block(&kernel.body)? {
            writer.code.push(Op::Branch, &[end]);
        }
        writer.label(end);
        writer.code.push(Op::Return, &[]);

        let mut function = writer.variables;
        function.0.extend(writer.start.0);
        function.push(Op::SelectionMerge, &[end, Word::CONTROL_NONE]);
        function.push(Op::BranchConditional, &[inside, body, end]);
        function.0.extend(writer.code.0);
        Ok(writer.module.finish(&function))
    }

    fn refuse<T>(message: &str) -> Result<T> {
        Err(Error::Compile(format!("{message} (SPIR-V)")))
    }

    /// Runs `work` with the instructions that stand before the body, where every
    /// result can be used everywhere.
    fn at_start<R>(&mut self, work: impl FnOnce(&mut Self) -> R) -> R {
        if self.starting {
            return work(self);
        }
        std::mem::swap(&mut self.code, &mut self.start);
        self.starting = true;
        let result = work(self);
        self.starting = false;
        std::mem::swap(&mut self.code, &mut self.start);
        result
    }

    /// The type of a scalar. Integers with and without a sign are one type.
    fn scalar(&mut self, scalar: Scalar) -> u32 {
        self.module.type_id(match scalar {
            Scalar::Bool => Type::Bool,
            Scalar::F32 | Scalar::F64 => Type::Float(scalar.bits()),
            _ => Type::Integer(scalar.bits()),
        })
    }

    fn constant(&mut self, scalar: Scalar, bits: u64) -> u32 {
        let ty = self.scalar(scalar);
        self.module.constant(ty, bits & scalar.mask())
    }

    /// A number as a constant of a float type. It has to be one that the type
    /// holds exactly.
    fn float(&mut self, scalar: Scalar, number: f64) -> u32 {
        let bits = if scalar == Scalar::F32 { (number as f32).to_bits() as u64 } else { number.to_bits() };
        self.constant(scalar, bits)
    }

    /// An instruction with a result.
    fn result(&mut self, op: Op, ty: u32, operands: &[u32]) -> u32 {
        let id = self.module.id();
        self.code.push(op, &[&[ty, id], operands].concat());
        id
    }

    /// An instruction of the library with a result.
    fn call(&mut self, function: Library, ty: u32, operands: &[u32]) -> u32 {
        self.result(Op::ExtInst, ty, &[&[self.module.library(), function as u32], operands].concat())
    }

    fn label(&mut self, id: u32) {
        self.code.push(Op::Label, &[id]);
    }

    /// The number of a value that was computed.
    fn value(&self, value: Value) -> Result<u32> {
        match self.values.get(value.index()) {
            Some(id) if *id != 0 => Ok(*id),
            _ => Self::refuse(&format!("value {} is used before it is computed", value.0)),
        }
    }

    /// A variable of the function.
    fn variable(&mut self, ty: u32, initial: Option<u32>) -> u32 {
        let pointer = self.module.type_id(Type::Pointer(StorageClass::Function, ty));
        let id = self.module.id();
        let operands = [pointer, id, StorageClass::Function as u32];
        self.variables.push(Op::Variable, &[&operands[..], initial.as_slice()].concat());
        id
    }
}
